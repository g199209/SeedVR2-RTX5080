#include "winograd.cuh"
#include <algorithm>
namespace {
// Cook-Toom evaluation points 0, +/-1, +/-2, +/-1/2, infinity.
// Balance the weight transform with powers of two to avoid FP16 subnormals.
__device__ __forceinline__ void input_transform_1d(const float* x, float* v) {
    v[0] = x[0] - x[6] + 5.25f * (x[4] - x[2]);
    v[7] = x[7] - x[1] + 5.25f * (x[3] - x[5]);
    float e = x[2] + x[6] - 4.25f * x[4], o = x[1] + x[5] - 4.25f * x[3];
    v[1] = e + o;
    v[2] = e - o;
    e = x[6] + .25f * x[2] - 1.25f * x[4];
    o = .5f * x[1] - 2.5f * x[3] + 2.f * x[5];
    v[3] = e + o;
    v[4] = e - o;
    e = x[6] + 4.f * x[2] - 5.f * x[4];
    o = 2.f * x[1] - 2.5f * x[3] + .5f * x[5];
    v[5] = e + o;
    v[6] = e - o;
}
__device__ __forceinline__ void weight_transform_1d(const float* x, float* v) {
    v[0] = x[0];
    v[7] = x[2];
    float e = x[0] + x[2];
    v[1] = (-2.f / 9) * (e + x[1]);
    v[2] = (-2.f / 9) * (e - x[1]);
    e = x[0] + 4 * x[2];
    v[3] = (16.f / 90) * (e + 2 * x[1]);
    v[4] = (16.f / 90) * (e - 2 * x[1]);
    e = x[0] + .25f * x[2];
    v[5] = (32.f / 45) * (e + .5f * x[1]);
    v[6] = (32.f / 45) * (e - .5f * x[1]);
}
__device__ __forceinline__ void output_transform_1d(const float* x, float* v) {
    float a = x[1] + x[2], b = x[1] - x[2], c = x[3] + x[4], d = x[3] - x[4], e = x[5] + x[6],
          f = x[5] - x[6];
    v[0] = x[0] + a + c / 16 + e;
    v[1] = b + d / 8 + f / 2;
    v[2] = a + c / 4 + e / 4;
    v[3] = b + d / 2 + f / 8;
    v[4] = a + c + e / 16;
    v[5] = x[7] + b + d * 2 + f / 32;
}
__global__ void weights6(const half* raw, half* dst, int ci, int co, int kt, int original) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= ci * co * kt)
        return;
    int ch = i % ci, dep = i / ci % kt, o = i / (ci * kt);
    float tmp[8][3];
    for (int r = 0; r < 3; ++r) {
        float g[3], v[8];
        for (int j = 0; j < 3; ++j) {
            g[j] = 0;
            for (int t = dep; t < dep + original / kt; ++t)
                g[j] += float(raw[((o * ci + ch) * original + t) * 9 + r * 3 + j]);
        }
        weight_transform_1d(g, v);
        for (int j = 0; j < 8; ++j)
            tmp[j][r] = v[j];
    }
    for (int j = 0; j < 8; ++j) {
        float v[8];
        weight_transform_1d(tmp[j], v);
        for (int r = 0; r < 8; ++r)
            dst[size_t(r * 8 + j) * ci * co * kt + i] = v[r];
    }
}
template <bool Inside>
__device__ __forceinline__ void load6(const half* src, half* dst, int stride, int y0, int x0, int h,
                                      int w, int ci) {
    float tmp[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float a[8], b[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int y = y0 + r, x = x0 + j;
            a[j] = (Inside || (unsigned(y) < unsigned(h) && unsigned(x) < unsigned(w)))
                       ? float(src[(y * w + x) * ci])
                       : 0.f;
        }
        input_transform_1d(a, b);
        for (int j = 0; j < 8; ++j)
            tmp[j][r] = b[j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float b[8];
        input_transform_1d(tmp[j], b);
        for (int r = 0; r < 8; ++r)
            dst[(r * 8 + j) * stride] = b[r];
    }
}
template <bool Split>
__global__ void input6(const half* x, const half* tail, half* v, int first, int nx, int h, int w,
                       int ci, int halo, int pad, const half* suffix, int prefix_frames) {
    int ch = blockIdx.z * blockDim.x + threadIdx.x, f = blockIdx.y, tile = first + blockIdx.x;
    const half* planes = x;
    int frame = max(0, f - halo);
    if (f < halo && tail) {
        planes = tail;
        frame = f;
    } else if constexpr (Split) {
        if (frame >= prefix_frames) {
            planes = suffix;
            frame -= prefix_frames;
        }
    }
    auto* plane = planes + size_t(frame) * h * w * ci;
    int x0 = tile % nx * 6 - pad, y0 = tile / nx * 6 - pad;
    size_t stride = size_t(gridDim.x) * gridDim.y * ci;
    half* out = v + (blockIdx.x * gridDim.y + f) * ci + ch;
    if (y0 >= 0 && x0 >= 0 && y0 + 7 < h && x0 + 7 < w)
        load6<true>(plane + ch, out, stride, y0, x0, h, w, ci);
    else
        load6<false>(plane + ch, out, stride, y0, x0, h, w, ci);
}
__global__ void temporal_matrices(void** matrices, const half* weights, const half* input,
                                  void* products, int n, int co, int ci, int k, int row_stride,
                                  int frames, int output_bytes) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, count = 64 * frames;
    if (i >= count)
        return;
    int coefficient = i / frames, frame = i % frames;
    matrices[i] = const_cast<half*>(weights + size_t(coefficient) * co * k);
    matrices[count + i] = const_cast<half*>(input + size_t(coefficient) * n * row_stride + frame * ci);
    matrices[2 * count + i] = static_cast<unsigned char*>(products) +
                              (size_t(frame) * 64 + coefficient) * n * co * output_bytes;
}
// Each output tile owns its spatial pixels. Collect moments from the rounded
// residual values; the following GroupNorm combines the per-tile FP32 sums.
template <bool Residual, bool Moments, class T>
__global__ void output6(const T* product, const half* bias, half* y, int first, int nx, int h, int w,
                        int co, const half* skip, float2* partial, int tiles) {
    int ch = blockIdx.y * blockDim.x + threadIdx.x, tile = first + blockIdx.x;
    int stride = gridDim.x * co, y0 = tile / nx * 6, x0 = tile % nx * 6;
    size_t plane = size_t(blockIdx.z) * h * w * co;
    y += plane;
    if constexpr (Residual)
        skip += plane;
    if constexpr (Moments)
        partial += size_t(blockIdx.z) * 32 * tiles;
    float tmp[6][8];
    const T* src = product + (size_t(blockIdx.z) * 64 * gridDim.x + blockIdx.x) * co + ch;
    for (int r = 0; r < 8; ++r) {
        float a[8], b[6];
        for (int j = 0; j < 8; ++j)
            a[j] = src[(r * 8 + j) * stride];
        output_transform_1d(a, b);
        for (int j = 0; j < 6; ++j)
            tmp[j][r] = b[j];
    }
    float sum = 0, squares = 0;
    for (int j = 0; j < 6; ++j) {
        float a[6];
        output_transform_1d(tmp[j], a);
        for (int r = 0; r < 6; ++r) {
            if (x0 + j >= w || y0 + r >= h)
                continue;
            size_t i = ((size_t(y0 + r) * w + x0 + j) * co) + ch;
            half value = half(a[r] + float(bias[ch]));
            if constexpr (Residual)
                value = __hadd(value, skip[i]);
            y[i] = value;
            if constexpr (Moments) {
                sum += float(value);
                squares += float(value) * float(value);
            }
        }
    }
    if constexpr (Moments) {
        int per = co / 32;
        for (int step = 1; step < per; step *= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, step);
            squares += __shfl_down_sync(0xffffffff, squares, step);
        }
        if (ch % per == 0)
            partial[(ch / per) * tiles + tile] = make_float2(sum, squares);
    }
}
} // namespace
void winograd6(Compute& g, DeviceWeights& weights, const std::string& key, const Tensor& x,
               const half* tail, Tensor& y, int orig, int pad, WinogradOutput post,
               const half* input_suffix) {
    const int ci = x.c;
    int kt = (!tail && y.t == 1) ? 1 : orig, k = kt * ci, tc = (y.t + kt - 1) * ci;
    // The folded head filter is local. Compact mode retains the original FP16
    // weights and transforms one filter at a time.
    Buffer local_filter;
    auto& u = kt == orig && weights.cache_winograd_weights ? weights.cache[key + "@F6"] : local_filter;
    if (!u.storage) {
        weights.cache.erase(key + "@winograd");
        auto weight = weights.get(key + ".weight");
        u = Buffer(size_t(64) * y.c * k * 2);
        weights6<<<grid(size_t(y.c) * k), 256>>>(weight.as<half>(), u.as<half>(), ci, y.c, kt, orig);
        if (weights.cache_winograd_weights)
            weights.cache.erase(key + ".weight");
    }
    auto bias = weights.get(key + ".bias");
    const int nx = (y.w + 5) / 6, tiles = nx * ((y.h + 5) / 6);
    // A bounded pointer batch lets all coefficient planes in a causal slice
    // share their weights without expanding the overlapping temporal windows.
    const int frames_per_batch = y.t <= 8 ? y.t : 1;
    const int batch = std::min(frames_per_batch > 1 && ci >= 256 ? 128 : 256, tiles);
    Buffer matrices;
    if (frames_per_batch > 1)
        matrices = Buffer(3 * 64 * frames_per_batch * sizeof(void*));
    Buffer partial;
    if (post.moments)
        partial = Buffer(size_t(y.t) * 32 * tiles * sizeof(float2));
    // Keep the inverse-transform input in FP32 on deep channel reductions.
    bool precise = ci > 256;
    Buffer v(size_t(64) * batch * tc * 2),
        product(size_t(64) * batch * y.c * frames_per_batch * (precise ? sizeof(float) : sizeof(half)));
    float one = 1, zero = 0;
    for (int first = 0; first < tiles; first += batch) {
        int n = std::min(batch, tiles - first);
        int in_threads = std::min(ci, 128), out_threads = std::min(y.c, 128);
        auto transform = [&]<bool Split>() {
            input6<Split><<<dim3(n, y.t + kt - 1, ci / in_threads), in_threads>>>(
                x.data(), tail, v.as<half>(), first, nx, y.h, y.w, ci, kt - 1, pad, input_suffix, x.t);
        };
        if (input_suffix)
            transform.template operator()<true>();
        else
            transform.template operator()<false>();
        if (frames_per_batch > 1 && (first == 0 || n != batch)) {
            temporal_matrices<<<grid(64 * frames_per_batch), 256>>>(
                matrices.as<void*>(), u.as<half>(), v.as<half>(), product.storage.get(), n, y.c, ci, k,
                tc, frames_per_batch, precise ? 4 : 2);
        }
        for (int f = 0; f < y.t; f += frames_per_batch) {
            if (frames_per_batch > 1) {
                int count = 64 * frames_per_batch;
                auto arrays = matrices.as<void*>();
                GPU(cublasGemmBatchedEx(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, y.c, n, k, &one, arrays,
                                        CUDA_R_16F, k, arrays + count, CUDA_R_16F, tc, &zero,
                                        arrays + 2 * count, precise ? CUDA_R_32F : CUDA_R_16F, y.c,
                                        count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            } else {
                GPU(cublasGemmStridedBatchedEx(
                    g.blas, CUBLAS_OP_T, CUBLAS_OP_N, y.c, n, k, &one, u.storage.get(), CUDA_R_16F, k,
                    size_t(y.c) * k, v.as<half>() + f * ci, CUDA_R_16F, tc, size_t(n) * tc, &zero,
                    product.storage.get(), precise ? CUDA_R_32F : CUDA_R_16F, y.c, size_t(n) * y.c, 64,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }
            auto emit = [&](auto* products) {
                size_t plane = size_t(f) * y.w * y.h * y.c;
                auto issue = [&]<bool Residual, bool Moments>() {
                    output6<Residual, Moments>
                        <<<dim3(n, y.c / out_threads, frames_per_batch), out_threads>>>(
                            products, bias.as<half>(), y.data() + plane, first, nx, y.h, y.w, y.c,
                            Residual ? post.residual->data() + plane : nullptr,
                            Moments ? partial.as<float2>() + size_t(f) * 32 * tiles : nullptr, tiles);
                };
                if (post.residual) {
                    if (post.moments)
                        issue.template operator()<true, true>();
                    else
                        issue.template operator()<true, false>();
                } else if (post.moments)
                    issue.template operator()<false, true>();
                else
                    issue.template operator()<false, false>();
            };
            if (precise)
                emit(product.as<float>());
            else
                emit(product.as<half>());
        }
    }
    if (post.moments)
        *post.moments = finish_group_moments(partial, y.t, tiles, y.h * y.w * (y.c / 32));
}
