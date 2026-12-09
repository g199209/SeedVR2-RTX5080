#include "winograd.cuh"
#include <algorithm>
namespace {
__device__ void input_1d(const float* d, float* v) {
    v[0] = 4 * d[0] - 5 * d[2] + d[4];
    v[1] = -4 * (d[1] + d[2]) + d[3] + d[4];
    v[2] = 4 * (d[1] - d[2]) - d[3] + d[4];
    v[3] = -2 * d[1] - d[2] + 2 * d[3] + d[4];
    v[4] = 2 * d[1] - d[2] - 2 * d[3] + d[4];
    v[5] = 4 * d[1] - 5 * d[3] + d[5];
}
__device__ void weight_1d(const float* g, float* u) {
    u[0] = g[0] * .25f;
    u[1] = -(g[0] + g[1] + g[2]) / 6;
    u[2] = (-g[0] + g[1] - g[2]) / 6;
    u[3] = (g[0] + 2 * g[1] + 4 * g[2]) / 24;
    u[4] = (g[0] - 2 * g[1] + 4 * g[2]) / 24;
    u[5] = g[2];
}
__device__ void output_1d(const float* p, float* o) {
    float a = p[1] + p[2], b = p[1] - p[2], c = p[3] + p[4], d = p[3] - p[4];
    o[0] = p[0] + a + c;
    o[1] = b + 2 * d;
    o[2] = a + 4 * c;
    o[3] = b + 8 * d + p[5];
}
__global__ void transform_weight(const half* raw, half* u, int cin, int cout, int kt, int raw_kt) {
    int idx = blockIdx.x * 256 + threadIdx.x, total = cin * cout * kt;
    if (idx >= total)
        return;
    int in = idx % cin, depth = idx / cin % kt, out = idx / (cin * kt);
    float tmp[6][3];
    for (int row = 0; row < 3; ++row) {
        float g[3], v[6];
        for (int col = 0; col < 3; ++col) {
            g[col] = float(raw[(((out * cin + in) * raw_kt + depth) * 3 + row) * 3 + col]);
            for (int tap = depth + 1; tap < depth + raw_kt / kt; ++tap)
                g[col] += float(raw[(((out * cin + in) * raw_kt + tap) * 3 + row) * 3 + col]);
        }
        weight_1d(g, v);
        for (int col = 0; col < 6; ++col)
            tmp[col][row] = v[col];
    }
    for (int col = 0; col < 6; ++col) {
        float ucol[6];
        weight_1d(tmp[col], ucol);
        for (int row = 0; row < 6; ++row)
            u[(row * 6 + col) * size_t(total) + idx] = ucol[row];
    }
}
template <bool Interior>
__device__ __forceinline__ void transform_plane(const half* plane, half* v, int y0, int x0, int h,
                                                int w, int c, int stride) {
    float tmp[6][6];
    for (int row = 0; row < 6; ++row) {
        float d[6], vrow[6];
        for (int col = 0; col < 6; ++col) {
            int y = y0 + row, xx = x0 + col;
            d[col] = (Interior || (unsigned(y) < unsigned(h) && unsigned(xx) < unsigned(w)))
                         ? float(plane[(size_t(y) * w + xx) * c])
                         : 0.f;
        }
        input_1d(d, vrow);
        for (int col = 0; col < 6; ++col)
            tmp[col][row] = vrow[col];
    }
    for (int col = 0; col < 6; ++col) {
        float vcol[6];
        input_1d(tmp[col], vcol);
        for (int row = 0; row < 6; ++row)
            v[size_t(row * 6 + col) * stride] = vcol[row];
    }
}
__global__ void transform_input(const half* x, const half* tail, half* v, int first, int nx, int h,
                                int w, int c, int halo, int pad) {
    int tile = first + blockIdx.x, frame = blockIdx.y, ch = blockIdx.z * blockDim.x + threadIdx.x;
    int y0 = (tile / nx) * 4 - pad, x0 = (tile % nx) * 4 - pad;
    const half* plane = frame < halo && tail ? tail + size_t(frame) * h * w * c
                                             : x + size_t(max(0, frame - halo)) * h * w * c;
    int stride = gridDim.x * gridDim.y * c;
    v += (blockIdx.x * gridDim.y + frame) * c + ch;
    if (y0 >= 0 && x0 >= 0 && y0 + 5 < h && x0 + 5 < w)
        transform_plane<true>(plane + ch, v, y0, x0, h, w, c, stride);
    else
        transform_plane<false>(plane + ch, v, y0, x0, h, w, c, stride);
}
template <class T>
__global__ void transform_output(const T* products, const half* bias, half* out, int first, int count,
                                 int nx, int h, int w, int c) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= count * c)
        return;
    int ch = i % c, tile = first + i / c;
    int y0 = (tile / nx) * 4, x0 = (tile % nx) * 4;
    float tmp[4][6];
    for (int row = 0; row < 6; ++row) {
        float p[6], v[4];
        for (int col = 0; col < 6; ++col)
            p[col] = float(products[size_t(row * 6 + col) * count * c + i]);
        output_1d(p, v);
        for (int col = 0; col < 4; ++col)
            tmp[col][row] = v[col];
    }
    for (int col = 0; col < 4; ++col) {
        float a[4];
        output_1d(tmp[col], a);
        for (int row = 0; row < 4; ++row)
            if (y0 + row < h && x0 + col < w)
                out[((size_t(y0 + row) * w + x0 + col) * c) + ch] = a[row] + float(bias[ch]);
    }
}
} // namespace
void winograd_conv(Compute& g, DeviceWeights& weights, const std::string& key, const Tensor& x,
                   const half* tail, Tensor& y, int kt, int pad, WinogradOutput post) {
    if (!weights.reference_vae_order && x.c >= 128 && y.c >= 128 && x.h >= 48 && x.w >= 48) {
        winograd6(g, weights, key, x, tail, y, kt, pad, post);
        return;
    }
    // At the causal head all temporal taps read the same first image.
    // Sum the three filters once, before the spatial transform.
    const int raw_kt = kt;
    if (!weights.reference_vae_order && !tail && x.t == 1)
        kt = 1;
    Buffer local_filter;
    auto& u = kt == raw_kt && weights.cache_winograd_weights ? weights.cache[key + "@winograd"]
                                                             : local_filter;
    int k = kt * x.c;
    if (!u.storage) {
        weights.cache.erase(key + "@F6");
        u = Buffer(size_t(36) * k * y.c * 2);
        auto raw = weights.get(key + ".weight");
        transform_weight<<<grid(k * y.c), 256>>>(raw.as<half>(), u.as<half>(), x.c, y.c, kt, raw_kt);
        if (weights.cache_winograd_weights)
            weights.cache.erase(key + ".weight");
    }
    auto bias = weights.get(key + ".bias");
    int nx = (y.w + 3) / 4, tiles = nx * ((y.h + 3) / 4);
    const int batch = std::min(512, tiles), tc = (x.t + kt - 1) * x.c;
    // Retain FP32 inverse-transform inputs on deep, low-resolution stages.
    bool precise = k >= 1536 && y.h * y.w <= 16384;
    Buffer v(size_t(36) * batch * tc * 2), products(size_t(36) * batch * y.c * (precise ? 4 : 2));
    const float one = 1, zero = 0;
    for (int start = 0; start < tiles; start += batch) {
        int n = std::min(batch, tiles - start);
        int threads = std::min(x.c, 128);
        transform_input<<<dim3(n, x.t + kt - 1, x.c / threads), threads>>>(
            x.data(), tail, v.as<half>(), start, nx, x.h, x.w, x.c, kt - 1, pad);
        for (int f = 0; f < y.t; ++f) {
            GPU(cublasGemmStridedBatchedEx(
                g.blas, CUBLAS_OP_T, CUBLAS_OP_N, y.c, n, k, &one, u.storage.get(), CUDA_R_16F, k,
                size_t(y.c) * k, v.as<half>() + f * x.c, CUDA_R_16F, tc, size_t(n) * tc, &zero,
                products.storage.get(), precise ? CUDA_R_32F : CUDA_R_16F, y.c, size_t(y.c) * n, 36,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            auto emit = [&](auto* data) {
                transform_output<<<(n * y.c + 127) / 128, 128>>>(data, bias.as<half>(),
                                                                 y.data() + size_t(f) * y.h * y.w * y.c,
                                                                 start, n, nx, y.h, y.w, y.c);
            };
            if (precise)
                emit(products.as<float>());
            else
                emit(products.as<half>());
        }
    }
    if (post.residual) {
        if (post.moments)
            *post.moments = add_with_moments(y, *post.residual);
        else
            add(y, *post.residual);
    } else if (post.moments) {
        *post.moments = {};
    }
}
