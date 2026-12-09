#include "gpu.cuh"
#include <algorithm>
#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>

void check(cudaError_t s, const char* f) {
    if (s == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        throw DeviceMemoryError(std::string(f) + ": CUDA allocation budget exhausted");
    }
    if (s != cudaSuccess)
        throw std::runtime_error(std::string(f) + ": " + cudaGetErrorString(s));
}
void check(cudnnStatus_t s, const char* f) {
    if (s == CUDNN_STATUS_ALLOC_FAILED)
        throw DeviceMemoryError(f);
    if (s != CUDNN_STATUS_SUCCESS)
        throw std::runtime_error(std::string(f) + ": " + cudnnGetErrorString(s));
}
void check(cublasStatus_t s, const char* f) {
    if (s == CUBLAS_STATUS_ALLOC_FAILED)
        throw DeviceMemoryError(f);
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(f) + ": " + cublasGetStatusString(s));
}
Buffer::Buffer(size_t bytes) {
    void* p{};
    auto status = cudaMallocAsync(&p, bytes, 0);
    if (status == cudaErrorMemoryAllocation) {
        // Return completed frees and unused pool pages before reducing the compute batch.
        cudaGetLastError();
        GPU(cudaStreamSynchronize(0));
        int device;
        cudaMemPool_t pool;
        GPU(cudaGetDevice(&device));
        GPU(cudaDeviceGetMemPool(&pool, device));
        GPU(cudaMemPoolTrimTo(pool, 0));
        status = cudaMallocAsync(&p, bytes, 0);
    }
    check(status, "cudaMallocAsync");
    storage = {p, [](void* ptr) { cudaFreeAsync(ptr, 0); }};
}
Tensor::Tensor(int frames, int height, int width, int channels)
    : t(frames), h(height), w(width), c(channels) {
    if (t <= 0 || h <= 0 || w <= 0 || c <= 0)
        throw std::runtime_error("empty tensor");
    buf = Buffer(size() * sizeof(half));
}
int grid(size_t n) {
    return static_cast<int>((n + 255) / 256);
}
Tensor Tensor::frame_slice(int start, int count) const {
    if (start < 0 || count < 1 || start > t - count)
        throw std::runtime_error("invalid temporal slice");
    Tensor view = *this;
    view.t = count;
    view.buf.storage = std::shared_ptr<void>(buf.storage, data() + size_t(start) * h * w * c);
    return view;
}
Compute::Compute() {
    cudaDeviceProp device{};
    GPU(cudaGetDeviceProperties(&device, 0));
    if (device.major != 12 || device.minor != 0)
        throw std::runtime_error("this build targets Blackwell sm_120");
    if (cudnnGetVersion() < 92900)
        throw std::runtime_error("cuDNN 9.29 or newer is required; check the runtime library path");
    GPU(cudnnCreate(&dnn));
    GPU(cublasCreate(&blas));
    GPU(cublasLtCreate(&lt));
    work = Buffer(scratch);
    cudaMemPool_t pool;
    GPU(cudaDeviceGetDefaultMemPool(&pool, 0));
    uint64_t keep = 512ull << 20;
    GPU(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep));
}
Compute::~Compute() {
    cublasLtDestroy(lt);
    cublasDestroy(blas);
    cudnnDestroy(dnn);
}
__global__ void from_bf16(half* dest, const __nv_bfloat16* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dest[i] = __float2half(__bfloat162float(src[i]));
}
__global__ void to_brain(Brain* dst, const half* src, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        dst[i] = float(src[i]);
}
Buffer DeviceWeights::get(const std::string& key) {
    auto it = cache.find(key);
    if (it != cache.end())
        return it->second;
    const auto& w = file[key];
    Buffer value(w.bytes.size());
    GPU(cudaMemcpyAsync(value.storage.get(), w.bytes.data(), w.bytes.size(), cudaMemcpyHostToDevice));
    if (brain && w.dtype == "F16") {
        Buffer converted(w.bytes.size());
        int n = w.bytes.size() / 2;
        to_brain<<<grid(n), 256>>>(converted.as<Brain>(), value.as<half>(), n);
        value = converted;
    } else if (!brain && w.dtype == "BF16") {
        Buffer converted(w.bytes.size());
        int n = w.bytes.size() / 2;
        from_bf16<<<grid(n), 256>>>(converted.as<half>(), value.as<__nv_bfloat16>(), n);
        value = converted;
    }
    return cache.emplace(key, value).first->second;
}
__global__ void reorder_filter(half* dst, const half* src, int n, int cin, int volume) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int c = i % cin, v = i / cin % volume, k = i / (cin * volume);
        dst[i] = src[(k * cin + c) * volume + v];
    }
}
Buffer DeviceWeights::filter(const std::string& key) {
    auto tag = key + "@ndhwc";
    auto it = cache.find(tag);
    if (it != cache.end())
        return it->second;
    auto& w = file[key];
    if (w.dtype != "F16" || w.shape.size() != 5)
        throw std::runtime_error("invalid conv filter " + key);
    Buffer src = get(key), out(w.bytes.size());
    int n = w.bytes.size() / 2;
    reorder_filter<<<grid(n), 256>>>(out.as<half>(), src.as<half>(), n, w.shape[1],
                                     w.shape[2] * w.shape[3] * w.shape[4]);
    cache.erase(key);
    return cache.emplace(tag, out).first->second;
}
template <class T> __global__ void add_values(T* dst, const T* src, size_t n, int period) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = __hadd(dst[i], src[period ? i % period : i]);
}
__global__ void add_vectors(HalfVector* dst, const HalfVector* src, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = dst[i] + src[i];
}
void add(Tensor& x, const Tensor& y) {
    if (x.size() != y.size())
        throw std::runtime_error("residual shape mismatch");
    if (x.size() % 8 == 0 && ((uintptr_t(x.data()) | uintptr_t(y.data())) % alignof(HalfVector) == 0))
        add_vectors<<<grid(x.size() / 8), 256>>>(x.buf.as<HalfVector>(), y.buf.as<HalfVector>(),
                                                 x.size() / 8);
    else
        add_values<<<grid(x.size()), 256>>>(x.data(), y.data(), x.size(), 0);
}
void bias_add(Tensor& x, const half* bias) {
    add_values<<<grid(x.size()), 256>>>(x.data(), bias, x.size(), x.c);
}
Tensor linear(Compute& g, DeviceWeights& weights, const Tensor& x, const std::string& key) {
    auto& shape = weights.file[key + ".weight"].shape;
    if (shape.size() != 2 || shape[1] != x.c || weights.file[key + ".weight"].dtype != "F16")
        throw std::runtime_error("invalid FP16 linear " + key);
    Tensor y(x.t, x.h, x.w, shape[0]);
    auto w = weights.get(key + ".weight");
    const float one = 1, zero = 0;
    if (weights.brain && weights.file.contains(key + ".bias")) {
        cublasLtMatmulDesc_t desc;
        cublasLtMatrixLayout_t a, b, d;
        GPU(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        auto trans = CUBLAS_OP_T;
        auto epi = CUBLASLT_EPILOGUE_BIAS;
        auto bias = weights.get(key + ".bias").storage.get();
        GPU(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
        GPU(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
        GPU(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
                                           sizeof(bias)));
        GPU(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, x.c, y.c, x.c));
        GPU(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, x.c, x.rows(), x.c));
        GPU(cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, y.c, y.rows(), y.c));
        cublasStatus_t rc;
        if (key == "txt_in" && x.c == 5120 && x.rows() == 58) {
            // The reference Blackwell BF16 kernel rounds its running accumulator
            // after each 640 input features for the fixed text conditioning.
            for (int offset = 0; offset < x.c - 640; offset += 640) {
                const float beta = offset ? 1.f : 0.f;
                GPU(cublasGemmEx(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, y.c, x.rows(), 640, &one,
                                 w.as<Brain>() + offset, CUDA_R_16BF, x.c, x.bf() + offset, CUDA_R_16BF,
                                 x.c, &beta, y.bf(), CUDA_R_16BF, y.c, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT));
            }
            cublasLtMatrixLayoutDestroy(a);
            cublasLtMatrixLayoutDestroy(b);
            GPU(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, 640, y.c, x.c));
            GPU(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, 640, x.rows(), x.c));
            rc = cublasLtMatmul(g.lt, desc, &one, w.as<Brain>() + 4480, a, x.bf() + 4480, b, &one,
                                y.bf(), d, y.bf(), d, nullptr, g.work.storage.get(), g.scratch, 0);
        } else {
            rc = cublasLtMatmul(g.lt, desc, &one, w.storage.get(), a, x.bf(), b, &zero, y.bf(), d,
                                y.bf(), d, nullptr, g.work.storage.get(), g.scratch, 0);
        }
        cublasLtMatmulDescDestroy(desc);
        cublasLtMatrixLayoutDestroy(a);
        cublasLtMatrixLayoutDestroy(b);
        cublasLtMatrixLayoutDestroy(d);
        GPU(rc);
        return y;
    }
    auto type = weights.brain ? CUDA_R_16BF : CUDA_R_16F;
    GPU(cublasGemmEx(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, y.c, x.rows(), x.c, &one, w.storage.get(), type,
                     x.c, x.data(), type, x.c, &zero, y.data(), type, y.c, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT));
    if (weights.file.contains(key + ".bias")) {
        auto bias = weights.get(key + ".bias");
        if (weights.brain)
            add_values<<<grid(y.size()), 256>>>(y.bf(), bias.as<Brain>(), y.size(), y.c);
        else
            bias_add(y, bias.as<half>());
    }
    return y;
}
using Reduce = cub::BlockReduce<float, 256>;
template <class T> __global__ void softmax_rows(T* scores, int keys, float scale) {
    auto* row = scores + size_t(blockIdx.x) * keys;
    __shared__ Reduce::TempStorage tmp;
    __shared__ float mx, inv;
    float m = -INFINITY;
    for (int k = threadIdx.x; k < keys; k += 256)
        m = fmaxf(m, float(row[k]));
    float a = Reduce(tmp).Reduce(m, cuda::maximum<>{});
    if (!threadIdx.x)
        mx = a;
    __syncthreads();
    float sum = 0;
    for (int k = threadIdx.x; k < keys; k += 256)
        sum += expf((float(row[k]) - mx) * scale);
    float b = Reduce(tmp).Sum(sum);
    if (!threadIdx.x)
        inv = 1.f / b;
    __syncthreads();
    for (int k = threadIdx.x; k < keys; k += 256)
        row[k] = T(expf((float(row[k]) - mx) * scale) * inv);
}
Tensor attention(Compute& g, const Tensor& q, const Tensor& k, const Tensor& v, int heads, bool brain) {
    auto type = brain ? CUDA_R_16BF : CUDA_R_16F;
    int keys = k.rows(), queries = q.rows(), dim = q.c / heads;
    Tensor y(q.t, q.h, q.w, q.c);
    const int tile = std::min(queries, std::max(1, int((16ull << 20) / (2ull * heads * keys))));
    Buffer scores(size_t(tile) * keys * heads * 2);
    const float one = 1, zero = 0;
    for (int start = 0; start < queries; start += tile) {
        int count = std::min(tile, queries - start);
        GPU(cublasGemmStridedBatchedEx(
            g.blas, CUBLAS_OP_T, CUBLAS_OP_N, keys, count, dim, &one, k.data(), type, k.c, dim,
            q.data() + size_t(start) * q.c, type, q.c, dim, &zero, scores.storage.get(), type, keys,
            size_t(keys) * count, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        if (brain)
            softmax_rows<<<count * heads, 256>>>(scores.as<Brain>(), keys, 1.f / std::sqrt(float(dim)));
        else
            softmax_rows<<<count * heads, 256>>>(scores.as<half>(), keys, 1.f / std::sqrt(float(dim)));
        GPU(cublasGemmStridedBatchedEx(g.blas, CUBLAS_OP_N, CUBLAS_OP_N, dim, count, keys, &one,
                                       v.data(), type, v.c, dim, scores.storage.get(), type, keys,
                                       size_t(keys) * count, &zero, y.data() + size_t(start) * q.c,
                                       type, y.c, dim, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    return y;
}
// NHWC: a warp consumes every group of a pixel in one contiguous transaction sequence.
template <int G> struct alignas(G >= 8 ? 16 : 8) ChannelGroup {
    half value[G];
};
template <int G, bool Add>
__global__ void group_stats(ChannelGroup<G>* x, const ChannelGroup<G>* residual, float2* partial,
                            int pixels, int tiles) {
    int group = threadIdx.x % 32, warp = threadIdx.x / 32, frame = blockIdx.y;
    constexpr int block_pixels = 128;
    float sum = 0, squared = 0;
    for (int px = warp; px < block_pixels; px += 8) {
        int index = blockIdx.x * block_pixels + px;
        if (index < pixels) {
            size_t offset = (size_t(frame) * pixels + index) * 32 + group;
            auto values = x[offset];
            if constexpr (Add) {
                auto skip = residual[offset];
#pragma unroll
                for (int c = 0; c < G; ++c)
                    values.value[c] = __hadd(values.value[c], skip.value[c]);
                x[offset] = values;
            }
#pragma unroll
            for (int c = 0; c < G; ++c) {
                float v = float(values.value[c]);
                sum += v;
                squared += v * v;
            }
        }
    }
    __shared__ float2 parts[8][32];
    parts[warp][group] = make_float2(sum, squared);
    __syncthreads();
    if (!warp) {
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            auto v = parts[j][group];
            sum += v.x;
            squared += v.y;
        }
        partial[(frame * 32 + group) * tiles + blockIdx.x] = make_float2(sum, squared);
    }
}
__global__ void finalize_stats(const float2* partial, float2* stats, int tiles, int n) {
    float s = 0, ss = 0;
    for (int i = threadIdx.x; i < tiles; i += 256) {
        auto p = partial[blockIdx.x * tiles + i];
        s += p.x;
        ss += p.y;
    }
    __shared__ Reduce::TempStorage tmp;
    float a = Reduce(tmp).Sum(s);
    __syncthreads();
    float b = Reduce(tmp).Sum(ss);
    if (!threadIdx.x) {
        float mu = a / n;
        stats[blockIdx.x] = make_float2(mu, rsqrtf(fmaxf(0.f, b / n - mu * mu) + 1e-6f));
    }
}
Buffer finish_group_moments(const Buffer& partial, int frames, int tiles, int samples_per_group) {
    Buffer stats(size_t(frames) * 32 * sizeof(float2));
    finalize_stats<<<frames * 32, 256>>>(partial.as<float2>(), stats.as<float2>(), tiles,
                                         samples_per_group);
    return stats;
}
template <int G, bool Split>
__global__ void normalize(ChannelGroup<G>* y, const ChannelGroup<G>* x, const ChannelGroup<G>* w,
                          const ChannelGroup<G>* bias, const float2* stats, int pixels, bool silu,
                          ChannelGroup<G>* suffix, int prefix_frames) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= size_t(pixels) * 32)
        return;
    int group = i % 32;
    size_t offset = size_t(blockIdx.y) * pixels * 32 + i;
    auto p = stats[blockIdx.y * 32 + group];
    auto v = x[offset], scale = w[group], b = bias[group];
#pragma unroll
    for (int c = 0; c < G; ++c) {
        float f = (float(v.value[c]) - p.x) * p.y * float(scale.value[c]) + float(b.value[c]);
        v.value[c] = silu ? f / (1.f + expf(-f)) : f;
    }
    if constexpr (Split) {
        if (blockIdx.y >= prefix_frames) {
            suffix[offset - size_t(prefix_frames) * pixels * 32] = v;
            return;
        }
    }
    y[offset] = v;
}
// The FP4 quality reference sums the same eight elements in each CUDA lane
// before reducing the block. Keep this FP32 summation order for every input.
template <int G>
__global__ void reference_group_stats(const half* x, float2* partial, int pixels, int tiles) {
    constexpr int groups = 4;
    int lane = threadIdx.x & 3, first_group = blockIdx.y * groups, frame = blockIdx.z;
    float sums[groups]{}, squares[groups]{};
    for (int j = 0; j < 8; ++j) {
        int element = blockIdx.x * 2048 + j * 256 + threadIdx.x;
        uint2 pack{};
        if (element < pixels * G) {
            size_t pixel = size_t(frame) * pixels + element / G;
            auto* p = x + (pixel * 32 + first_group + lane) * G + (element % G / 4) * 4;
            pack = *reinterpret_cast<const uint2*>(p);
        }
#pragma unroll
        for (int g = 0; g < groups; ++g) {
            unsigned lo = __shfl_sync(0xffffffff, pack.x, g, groups);
            unsigned hi = __shfl_sync(0xffffffff, pack.y, g, groups);
            unsigned word = (lane & 2) ? hi : lo;
            float value = float(__ushort_as_half((lane & 1) ? word >> 16 : word));
            sums[g] += value;
            squares[g] += value * value;
        }
    }
    __shared__ Reduce::TempStorage temp;
#pragma unroll
    for (int g = 0; g < groups; ++g) {
        float a = Reduce(temp).Sum(sums[g]);
        __syncthreads();
        float b = Reduce(temp).Sum(squares[g]);
        __syncthreads();
        if (!threadIdx.x)
            partial[(frame * 32 + first_group + g) * tiles + blockIdx.x] = make_float2(a, b);
    }
}
static Buffer reference_moments(const Tensor& x) {
    int pixels = x.h * x.w, n = pixels * (x.c / 32), tiles = (n + 2047) / 2048;
    Buffer partial(size_t(x.t) * 32 * tiles * sizeof(float2)), stats(x.t * 32 * sizeof(float2));
    auto launch = [&]<int G>() {
        reference_group_stats<G>
            <<<dim3(tiles, 8, x.t), 256>>>(x.data(), partial.as<float2>(), pixels, tiles);
    };
    switch (x.c) {
    case 128:
        launch.template operator()<4>();
        break;
    case 256:
        launch.template operator()<8>();
        break;
    case 512:
        launch.template operator()<16>();
        break;
    default:
        throw std::runtime_error("unexpected reference norm width");
    }
    finalize_stats<<<x.t * 32, 256>>>(partial.as<float2>(), stats.as<float2>(), tiles, n);
    return stats;
}
template <int G, bool Add> Buffer moments(const Tensor& x, const Tensor* residual) {
    using Pack = ChannelGroup<G>;
    int pixels = x.h * x.w, tiles = (pixels + 127) / 128;
    Buffer partial(size_t(x.t) * 32 * tiles * sizeof(float2)), stats(x.t * 32 * sizeof(float2));
    group_stats<G, Add><<<dim3(tiles, x.t), 256>>>(x.buf.as<Pack>(),
                                                   Add ? residual->buf.as<Pack>() : nullptr,
                                                   partial.as<float2>(), pixels, tiles);
    finalize_stats<<<x.t * 32, 256>>>(partial.as<float2>(), stats.as<float2>(), tiles, pixels * G);
    return stats;
}
template <class F> auto with_group_width(int channels, F&& run) {
    switch (channels) {
    case 128:
        return run.template operator()<4>();
    case 256:
        return run.template operator()<8>();
    case 512:
        return run.template operator()<16>();
    default:
        throw std::runtime_error("unexpected VAE norm width");
    }
}
Buffer add_with_moments(Tensor& x, const Tensor& residual) {
    if (residual.size() != x.size())
        throw std::runtime_error("residual shape mismatch");
    return with_group_width(x.c, [&]<int G>() { return moments<G, true>(x, &residual); });
}
Tensor group_norm(DeviceWeights& weights, const Tensor& x, const std::string& key, bool silu,
                  const Buffer& previous, Tensor* last_two) {
    int pixels = x.h * x.w;
    Tensor y(last_two ? x.t - 2 : x.t, x.h, x.w, x.c);
    if (last_two)
        *last_two = Tensor(2, x.h, x.w, x.c);
    with_group_width(x.c, [&]<int G>() {
        using Pack = ChannelGroup<G>;
        Buffer stats = previous;
        if (!stats.storage)
            stats = weights.reference_vae_order ? reference_moments(x) : moments<G, false>(x, nullptr);
        auto launch = [&]<bool Split>() {
            normalize<G, Split><<<dim3(grid(size_t(pixels) * 32), x.t), 256>>>(
                y.buf.as<Pack>(), x.buf.as<Pack>(), weights.get(key + ".weight").as<Pack>(),
                weights.get(key + ".bias").as<Pack>(), stats.as<float2>(), pixels, silu,
                Split ? last_two->buf.as<Pack>() : nullptr, y.t);
        };
        if (last_two)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    });
    return y;
}
