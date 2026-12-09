#include "fp4.cuh"
#include "int8_gemm.cuh"
#include "quant.cuh"
#include <array>
#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
using Reduce = cub::BlockReduce<float, 256>;

// One CTA rotates and quantizes one token. The row maximum uses the FP32 rotation,
// while the quantization step uses BF16-rounded values from shared memory.
struct alignas(8) Brain4 {
    Brain x[4];
};
__device__ __forceinline__ float signed_sum4(float a, float b, float c, float d, int digit) {
    return .5f * ((((digit == 3 ? -a : a) + (digit == 2 ? -b : b)) + (digit == 1 ? -c : c)) +
                  (digit == 0 ? -d : d));
}
template <bool Gelu>
__global__ void pack_int8(const Brain* input, int8_t* packed, float* scales, int k) {
    extern __shared__ Brain4 rotated[];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    size_t row = size_t(blockIdx.x) * k;
    const auto* vectors = reinterpret_cast<const Brain4*>(input + row);
    float maximum = 0;
    for (int group = warp; group < k / 256; group += 8) {
        float vals[2][4];
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            auto raw = vectors[group * 64 + part * 32 + lane];
            if constexpr (Gelu) {
                for (int j = 0; j < 4; ++j)
                    raw.x[j] = gelu_bf16(raw.x[j]);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q)
                vals[part][q] =
                    signed_sum4(float(raw.x[0]), float(raw.x[1]), float(raw.x[2]), float(raw.x[3]), q);
        }
#pragma unroll
        for (int stride = 1; stride <= 4; stride *= 4) {
            int digit = (lane / stride) % 4, base = lane - digit * stride;
#pragma unroll
            for (int part = 0; part < 2; ++part) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float v = vals[part][q];
                    vals[part][q] = signed_sum4(__shfl_sync(0xffffffff, v, base),
                                                __shfl_sync(0xffffffff, v, base + stride),
                                                __shfl_sync(0xffffffff, v, base + 2 * stride),
                                                __shfl_sync(0xffffffff, v, base + 3 * stride), digit);
                }
            }
        }
        Brain4 result[2];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int lo = lane & 15;
            float a = __shfl_sync(0xffffffff, vals[0][q], lo),
                  b = __shfl_sync(0xffffffff, vals[0][q], lo + 16),
                  c = __shfl_sync(0xffffffff, vals[1][q], lo),
                  d = __shfl_sync(0xffffffff, vals[1][q], lo + 16);
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                float v = signed_sum4(a, b, c, d, lane / 16 + 2 * part);
                result[part].x[q] = v;
                maximum = fmaxf(maximum, fabsf(v));
            }
        }
        rotated[group * 64 + lane] = result[0];
        rotated[group * 64 + 32 + lane] = result[1];
    }
    __shared__ Reduce::TempStorage temp;
    __shared__ float inv;
    float peak = Reduce(temp).Reduce(maximum, cuda::maximum<>{});
    if (!threadIdx.x) {
        float scale = fmaxf(peak * (1.f / 127), 1.e-30f);
        scales[blockIdx.x] = scale;
        inv = 1.f / float(Brain(scale));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < k / 4; i += 256) {
        auto v = rotated[i];
        unsigned bytes = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float f = float(Brain(float(v.x[j]) * inv));
            bytes |= (unsigned(min(127, max(-128, __float2int_rn(f)))) & 255u) << (j * 8);
        }
        reinterpret_cast<unsigned*>(packed + row)[i] = bytes;
    }
}
__global__ void scale_i32(const int* acc, Brain* out, const float* a, const float* w, const Brain* bias,
                          int n) {
    int row = blockIdx.y, c4 = blockIdx.x * 128 + threadIdx.x;
    if (c4 >= n / 4)
        return;
    size_t idx = size_t(row) * (n / 4) + c4;
    auto v = reinterpret_cast<const int4*>(acc)[idx];
    auto b = reinterpret_cast<const float4*>(w)[c4];
    float s = a[row];
    Brain4 q{};
    if (bias)
        q = reinterpret_cast<const Brain4*>(bias)[c4];
    q.x[0] = float(v.x) * s * b.x + float(q.x[0]);
    q.x[1] = float(v.y) * s * b.y + float(q.x[1]);
    q.x[2] = float(v.z) * s * b.z + float(q.x[2]);
    q.x[3] = float(v.w) * s * b.w + float(q.x[3]);
    reinterpret_cast<Brain4*>(out)[idx] = q;
}
static Tensor int8_linear(Compute& g, DeviceWeights& weights, const Tensor& x, const std::string& key,
                          bool gelu = false) {
    const auto& w = weights.file[key + ".weight"];
    int m = x.rows(), n = w.shape.at(0), k = x.c;
    if (k % 256 || w.shape.at(1) != k ||
        weights.file[key + ".weight_scale"].bytes.size() != size_t(n) * 4)
        throw std::runtime_error("invalid INT8 ConvRot shape: " + key);
    Tensor y(x.t, x.h, x.w, n);
    // Bound the lifetime of the INT32 accumulator and keep odd text sequence lengths supported.
    for (int start = 0; start < m; start += 8192) {
        int count = std::min(8192, m - start), pad = (count + 3) / 4 * 4;
        Buffer qx(size_t(pad) * k), scales(size_t(count) * 4);
        auto pack = [&]<bool Gelu>() {
            pack_int8<Gelu><<<count, 256, k * sizeof(Brain)>>>(x.bf() + size_t(start) * k,
                                                               qx.as<int8_t>(), scales.as<float>(), k);
        };
        if (gelu)
            pack.template operator()<true>();
        else
            pack.template operator()<false>();
        if (pad > count)
            GPU(cudaMemsetAsync(qx.as<int8_t>() + size_t(count) * k, 0, size_t(pad - count) * k));
        if (count >= 256) {
            auto matrix = weights.get(key + ".weight");
            auto scale = weights.get(key + ".weight_scale");
            const Brain* bias =
                weights.file.contains(key + ".bias") ? weights.get(key + ".bias").as<Brain>() : nullptr;
            if (scaled_int8_gemm(qx.as<int8_t>(), matrix.as<int8_t>(), scales.as<float>(),
                                 scale.as<float>(), bias, y.bf() + size_t(start) * n, count, n, k))
                continue;
        }
        Buffer acc(size_t(pad) * n * 4);
        int one = 1, zero = 0;
        GPU(cublasGemmEx(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, pad, k, &one,
                         weights.get(key + ".weight").storage.get(), CUDA_R_8I, k, qx.storage.get(),
                         CUDA_R_8I, k, &zero, acc.storage.get(), CUDA_R_32I, n, CUBLAS_COMPUTE_32I,
                         CUBLAS_GEMM_DEFAULT));
        const Brain* bias =
            weights.file.contains(key + ".bias") ? weights.get(key + ".bias").as<Brain>() : nullptr;
        scale_i32<<<dim3((n + 511) / 512, count), 128>>>(
            acc.as<int>(), y.bf() + size_t(start) * n, scales.as<float>(),
            weights.get(key + ".weight_scale").as<float>(), bias, n);
    }
    return y;
}
template <bool Gelu> __global__ void amax(const Brain4* input, int vectors, int* maximum) {
    float peak = Gelu ? -INFINITY : 0.f;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < vectors; i += gridDim.x * 256) {
        auto p = input[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = float(p.x[j]);
            peak = fmaxf(peak, Gelu ? v : fabsf(v));
        }
    }
    __shared__ Reduce::TempStorage temp;
    float block = Reduce(temp).Reduce(peak, cuda::maximum<>{});
    if constexpr (Gelu) {
        // GELU is monotone for x>=0. The largest negative-input magnitude
        // is under 0.18, while GELU(1) exceeds 0.84 (also after BF16 rounding).
        __shared__ int scan;
        if (!threadIdx.x) {
            scan = block < 1.f;
            if (!scan)
                atomicMax(maximum, __float_as_int(float(gelu_bf16(Brain(block)))));
        }
        __syncthreads();
        if (!scan)
            return;
        peak = 0;
        for (int i = blockIdx.x * 256 + threadIdx.x; i < vectors; i += gridDim.x * 256) {
            auto p = input[i];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                peak = fmaxf(peak, fabsf(float(gelu_bf16(p.x[j]))));
        }
        block = Reduce(temp).Reduce(peak, cuda::maximum<>{});
    }
    if (!threadIdx.x)
        atomicMax(maximum, __float_as_int(block));
}
template <bool Gelu>
__global__ void pack_fp4(const Brain4* input, uint16_t* output, uint8_t* scales, const float* maximum,
                         int rows, int k) {
    int row = blockIdx.x, col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= k / 4)
        return;
    size_t index = size_t(row) * (k / 4) + col;
    Brain4 values{};
    if (row < rows) {
        values = input[index];
        if constexpr (Gelu) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                values.x[j] = gelu_bf16(values.x[j]);
        }
    }
    float mx = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        mx = fmaxf(mx, fabsf(float(values.x[j])));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    float global = fmaxf(float(Brain(*maximum / (448.f * 6.f))), 1.e-12f);
    __nv_fp8_e4m3 scale(fminf(448.f, mx / (6.f * global)));
    int block = col / 4;
    if (!(col % 4)) {
        int offset =
            ((row / 128) * (k / 64) + block / 4) * 512 + row % 32 * 16 + row % 128 / 32 * 4 + block % 4;
        scales[offset] = scale.__x;
    }
    float divisor = float(scale) * global;
    if (global == 1.e-12f) {
        // The floor is a full FP32 constant. Use CUDA's original quotient rounding here.
        auto pair = [&](int j) {
            float a = divisor ? float(values.x[j]) / divisor : 0.f;
            float b = divisor ? float(values.x[j + 1]) / divisor : 0.f;
            return __nv_cvt_float2_to_fp4x2(make_float2(b, a), __NV_E2M1, cudaRoundNearest);
        };
        output[index] = uint16_t(pair(0)) | (uint16_t(pair(2)) << 8);
        return;
    }
    unsigned a = fp4_code(values.x[0], divisor), b = fp4_code(values.x[1], divisor);
    unsigned c = fp4_code(values.x[2], divisor), d = fp4_code(values.x[3], divisor);
    output[index] = (a << 4) | b | (c << 12) | (d << 8);
}
__global__ void fp4_scalars(float* values, const float* maximum, float weight_scale) {
    values[0] = float(Brain(*maximum / (448.f * 6.f))) * weight_scale;
    values[1] = 0;
}
__global__ void reduce_row_peaks(const float* rows, int count, int* maximum) {
    float mx = 0;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < count; i += gridDim.x * 256)
        mx = fmaxf(mx, rows[i]);
    __shared__ Reduce::TempStorage tmp;
    float peak = Reduce(tmp).Reduce(mx, cuda::maximum<>{});
    if (!threadIdx.x)
        atomicMax(maximum, __float_as_int(peak));
}
struct LtCall {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{}, b{}, c{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t algorithm{};
    ~LtCall() {
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(c);
        cublasLtMatrixLayoutDestroy(b);
        cublasLtMatrixLayoutDestroy(a);
        cublasLtMatmulDescDestroy(op);
    }
};
struct FP4Dispatch {
    std::map<std::array<int, 4>, LtCall> plans;
};
static Tensor fp4_linear(Compute& g, DeviceWeights& weights, const Tensor& x, const std::string& key,
                         bool gelu = false, const float* row_peaks = nullptr) {
    auto& w = weights.file[key + ".weight"];
    int rows = x.rows(), pad = (rows + 15) / 16 * 16, k = x.c, n = w.shape.at(0);
    if (w.shape.at(1) * 2 != k || k % 64 || n % 16)
        throw std::runtime_error("invalid NVFP4 shape: " + key);
    Buffer maximum(sizeof(float));
    GPU(cudaMemsetAsync(maximum.storage.get(), 0, 4));
    auto scan = [&]<bool Gelu>() {
        amax<Gelu><<<std::min(1024, grid(x.size() / 4)), 256>>>(x.buf.as<Brain4>(), x.size() / 4,
                                                                maximum.as<int>());
    };
    if (row_peaks)
        reduce_row_peaks<<<std::min(grid(rows), 256), 256>>>(row_peaks, rows, maximum.as<int>());
    else if (gelu)
        scan.template operator()<true>();
    else
        scan.template operator()<false>();
    Buffer packed(size_t(pad) * k / 2), sf(size_t((pad + 127) / 128 * 128) * (k / 16)),
        acc(size_t(n) * pad * 2);
    auto pack = [&]<bool Gelu>() {
        pack_fp4<Gelu><<<dim3(pad, (k / 4 + 255) / 256), 256>>>(
            x.buf.as<Brain4>(), packed.as<uint16_t>(), sf.as<uint8_t>(), maximum.as<float>(), rows, k);
    };
    if (gelu)
        pack.template operator()<true>();
    else
        pack.template operator()<false>();
    if (!g.fp4_dispatch)
        g.fp4_dispatch = std::make_shared<FP4Dispatch>();
    bool has_bias = weights.file.contains(key + ".bias");
    auto& call = g.fp4_dispatch->plans[{pad, n, k, int(has_bias)}];
    bool first = call.op == nullptr;
    if (first) {
        GPU(cublasLtMatmulDescCreate(&call.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        auto pointer_mode = CUBLASLT_POINTER_MODE_DEVICE;
        auto transpose = CUBLAS_OP_T;
        GPU(cublasLtMatmulDescSetAttribute(call.op, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pointer_mode,
                                           sizeof(pointer_mode)));
        GPU(cublasLtMatmulDescSetAttribute(call.op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose,
                                           sizeof(transpose)));
        auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        for (auto attr : {CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_DESC_B_SCALE_MODE})
            GPU(cublasLtMatmulDescSetAttribute(call.op, attr, &mode, sizeof(mode)));
        if (has_bias) {
            auto epi = CUBLASLT_EPILOGUE_BIAS;
            GPU(cublasLtMatmulDescSetAttribute(call.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi,
                                               sizeof(epi)));
        }
        GPU(cublasLtMatrixLayoutCreate(&call.a, CUDA_R_4F_E2M1, k, n, k));
        GPU(cublasLtMatrixLayoutCreate(&call.b, CUDA_R_4F_E2M1, k, pad, k));
        GPU(cublasLtMatrixLayoutCreate(&call.c, CUDA_R_16BF, n, pad, n));
        GPU(cublasLtMatmulPreferenceCreate(&call.pref));
        GPU(cublasLtMatmulPreferenceSetAttribute(call.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &g.scratch, sizeof(g.scratch)));
    }
    void* as = weights.get(key + ".weight_scale").storage.get();
    void* bs = sf.storage.get();
    GPU(cublasLtMatmulDescSetAttribute(call.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &as, sizeof(as)));
    GPU(cublasLtMatmulDescSetAttribute(call.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &bs, sizeof(bs)));
    if (has_bias) {
        void* bias = weights.get(key + ".bias").storage.get();
        GPU(cublasLtMatmulDescSetAttribute(call.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
                                           sizeof(bias)));
    }
    if (first) {
        int count = 0;
        GPU(cublasLtMatmulAlgoGetHeuristic(g.lt, call.op, call.a, call.b, call.c, call.c, call.pref, 1,
                                           &call.algorithm, &count));
        if (!count)
            throw std::runtime_error("no NVFP4 cuBLASLt algorithm: " + key);
    }
    float sw;
    std::memcpy(&sw, weights.file[key + ".weight_scale_2"].bytes.data(), sizeof sw);
    Buffer scalars(2 * sizeof(float));
    fp4_scalars<<<1, 1>>>(scalars.as<float>(), maximum.as<float>(), sw);
    GPU(cublasLtMatmul(g.lt, call.op, scalars.as<float>(), weights.get(key + ".weight").storage.get(),
                       call.a, packed.storage.get(), call.b, scalars.as<float>() + 1, acc.storage.get(),
                       call.c, acc.storage.get(), call.c, &call.algorithm.algo, g.work.storage.get(),
                       g.scratch, 0));
    Tensor y;
    y.t = x.t;
    y.h = x.h;
    y.w = x.w;
    y.c = n;
    y.buf = std::move(acc);
    return y;
}
Tensor projection(Compute& g, DeviceWeights& weights, const Tensor& x, const std::string& key) {
    auto& type = weights.file[key + ".weight"].dtype;
    if (type == "I8")
        return int8_linear(g, weights, x, key);
    if (type == "U8")
        return fp4_linear(g, weights, x, key);
    return linear(g, weights, x, key);
}

Tensor projection_from_gelu(Compute& g, DeviceWeights& w, const Tensor& input, const std::string& key) {
    if (w.file[key + ".weight"].dtype == "I8")
        return int8_linear(g, w, input, key, true);
    return fp4_linear(g, w, input, key, true);
}

Tensor fp4_projection_with_peaks(Compute& g, DeviceWeights& weights, const Tensor& x,
                                 const std::string& key, const Buffer& peaks) {
    return fp4_linear(g, weights, x, key, false, peaks.as<float>());
}
