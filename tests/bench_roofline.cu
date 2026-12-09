#include "quant.cuh"
#include <algorithm>
#include <array>
#include <cstdio>
#include <string>
#include <vector>

namespace {
template <class T> __global__ void fill(T* data, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        data[i] = T(float(int((unsigned(i) * 2654435761u) >> 20) - 2048) / 2048.f);
}
__global__ void copy_vectors(const uint4* src, uint4* dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = src[i];
}
template <class Run>
void measure(const std::string& name, Run run, double work, const char* unit, double denominator) {
    cudaEvent_t begin, end;
    GPU(cudaEventCreate(&begin));
    GPU(cudaEventCreate(&end));
    auto elapsed = [&](int count) {
        GPU(cudaEventRecord(begin));
        for (int i = 0; i < count; ++i)
            run();
        GPU(cudaEventRecord(end));
        GPU(cudaEventSynchronize(end));
        float ms;
        GPU(cudaEventElapsedTime(&ms, begin, end));
        return ms / count;
    };
    elapsed(4);
    int reps = std::clamp(int(100.f / elapsed(4)), 4, 4000);
    std::array<float, 7> times;
    for (float& t : times)
        t = elapsed(reps);
    std::sort(times.begin(), times.end());
    double ms = times[times.size() / 2];
    std::printf("%s %.4f ms %.2f %s\n", name.c_str(), ms, work / (ms * .001 * denominator), unit);
    std::fflush(stdout);
    GPU(cudaEventDestroy(end));
    GPU(cudaEventDestroy(begin));
}
void bandwidth() {
    constexpr size_t bytes = 128ull << 20;
    Buffer src(bytes), dst(bytes);
    fill<<<grid(bytes / 2), 256>>>(src.as<half>(), bytes / 2);
    measure(
        "128 MiB copy, read + write",
        [&] {
            copy_vectors<<<grid(bytes / sizeof(uint4)), 256>>>(src.as<uint4>(), dst.as<uint4>(),
                                                               bytes / sizeof(uint4));
        },
        2. * bytes, "GB/s", 1e9);
}
void vae_gemm(Compute& g, int ci, int co, bool reference) {
    // Use the release LD, temporal offsets and coefficient count for each transform.
    const int n = reference ? 512 : (ci >= 256 ? 128 : 256), planes = reference ? 36 : 64;
    constexpr int frames = 4, taps = 3;
    int k = ci * taps, ld = (frames + taps - 1) * ci;
    // All three reference shapes use high-resolution feature maps.
    bool fp32 = !reference && ci > 256;
    Buffer u(size_t(planes) * co * k * sizeof(half)), v(size_t(planes) * n * ld * sizeof(half));
    size_t product_bytes = fp32 ? sizeof(float) : sizeof(half);
    Buffer product(size_t(planes) * n * co * (reference ? 1 : frames) * product_bytes);
    int matrix_count = planes * frames;
    Buffer device_pointers;
    if (!reference) {
        std::vector<void*> pointers(3 * matrix_count);
        for (int plane = 0; plane < planes; ++plane) {
            for (int frame = 0; frame < frames; ++frame) {
                int i = plane * frames + frame;
                pointers[i] = u.as<half>() + size_t(plane) * co * k;
                pointers[matrix_count + i] = v.as<half>() + size_t(plane) * n * ld + frame * ci;
                pointers[2 * matrix_count + i] =
                    product.as<unsigned char>() +
                    (size_t(frame) * planes + plane) * n * co * product_bytes;
            }
        }
        device_pointers = Buffer(pointers.size() * sizeof(void*));
        GPU(cudaMemcpy(device_pointers.storage.get(), pointers.data(), pointers.size() * sizeof(void*),
                       cudaMemcpyHostToDevice));
    }
    fill<<<grid(size_t(planes) * co * k), 256>>>(u.as<half>(), size_t(planes) * co * k);
    fill<<<grid(size_t(planes) * n * ld), 256>>>(v.as<half>(), size_t(planes) * n * ld);
    const float one = 1.f, zero = 0.f;
    measure(
        std::string(reference ? "VAE F4" : "VAE F6") + " FP16 FP32-acc " + std::to_string(ci) + "x" +
            std::to_string(co),
        [&] {
            if (!reference) {
                auto ptr = device_pointers.as<void*>();
                GPU(cublasGemmBatchedEx(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, co, n, k, &one, ptr,
                                        CUDA_R_16F, k, ptr + matrix_count, CUDA_R_16F, ld, &zero,
                                        ptr + 2 * matrix_count, fp32 ? CUDA_R_32F : CUDA_R_16F, co,
                                        matrix_count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                return;
            }
            for (int f = 0; f < frames; ++f)
                GPU(cublasGemmStridedBatchedEx(
                    g.blas, CUBLAS_OP_T, CUBLAS_OP_N, co, n, k, &one, u.as<half>(), CUDA_R_16F, k,
                    size_t(co) * k, v.as<half>() + f * ci, CUDA_R_16F, ld, size_t(n) * ld, &zero,
                    product.storage.get(), fp32 ? CUDA_R_32F : CUDA_R_16F, co, size_t(n) * co, planes,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        },
        2. * planes * frames * n * co * k, "TFLOP/s", 1e12);
}
void projections(Compute& g, bool fp4) {
    Weights file(std::filesystem::path(model_root) / (fp4 ? fp4_name : int8_name));
    DeviceWeights weights(file, true);
    for (auto name :
         {"attn.proj_qkv.vid", "attn.proj_out.vid", "mlp.vid.proj_in", "mlp.vid.proj_out"}) {
        auto key = std::string("blocks.0.") + name;
        const auto& shape = file[key + ".weight"].shape;
        int m = 8192, n = shape[0], k = shape[1] * (fp4 ? 2 : 1);
        Tensor x(1, 1, m, k);
        fill<<<grid(x.size()), 256>>>(x.bf(), x.size());
        measure(
            std::string(fp4 ? "DiT NVFP4 " : "DiT INT8 ") + name,
            [&] {
                if (std::string_view(name) == "mlp.vid.proj_out")
                    projection_from_gelu(g, weights, x, key);
                else
                    projection(g, weights, x, key);
            },
            2. * m * n * k, "effective TOPS", 1e12);
    }
}
} // namespace
int main() try {
    Compute gpu;
    bandwidth();
    for (bool reference : {true, false})
        for (int width : {128, 256, 512})
            vae_gemm(gpu, width, width, reference);
    projections(gpu, false);
    projections(gpu, true);
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
