#include "fp4.cuh"
#include "quant.cuh"
#include <cstdio>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

namespace {
__global__ void check_rounding(unsigned* errors) {
    unsigned bits = blockIdx.x * 256 + threadIdx.x;
    Brain x = __ushort_as_bfloat16(bits);
    if (!isfinite(float(x)))
        return;
    // Binary powers of two preserve the normal midpoint comparison. Cover
    // all BF16 tensor-scale significands at 1 and 2^-24.
    int exponent = blockIdx.z < 128 ? 127 : 103;
    float global = float(__ushort_as_bfloat16(exponent * 128 + blockIdx.z % 128));
    __nv_fp8_e4m3 block_scale;
    block_scale.__x = blockIdx.y;
    float divisor = float(block_scale) * global;
    unsigned ref =
        __nv_cvt_float_to_fp4(divisor ? float(x) / divisor : 0.f, __NV_E2M1, cudaRoundNearest);
    if (fp4_code(x, divisor) != ref)
        atomicAdd(errors, 1u);
}
__global__ void check_gelu_bounds(unsigned* errors) {
    unsigned code = blockIdx.x * 256 + threadIdx.x;
    Brain x = __ushort_as_bfloat16(code);
    if (!isfinite(float(x)))
        return;
    float v = float(gelu_bf16(x));
    if (code & 0x8000) {
        if (fabsf(v) >= float(gelu_bf16(Brain(1.f))))
            atomicAdd(errors, 1u);
    } else if (code < 0x7f7f && v > float(gelu_bf16(__ushort_as_bfloat16(code + 1)))) {
        atomicAdd(errors, 1u);
    }
}
__global__ void inputs(Brain* raw, Brain* activated, int count, int test) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    float t = float((unsigned(i) * 2654435761u) >> 16) / 65536;
    Brain value = test == 0 ? -8.f * t : test == 1 ? t - .5f : test == 2 ? 8.f * t - 4.f : 0.f;
    raw[i] = value;
    activated[i] = gelu_bf16(value);
}
__global__ void compare(const Brain* a, const Brain* b, int count, unsigned* errors) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count && __bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i]))
        atomicAdd(errors, 1u);
}
} // namespace
int main() try {
    Compute gpu;
    Buffer errors(sizeof(unsigned));
    GPU(cudaMemsetAsync(errors.storage.get(), 0, sizeof(unsigned)));
    check_rounding<<<dim3(256, 127, 256), 256>>>(errors.as<unsigned>());
    check_gelu_bounds<<<256, 256>>>(errors.as<unsigned>());
    Weights file(std::filesystem::path(model_root) / fp4_name);
    DeviceWeights weights(file, true);
    Tensor raw(1, 1, 65, 12288), activated(1, 1, 65, 12288);
    const std::string key = "blocks.0.mlp.vid.proj_out";
    for (int test = 0; test < 4; ++test) {
        inputs<<<grid(raw.size()), 256>>>(raw.bf(), activated.bf(), raw.size(), test);
        auto expected = projection(gpu, weights, activated, key);
        auto got = projection_from_gelu(gpu, weights, raw, key);
        compare<<<grid(got.size()), 256>>>(got.bf(), expected.bf(), got.size(), errors.as<unsigned>());
    }
    unsigned mismatches;
    GPU(cudaMemcpy(&mismatches, errors.storage.get(), sizeof(mismatches), cudaMemcpyDeviceToHost));
    std::printf("E2M1 rounding, BF16 GELU bounds and four projection inputs: %u mismatches\n",
                mismatches);
    return mismatches ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
