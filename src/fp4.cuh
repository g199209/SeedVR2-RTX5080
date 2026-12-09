#pragma once
#include "gpu.cuh"

__device__ __forceinline__ Brain gelu_bf16(Brain a) {
    float v = float(a);
    return Brain(.5f * v * (1.f + tanhf(.7978845608f * v * (1.f + .044715f * v * v))));
}
// E2M1 has eight finite magnitudes. For BF16 inputs the product of the
// BF16 tensor scale, E4M3 block scale and each exact midpoint fits in FP32.
// The even E2M1 nibble wins a tie. Classifying before division preserves the
// native round-to-nearest result and avoids four FP32 divisions per lane.
__device__ __forceinline__ unsigned fp4_code(Brain value, float scale) {
    if (!scale)
        return 0;
    float a = fabsf(float(value));
    unsigned upper = a >= 1.75f * scale;
    unsigned middle = a >= (upper ? 3.5f : .75f) * scale;
    float edge = upper ? (middle ? 5.f : 2.5f) : (middle ? 1.25f : .25f);
    unsigned least = a > edge * scale;
    return (__bfloat16_as_ushort(value) >> 15) * 8u + upper * 4 + middle * 2 + least;
}
