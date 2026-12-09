#pragma once
#include <cstdint>
#include <cuda_bf16.h>
bool scaled_int8_gemm(const int8_t* activations, const int8_t* weights, const float* xscale,
                      const float* wscale, const __nv_bfloat16* bias, __nv_bfloat16* result, int m,
                      int n, int k);
