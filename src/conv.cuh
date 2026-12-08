#pragma once
#include "gpu.cuh"
bool fast_conv(const Tensor& input, const half* weight, const half* bias, Tensor& output, int kt,
               int ks, int st, int ss, int pad);
