#pragma once
#include "gpu.cuh"
struct WinogradOutput {
    const Tensor* residual = nullptr;
    Buffer* moments = nullptr;
};
// F(4x4,3x3) acts only on the two spatial axes. Temporal taps share GEMM's K axis.
void winograd_conv(Compute&, DeviceWeights&, const std::string& key, const Tensor& x, const half* tail,
                   Tensor& y, int kt, int pad, WinogradOutput post = {});

void winograd6(Compute&, DeviceWeights&, const std::string&, const Tensor&, const half*, Tensor&, int,
               int, WinogradOutput post = {}, const half* input_suffix = nullptr);
