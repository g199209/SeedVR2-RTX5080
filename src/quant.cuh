#pragma once
#include "gpu.cuh"
Tensor projection(Compute&, DeviceWeights&, const Tensor&, const std::string&);

Tensor projection_from_gelu(Compute&, DeviceWeights&, const Tensor& activations, const std::string&);

Tensor fp4_projection_with_peaks(Compute&, DeviceWeights&, const Tensor&, const std::string&,
                                 const Buffer& row_peaks);
