#pragma once
#include "gpu.cuh"
Tensor projection(Compute&, DeviceWeights&, const Tensor&, const std::string&);

Tensor projection_from_gelu(Compute&, DeviceWeights&, Tensor& activations, const std::string&);
