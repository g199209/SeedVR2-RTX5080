#pragma once
#include "gpu.cuh"
Tensor projection(Compute&, DeviceWeights&, const Tensor&, const std::string&);
