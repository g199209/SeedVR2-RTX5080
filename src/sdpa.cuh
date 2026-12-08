#pragma once
#include "gpu.cuh"
struct AttentionPlan;
struct WindowAttention {
    std::map<std::pair<int, int>, std::shared_ptr<AttentionPlan>> plans;
    Tensor run(Compute&, const Tensor&, const Tensor&, const Tensor&, int batch);
};
