#pragma once
#include "budget.hpp"
#include <cuda_runtime.h>
#include <nvml.h>

class DeviceUsage {
    nvmlDevice_t handle{};

  public:
    int ordinal{};
    DeviceUsage();
    ~DeviceUsage();
    DeviceUsage(const DeviceUsage&) = delete;
    uint64_t used() const;
};

// Buffer and library allocations made with cudaMallocAsync share this pool.
// Its ceiling is established after the media and compute contexts are live.
class DeviceBudget {
    const DeviceUsage& gpu;
    cudaMemPool_t pool{}, previous{};
    uint64_t capacity = 0;

  public:
    explicit DeviceBudget(const DeviceUsage&);
    ~DeviceBudget();
    DeviceBudget(const DeviceBudget&) = delete;
    size_t available() const;
    void verify() const;
    void reclaim() const;
};
