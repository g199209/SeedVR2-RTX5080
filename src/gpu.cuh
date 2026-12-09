#pragma once
#include "weights.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
using Brain = __nv_bfloat16;
struct alignas(16) HalfVector {
    half2 pair[4];
    __device__ HalfVector operator+(const HalfVector& other) const {
        HalfVector result;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            result.pair[i] = __hadd2(pair[i], other.pair[i]);
        return result;
    }
};
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cudnn.h>
#include <map>
#include <memory>
#include <stdexcept>

class DeviceMemoryError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};
void check(cudaError_t, const char*);
void check(cudnnStatus_t, const char*);
void check(cublasStatus_t, const char*);
#define GPU(f) check((f), #f)
struct Buffer {
    std::shared_ptr<void> storage;
    Buffer() = default;
    explicit Buffer(size_t bytes);
    template <class T> T* as() const {
        return static_cast<T*>(storage.get());
    }
};
struct Tensor {
    Buffer buf;
    int t = 0, h = 0, w = 0, c = 0;
    Tensor() = default;
    Tensor(int frames, int height, int width, int channels);
    Tensor frame_slice(int start, int count) const;
    size_t rows() const {
        return size_t(t) * h * w;
    }
    size_t size() const {
        return rows() * c;
    }
    Brain* bf() const {
        return buf.as<Brain>();
    }
    half* data() const {
        return buf.as<half>();
    }
};
struct DeviceWeights {
    const Weights& file;
    std::map<std::string, Buffer> cache;
    bool brain;
    bool reference_vae_order = false;
    bool cache_winograd_weights = true;
    explicit DeviceWeights(const Weights& f, bool bf = false) : file(f), brain(bf) {}
    Buffer get(const std::string&);
    Buffer filter(const std::string&);
};
struct FP4Dispatch;
struct Compute {
    std::shared_ptr<FP4Dispatch> fp4_dispatch;
    cudnnHandle_t dnn{};
    cublasHandle_t blas{};
    cublasLtHandle_t lt{};
    Buffer work;
    static constexpr size_t scratch = 96ull << 20;
    Compute();
    ~Compute();
};
int grid(size_t n);
Tensor linear(Compute&, DeviceWeights&, const Tensor&, const std::string&);
Tensor attention(Compute&, const Tensor&, const Tensor&, const Tensor&, int heads, bool brain = false);
void add(Tensor& x, const Tensor& residual);
Buffer finish_group_moments(const Buffer& partial, int frames, int tiles, int samples_per_group);
Buffer add_with_moments(Tensor&, const Tensor& residual);
Tensor group_norm(DeviceWeights&, const Tensor&, const std::string&, bool silu,
                  const Buffer& previous = {}, Tensor* last_two = nullptr);
void bias_add(Tensor&, const half*);
Tensor flash_attention(const Tensor&, const Tensor&, const Tensor&, int batch);
