#pragma once
#include "quant.cuh"
#include "sdpa.cuh"
#include <functional>
struct Noise {
    Buffer samples;
    int t, h, w;
};
class Dit {
  public:
    Dit(Compute&, const Weights&, size_t max_chunk_tokens, size_t allowance = SIZE_MAX);
    Tensor denoise(const Tensor& latent, const Noise& noise,
                   const std::function<void(const Tensor&)>& first_block = {});

  private:
    Compute& gpu;
    DeviceWeights weights;
    Tensor text, embedding;
    WindowAttention attn;
    int resident;
};
Noise normal_noise(int frames, int height, int width, uint32_t seed);
