#pragma once
#include "gpu.cuh"
#include <array>
#include <functional>
struct ConvPlan;
class Vae {
  public:
    Vae(Compute&, const Weights&, bool reference_vae_order = false);
    ~Vae();
    // First slice has 4n+1 pixels. Continuing slices have 4n pixels.
    Tensor encode(const Tensor& pixels, bool first);
    Tensor decode(const Tensor& latent, bool first);
    void reset() {
        tails.clear();
    }

  private:
    bool stream_tail = false;
    Compute& gpu;
    DeviceWeights weights;
    std::map<std::string, Tensor> tails;
    std::map<std::array<int, 10>, std::unique_ptr<ConvPlan>> plans;
    Tensor conv(const Tensor&, const std::string&, int stride_t = 1, int stride_s = 1,
                bool defer_bias = false);
    Tensor resnet(const Tensor&, const std::string&, const Buffer& before = {},
                  Buffer* after = nullptr);
    Tensor resnets(Tensor, const std::string& block, int count);
    Tensor mid(const Tensor&, const std::string&);
    void decode_frame(Tensor, int stage, bool first, const std::function<void(const Tensor&)>& emit);
    Tensor expand(const Tensor&, const std::string&, int ratio, bool first);
};
