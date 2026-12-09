#pragma once
#include "gpu.cuh"
#include <array>
#include <functional>
struct ConvPlan;
class Vae {
  public:
    Vae(Compute&, const Weights&, bool reference_vae_order = false, size_t allowance = SIZE_MAX);
    ~Vae();
    // First slice has 4n+1 pixels. Continuing slices have 4n pixels.
    Tensor encode(const Tensor& pixels, bool first);
    Tensor decode(const Tensor& latent, bool first);
    int latent_batch_limit(int height, int width) const {
        const size_t pixels = size_t(height) * width;
        if (weights.reference_vae_order || stream_tail || pixels > 768 * 768)
            return 1;
        return pair_full_tiles || 2 * pixels <= 768 * 768 ? 2 : 1;
    }
    void reset() {
        tails.clear();
    }

  private:
    bool stream_tail = false, pair_full_tiles = false;
    int highres_frames = 4;
    Compute& gpu;
    DeviceWeights weights;
    std::map<std::string, Tensor> tails;
    std::map<std::array<int, 10>, std::unique_ptr<ConvPlan>> plans;
    Tensor conv(const Tensor&, const std::string&, int stride_t = 1, int stride_s = 1,
                bool defer_bias = false);
    Tensor conv3(const Tensor&, const std::string&, const Tensor* residual = nullptr,
                 Buffer* moments = nullptr);
    Tensor normalized_conv3(Tensor, const std::string& norm, const std::string& convolution,
                            const Buffer& before, const Tensor* skip, Buffer* after);
    Tensor resnet(const Tensor&, const std::string&, const Buffer& before = {},
                  Buffer* after = nullptr);
    Tensor resnets(Tensor, const std::string& block, int count, Buffer stats = {},
                   Buffer* after = nullptr);
    Tensor mid(const Tensor&, const std::string&, const Buffer& before = {}, Buffer* after = nullptr);
    void decode_frame(Tensor, int stage, bool first, const std::function<void(const Tensor&)>& emit);
    Tensor expand(Tensor, const std::string&, int ratio, bool first, Buffer* after = nullptr);
    Tensor finish_decode(Tensor x, const Buffer& before);
};
