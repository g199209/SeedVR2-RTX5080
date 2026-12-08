#pragma once
#include "gpu.cuh"
#include <array>
struct ConvPlan;
class Vae {
public:
    Vae(Compute&,const Weights&);
    ~Vae();
    // First slice has 4n+1 pixels. Continuing slices have 4n pixels.
    Tensor encode(const Tensor& pixels,bool first);
    Tensor decode(const Tensor& latent,bool first);
    void reset(){tails.clear();}
private:
    Compute& gpu;
    DeviceWeights weights;
    std::map<std::string, Tensor> tails;
    std::map<std::array<int,10>,std::unique_ptr<ConvPlan>> plans;
    Tensor conv(const Tensor&,const std::string&,int stride_t=1,int stride_s=1);
    Tensor resnet(const Tensor&,const std::string&);
    Tensor mid(const Tensor&,const std::string&);
    Tensor expand(const Tensor&,const std::string&,int ratio,bool first);
};
