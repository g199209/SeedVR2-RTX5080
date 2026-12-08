#pragma once
#include "gpu.cuh"
#include "video.hpp"
struct ColorMatrix {
    float kr, kb;
    bool full;
};
ColorMatrix color_matrix(const AVCodecParameters*);
Buffer resize_frame(const AVFrame&, ColorMatrix);
void pack_nv12(const Buffer& rgb, AVFrame&, ColorMatrix);
Buffer lab_transfer(Compute&, const Tensor& decoded, const Buffer& reference);
