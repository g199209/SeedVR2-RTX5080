#pragma once
#include "gpu.cuh"
#include "video.hpp"
struct ColorMatrix {
    float kr, kb;
    bool full;
    AVChromaLocation chroma_location = AVCHROMA_LOC_UNSPECIFIED;
};
ColorMatrix color_matrix(const AVCodecParameters*, const AVFrame* frame = nullptr);
enum class ChromaFilter { bilinear, bicubic };
Buffer resize_frame(const AVFrame&, FrameGeometry geometry, ColorMatrix,
                    ChromaFilter filter = ChromaFilter::bilinear);
void pack_nv12(const Buffer& rgb, AVFrame&, ColorMatrix);
Buffer lab_transfer(Compute&, const Tensor& decoded, const Buffer& reference);
