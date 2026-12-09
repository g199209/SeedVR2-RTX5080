#include "image.cuh"
#include <algorithm>
extern "C" {
#include <libavutil/pixdesc.h>
}
#include <cub/device/device_radix_sort.cuh>
namespace {
__device__ float unit(float v) {
    return fminf(1.f, fmaxf(0.f, v));
}
__device__ unsigned char byte(float x) {
    return static_cast<unsigned char>(fminf(255.f, fmaxf(0.f, floorf(x + .5f))));
}
// Original native chroma reconstruction, retained for reference-mode parity.
__device__ float2 bicubic_chroma(ImageSize input, const uint8_t* uv, int pitch, int x, int y) {
    int baseY = y / 2 - (y % 2 == 0 ? 2 : 1), baseX = x / 2;
    constexpr float vertical[4] = {-.084375f, .871875f, .240625f, -.028125f};
    constexpr float horizontal[4] = {-.075f, .575f, .575f, -.075f};
    float2 result{};
    for (int j = 0; j < 4; ++j) {
        auto* row = uv + min((input.height + 1) / 2 - 1, max(0, baseY + j)) * pitch;
        float wy = vertical[y % 2 ? j : 3 - j];
        if (x % 2) {
            for (int k = 0; k < 4; ++k) {
                auto* p = row + 2 * min((input.width + 1) / 2 - 1, max(0, baseX - 1 + k));
                result.x += wy * horizontal[k] * (float(p[0]) - 128);
                result.y += wy * horizontal[k] * (float(p[1]) - 128);
            }
        } else {
            result.x += wy * (float(row[2 * baseX]) - 128);
            result.y += wy * (float(row[2 * baseX + 1]) - 128);
        }
    }
    return result;
}
// PyAV VideoFrame.to_ndarray uses the libswscale bilinear reformatter.
__device__ float2 bilinear_chroma(ImageSize input, const uint8_t* uv, int pitch, int x, int y) {
    int col = x / 2, next = min(col + (x & 1), (input.width + 1) / 2 - 1);
    int row = y / 2 - ((y & 1) == 0), upper = max(row, 0),
        lower = min(row + 1, (input.height + 1) / 2 - 1);
    auto top = uv + upper * pitch, bottom = uv + lower * pitch;
    float fy = (y & 1) ? .25f : .75f;
    float u = .5f * (float(top[2 * col]) + top[2 * next]) - 128.f;
    float v = .5f * (float(top[2 * col + 1]) + top[2 * next + 1]) - 128.f;
    float u1 = .5f * (float(bottom[2 * col]) + bottom[2 * next]) - 128.f;
    float v1 = .5f * (float(bottom[2 * col + 1]) + bottom[2 * next + 1]) - 128.f;
    return make_float2(u + (u1 - u) * fy, v + (v1 - v) * fy);
}
__device__ float2 sited_chroma(ImageSize input, const uint8_t* uv, int pitch, int x, int y,
                               float2 offset) {
    float cx = .5f * x - offset.x, cy = .5f * y - offset.y;
    int left = __float2int_rd(cx), top = __float2int_rd(cy);
    float fx = cx - left, fy = cy - top;
    int x0 = 2 * min((input.width + 1) / 2 - 1, max(left, 0)),
        x1 = 2 * min((input.width + 1) / 2 - 1, max(left + 1, 0));
    auto* a = uv + min((input.height + 1) / 2 - 1, max(top, 0)) * pitch;
    auto* b = uv + min((input.height + 1) / 2 - 1, max(top + 1, 0)) * pitch;
    auto sample = [&](int channel) {
        float above = float(a[x0 + channel]) + fx * (float(a[x1 + channel]) - a[x0 + channel]);
        float below = float(b[x0 + channel]) + fx * (float(b[x1 + channel]) - b[x0 + channel]);
        return above + fy * (below - above) - 128.f;
    };
    return make_float2(sample(0), sample(1));
}
template <ChromaFilter Filter, bool Left>
__global__ void convert_rgb(ImageSize input, ImageSize dest, const uint8_t* y, const uint8_t* uv,
                            int py, int pu, uint8_t* dst, ColorMatrix m, float2 offset) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= dest.width * dest.height)
        return;
    int x = min(i % dest.width, input.width - 1), j = min(i / dest.width, input.height - 1);
    float2 chroma;
    if constexpr (Filter == ChromaFilter::bicubic)
        chroma = bicubic_chroma(input, uv, pu, x, j);
    else if constexpr (Left)
        chroma = bilinear_chroma(input, uv, pu, x, j);
    else
        chroma = sited_chroma(input, uv, pu, x, j, offset);
    float l = (float(y[j * py + x]) - (m.full ? 0 : 16)) / (m.full ? 255.f : 219.f);
    float u = chroma.x / (m.full ? 255.f : 224.f), v = chroma.y / (m.full ? 255.f : 224.f);
    float r = l + (2 - 2 * m.kr) * v, b = l + (2 - 2 * m.kb) * u,
          g = (l - m.kr * r - m.kb * b) / (1 - m.kr - m.kb);
    constexpr float scale = 255.f * 256.f / 257.f;
    dst[3 * i] = static_cast<uint8_t>(fminf(255.f, fmaxf(0.f, r * scale)));
    dst[3 * i + 1] = static_cast<uint8_t>(fminf(255.f, fmaxf(0.f, g * scale)));
    dst[3 * i + 2] = static_cast<uint8_t>(fminf(255.f, fmaxf(0.f, b * scale)));
}
__device__ float lanczos(float x) {
    if (fabsf(x) < 1e-7f)
        return 1;
    if (fabsf(x) >= 3)
        return 0;
    return sinpif(x) * sinpif(x / 3.f) * .30396355f / (x * x);
}
// The horizontal pass resamples only picture pixels. The vertical pass also
// writes the right and bottom edge extensions into the aligned output.
template <bool vertical>
__global__ void resize_axis(uint8_t* dst, const uint8_t* src, ImageSize input, FrameGeometry geometry,
                            float inverse_scale) {
    int i = blockIdx.x * 256 + threadIdx.x;
    const auto content = geometry.content;
    const ImageSize dest = vertical ? geometry.output : ImageSize{content.width, input.height};
    if (i >= dest.width * dest.height * 3)
        return;
    int ch = i % 3, x = min(i / 3 % dest.width, content.width - 1);
    int y = i / (3 * dest.width);
    int pos = vertical ? min(y, content.height - 1) : x, dim = vertical ? input.height : input.width;
    float center = (pos + .5f) * inverse_scale - .5f, sum = 0, total = 0;
    int base = int(floorf(center));
    for (int k = max(0, base - 2); k <= min(dim - 1, base + 3); ++k) {
        float coeff = lanczos(center - k);
        int index = vertical ? k * content.width + x : y * input.width + k;
        sum += coeff * src[3 * index + ch];
        total += coeff;
    }
    dst[i] = byte(sum / total);
}
__global__ void nv12(ImageSize output, const uint8_t* in, uint8_t* y, uint8_t* uv, int py, int pu,
                     ColorMatrix m) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= (output.width * output.height) / 4)
        return;
    int x = i % (output.width / 2) * 2, j = i / (output.width / 2) * 2;
    float u = 0, v = 0;
    for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) {
            auto* rgb = in + 3 * ((j + dy) * output.width + x + dx);
            float r = rgb[0] / 255.f, g = rgb[1] / 255.f, b = rgb[2] / 255.f;
            float l = m.kr * r + (1 - m.kr - m.kb) * g + m.kb * b;
            y[(j + dy) * py + x + dx] = byte(l * (m.full ? 255.f : 219.f) + (m.full ? 0 : 16));
            u += (b - l) / (2 - 2 * m.kb);
            v += (r - l) / (2 - 2 * m.kr);
        }
    uv[j / 2 * pu + x] = byte(128 + u * (m.full ? 255.f : 224.f) * .25f);
    uv[j / 2 * pu + x + 1] = byte(128 + v * (m.full ? 255.f : 224.f) * .25f);
}
__global__ void difference(int pixels, float4* d, const half* x, const uint8_t* rgb) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < pixels)
        d[i] = make_float4(rgb[3 * i] / 255.f - unit(float(x[3 * i]) * .5f + .5f),
                           rgb[3 * i + 1] / 255.f - unit(float(x[3 * i + 1]) * .5f + .5f),
                           rgb[3 * i + 2] / 255.f - unit(float(x[3 * i + 2]) * .5f + .5f), 0);
}
__global__ void blur(ImageSize size, const float4* in, float4* out, int r) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= size.width * size.height)
        return;
    float4 s{};
    int x = i % size.width, y = i / size.width;
    for (int j = -1; j <= 1; ++j)
        for (int k = -1; k <= 1; ++k) {
            auto p = in[min(size.height - 1, max(0, y + j * r)) * size.width +
                        min(size.width - 1, max(0, x + k * r))];
            float v = (j == 0 ? .5f : .25f) * (k == 0 ? .5f : .25f);
            s.x += v * p.x;
            s.y += v * p.y;
            s.z += v * p.z;
        }
    out[i] = s;
}
__device__ float linear_rgb(float a) {
    return a <= .04045f ? a / 12.92f : powf((a + .055f) / 1.055f, 2.4f);
}
__device__ float lab_f(float a) {
    return a > .008856452f ? cbrtf(a) : (903.2963f * a + 16) / 116;
}
__device__ float3 rgb_lab(float r, float g, float b) {
    r = linear_rgb(unit(r));
    g = linear_rgb(unit(g));
    b = linear_rgb(unit(b));
    float x = lab_f((.4124564f * r + .3575761f * g + .1804375f * b) / .95047f);
    float y = lab_f(.2126729f * r + .7151522f * g + .0721750f * b);
    float z = lab_f((.0193339f * r + .119192f * g + .9503041f * b) / 1.08883f);
    return make_float3(116 * y - 16, 500 * (x - y), 200 * (y - z));
}
__global__ void lab_channels(int pixels, const half* content, const uint8_t* ref, const float4* delta,
                             float* source, float* style, unsigned* index) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= pixels)
        return;
    auto d = delta[i];
    auto a = rgb_lab(unit(float(content[3 * i]) * .5f + .5f) + d.x,
                     unit(float(content[3 * i + 1]) * .5f + .5f) + d.y,
                     unit(float(content[3 * i + 2]) * .5f + .5f) + d.z);
    auto b = rgb_lab(ref[3 * i] / 255.f, ref[3 * i + 1] / 255.f, ref[3 * i + 2] / 255.f);
    source[i] = a.x;
    source[pixels + i] = a.y;
    source[2 * pixels + i] = a.z;
    style[i] = b.x;
    style[pixels + i] = b.y;
    style[2 * pixels + i] = b.z;
    index[i] = i;
}
__global__ void match(int pixels, float* x, const unsigned* indices, const float* sorted, int channel) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < pixels) {
        int target = indices[i];
        x[target] = channel == 0 ? .8f * x[target] + .2f * sorted[i] : sorted[i];
    }
}
__device__ float inverse_f(float x) {
    return x > 6.f / 29 ? x * x * x : (116 * x - 16) / 903.2963f;
}
__device__ uint8_t encode_channel(float c) {
    return byte(255 * (c > .0031308f ? 1.055f * powf(c, 1.f / 2.4f) - .055f : 12.92f * c));
}
__global__ void lab_rgb(int pixels, const float* lab, uint8_t* rgb) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= pixels)
        return;
    float fy = (lab[i] + 16) / 116;
    float x = .95047f * inverse_f(fy + lab[pixels + i] / 500), y = inverse_f(fy),
          z = 1.08883f * inverse_f(fy - lab[2 * pixels + i] / 200);
    rgb[3 * i] = encode_channel(3.2404542f * x - 1.5371385f * y - .4985314f * z);
    rgb[3 * i + 1] = encode_channel(-.969266f * x + 1.8760108f * y + .041556f * z);
    rgb[3 * i + 2] = encode_channel(.0556434f * x - .2040259f * y + 1.0572252f * z);
}
} // namespace
ColorMatrix color_matrix(const AVCodecParameters* p, const AVFrame* frame) {
    auto space = p->color_space;
    auto range = p->color_range;
    if (frame && p->format == AV_PIX_FMT_NONE) {
        // A forward-only MP4 probe can finish before its first video packet.
        if (space == AVCOL_SPC_UNSPECIFIED)
            space = frame->colorspace;
        if (range == AVCOL_RANGE_UNSPECIFIED)
            range = frame->color_range;
    }
    if (space == AVCOL_SPC_BT709)
        return {.2126f, .0722f, range == AVCOL_RANGE_JPEG, p->chroma_location};
    if (space == AVCOL_SPC_BT2020_NCL)
        return {.2627f, .0593f, range == AVCOL_RANGE_JPEG, p->chroma_location};
    return {.299f, .114f, range == AVCOL_RANGE_JPEG, p->chroma_location};
}
Buffer resize_frame(const AVFrame& f, FrameGeometry geometry, ColorMatrix matrix, ChromaFilter filter) {
    ImageSize input{f.width, f.height};
    bool identity = input.width == geometry.content.width && input.height == geometry.content.height;
    ImageSize converted = identity ? geometry.output : input;
    Buffer rgb(converted.pixels() * 3);
    auto location =
        f.chroma_location == AVCHROMA_LOC_UNSPECIFIED ? matrix.chroma_location : f.chroma_location;
    int xpos = 0, ypos = 128;
    if (location != AVCHROMA_LOC_UNSPECIFIED &&
        av_chroma_location_enum_to_pos(&xpos, &ypos, location) < 0)
        throw std::runtime_error("invalid input chroma location");
    auto convert = [&]<ChromaFilter F, bool Left = true>() {
        convert_rgb<F, Left><<<grid(converted.pixels()), 256>>>(
            input, converted, f.data[0], f.data[1], f.linesize[0], f.linesize[1], rgb.as<uint8_t>(),
            matrix, make_float2(xpos / 512.f, ypos / 512.f));
    };
    if (filter == ChromaFilter::bicubic)
        convert.template operator()<ChromaFilter::bicubic>();
    else if (xpos == 0 && ypos == 128)
        convert.template operator()<ChromaFilter::bilinear>();
    else
        convert.template operator()<ChromaFilter::bilinear, false>();
    if (identity)
        return rgb;
    size_t intermediate = size_t(geometry.content.width) * input.height * 3;
    Buffer horizontal(intermediate), output(geometry.output.pixels() * 3);
    resize_axis<false><<<grid(intermediate), 256>>>(horizontal.as<uint8_t>(), rgb.as<uint8_t>(), input,
                                                    geometry,
                                                    float(input.width) / geometry.content.width);
    resize_axis<true><<<grid(geometry.output.pixels() * 3), 256>>>(
        output.as<uint8_t>(), horizontal.as<uint8_t>(), input, geometry,
        float(input.height) / geometry.content.height);
    return output;
}
void pack_nv12(const Buffer& rgb, AVFrame& f, ColorMatrix m) {
    ImageSize size{f.width, f.height};
    nv12<<<grid(size.pixels() / 4), 256>>>(size, rgb.as<uint8_t>(), f.data[0], f.data[1], f.linesize[0],
                                           f.linesize[1], m);
    GPU(cudaStreamSynchronize(0));
}
Buffer lab_transfer(Compute&, const Tensor& x, const Buffer& ref) {
    ImageSize size{x.w, x.h};
    const int pixels = static_cast<int>(size.pixels());
    Buffer low(pixels * sizeof(float4)), tmp(pixels * sizeof(float4));
    difference<<<grid(pixels), 256>>>(pixels, low.as<float4>(), x.data(), ref.as<uint8_t>());
    for (int radius : {1, 2, 4, 8, 16}) {
        blur<<<grid(pixels), 256>>>(size, low.as<float4>(), tmp.as<float4>(), radius);
        std::swap(low, tmp);
    }
    Buffer source(size.pixels() * 12), style(size.pixels() * 12), idx(size.pixels() * 4),
        rank(size.pixels() * 4), keys(size.pixels() * 4), sorted(size.pixels() * 4);
    lab_channels<<<grid(pixels), 256>>>(pixels, x.data(), ref.as<uint8_t>(), low.as<float4>(),
                                        source.as<float>(), style.as<float>(), idx.as<unsigned>());
    low = {};
    tmp = {};
    size_t pairs = 0, only = 0;
    GPU(cub::DeviceRadixSort::SortPairs(nullptr, pairs, source.as<float>(), keys.as<float>(),
                                        idx.as<unsigned>(), rank.as<unsigned>(), pixels));
    GPU(cub::DeviceRadixSort::SortKeys(nullptr, only, style.as<float>(), sorted.as<float>(), pixels));
    Buffer scratch(std::max(pairs, only));
    for (int c = 0; c < 3; ++c) {
        float *s = source.as<float>() + c * pixels, *r = style.as<float>() + c * pixels;
        GPU(cub::DeviceRadixSort::SortPairs(scratch.storage.get(), pairs, s, keys.as<float>(),
                                            idx.as<unsigned>(), rank.as<unsigned>(), pixels));
        GPU(cub::DeviceRadixSort::SortKeys(scratch.storage.get(), only, r, sorted.as<float>(), pixels));
        match<<<grid(pixels), 256>>>(pixels, s, rank.as<unsigned>(), sorted.as<float>(), c);
    }
    Buffer rgb(pixels * 3);
    lab_rgb<<<grid(pixels), 256>>>(pixels, source.as<float>(), rgb.as<uint8_t>());
    return rgb;
}
