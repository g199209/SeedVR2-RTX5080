#include "conv.cuh"
#include "vae.cuh"
#include "winograd.cuh"
#include <algorithm>

struct ConvPlan {
    cudnnTensorDescriptor_t input{}, output{};
    cudnnConvolutionDescriptor_t conv{};
    cudnnFilterDescriptor_t filter{};
    cudnnConvolutionFwdAlgoPerf_t perf{};
    ConvPlan(Compute& g, const std::array<int, 10>& p) {
        auto [t, h, w, c, k, kt, ks, st, ss, pad] = p;
        GPU(cudnnCreateTensorDescriptor(&input));
        GPU(cudnnCreateTensorDescriptor(&output));
        GPU(cudnnCreateConvolutionDescriptor(&conv));
        GPU(cudnnCreateFilterDescriptor(&filter));
        int dims[] = {1, c, t, h, w}, wdims[] = {k, c, kt, ks, ks};
        GPU(cudnnSetTensorNdDescriptorEx(input, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, 5, dims));
        GPU(cudnnSetFilterNdDescriptor(filter, CUDNN_DATA_HALF, CUDNN_TENSOR_NHWC, 5, wdims));
        int padding[] = {0, pad, pad}, stride[] = {st, ss, ss}, dilation[] = {1, 1, 1};
        GPU(cudnnSetConvolutionNdDescriptor(conv, 3, padding, stride, dilation, CUDNN_CROSS_CORRELATION,
                                            CUDNN_DATA_FLOAT));
        GPU(cudnnSetConvolutionMathType(conv, CUDNN_TENSOR_OP_MATH));
        int outdims[5];
        GPU(cudnnGetConvolutionNdForwardOutputDim(conv, input, filter, 5, outdims));
        GPU(cudnnSetTensorNdDescriptorEx(output, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, 5, outdims));
        cudnnConvolutionFwdAlgoPerf_t candidates[8];
        int count = 0;
        GPU(cudnnGetConvolutionForwardAlgorithm_v7(g.dnn, input, filter, conv, output, 8, &count,
                                                   candidates));
        for (int i = 0; i < count; ++i)
            if (candidates[i].status == CUDNN_STATUS_SUCCESS && candidates[i].memory <= g.scratch) {
                perf = candidates[i];
                GPU(cudnnSetConvolutionMathType(conv, perf.mathType));
                return;
            }
        throw std::runtime_error("no cuDNN forward plan within workspace");
    }
    ~ConvPlan() {
        cudnnDestroyTensorDescriptor(input);
        cudnnDestroyTensorDescriptor(output);
        cudnnDestroyFilterDescriptor(filter);
        cudnnDestroyConvolutionDescriptor(conv);
    }
};
Vae::Vae(Compute& g, const Weights& f, bool reference_vae_order, size_t allowance)
    : gpu(g), weights(f) {
    weights.reference_vae_order = reference_vae_order;
    size_t available, total;
    GPU(cudaMemGetInfo(&available, &total));
    available = std::min(available, allowance);
    highres_frames = available < (13ull << 30) ? 2 : 4;
    stream_tail = available < 10ull * 1024 * 1024 * 1024;
    weights.cache_winograd_weights = !stream_tail;
    // Pair full-size tiles only with enough startup headroom for the larger temporal batch.
    pair_full_tiles = available >= (13ull << 30);
}
Vae::~Vae() = default;
__global__ void pad_input(half* dst, const half* x, const half* tail, int halo, int t, int h, int w,
                          int c, int extra) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    int ph = h + extra, pw = w + extra;
    if (i >= size_t(t + halo) * ph * pw * c)
        return;
    int ch = i % c, xx = i / c % pw, yy = i / (size_t(c) * pw) % ph, tt = i / (size_t(c) * pw * ph);
    if (xx == w || yy == h) {
        dst[i] = half(0.f);
        return;
    }
    const half* src = tt < halo && tail ? tail : x;
    int frame = tt < halo ? (tail ? tt : 0) : tt - halo;
    dst[i] = src[((size_t(frame) * h + yy) * w + xx) * c + ch];
}
Tensor Vae::conv3(const Tensor& x, const std::string& key, const Tensor* residual, Buffer* moments) {
    auto& shape = weights.file[key + ".weight"].shape;
    if (x.c != shape.at(1))
        throw std::runtime_error("convolution channel mismatch: " + key);
    int kt = shape.at(2), out = shape.at(0), halo = kt - 1;
    bool prev = tails.contains(key);
    Tensor y(x.t, x.h, x.w, out);
    auto old = prev ? tails.at(key) : Tensor{};
    winograd_conv(gpu, weights, key, x, prev ? old.data() : nullptr, y, kt, 1, {residual, moments});
    if (prev && x.t >= halo && halo) {
        // The convolution has consumed the old halo on this stream.
        const auto plane = size_t(x.h) * x.w * x.c;
        GPU(cudaMemcpyAsync(old.data(), x.data() + size_t(x.t - halo) * plane,
                            halo * plane * sizeof(half), cudaMemcpyDeviceToDevice));
    } else if (halo) {
        const auto frame_size = size_t(x.h) * x.w * x.c;
        Tensor next(halo, x.h, x.w, x.c);
        for (int i = 0; i < halo; ++i) {
            int src = x.t - halo + i;
            const half* ptr = src < 0 && prev ? old.data() + (halo + src) * frame_size
                                              : x.data() + std::max(0, src) * frame_size;
            GPU(cudaMemcpyAsync(next.data() + i * frame_size, ptr, frame_size * 2,
                                cudaMemcpyDeviceToDevice));
        }
        tails[key] = next;
    }
    return y;
}
Tensor Vae::conv(const Tensor& x, const std::string& key, int st, int ss, bool defer_bias) {
    const auto& dims = weights.file[key + ".weight"].shape;
    int out = dims.at(0), kt = dims.at(2), ks = dims.at(3);
    if (x.c != dims[1])
        throw std::runtime_error("convolution channel mismatch: " + key);
    bool prev = tails.contains(key);
    int halo = prev ? kt - st : kt - 1, extra = ss == 2, pad = extra ? 0 : ks / 2;
    if (ss == 1 && st == 1 && ks == 3 && x.c % 8 == 0 && out % 8 == 0)
        return conv3(x, key);
    Tensor padded = x;
    if (halo || extra) {
        padded = Tensor(x.t + halo, x.h + extra, x.w + extra, x.c);
        if (extra) {
            pad_input<<<grid(padded.size()), 256>>>(padded.data(), x.data(),
                                                    prev ? tails.at(key).data() : nullptr, halo, x.t,
                                                    x.h, x.w, x.c, extra);
        } else {
            size_t frame = size_t(x.h) * x.w * x.c;
            if (prev)
                GPU(cudaMemcpyAsync(padded.data(), tails.at(key).data(), halo * frame * 2,
                                    cudaMemcpyDeviceToDevice));
            else
                for (int i = 0; i < halo; ++i)
                    GPU(cudaMemcpyAsync(padded.data() + i * frame, x.data(), frame * 2,
                                        cudaMemcpyDeviceToDevice));
            GPU(cudaMemcpyAsync(padded.data() + halo * frame, x.data(), x.size() * 2,
                                cudaMemcpyDeviceToDevice));
        }
    }
    if (kt > st) {
        int keep = kt - st;
        // First slice can be a single frame. Replicate its first sample to fill the history.
        Tensor newtail = prev ? tails.at(key) : Tensor(keep, x.h, x.w, x.c);
        size_t pitch = size_t(x.w) * x.c * 2, srcpitch = size_t(padded.w) * x.c * 2;
        for (int i = 0; i < keep; ++i) {
            int frame = padded.t - keep + i;
            GPU(cudaMemcpy2DAsync(newtail.data() + size_t(i) * x.h * x.w * x.c, pitch,
                                  padded.data() + size_t(frame) * padded.h * padded.w * x.c, srcpitch,
                                  pitch, x.h, cudaMemcpyDeviceToDevice));
        }
        tails[key] = newtail;
    }
    std::array<int, 10> cfg{padded.t, padded.h, padded.w, x.c, out, kt, ks, st, ss, pad};

    Tensor y((padded.t - kt) / st + 1, (padded.h + 2 * pad - ks) / ss + 1,
             (padded.w + 2 * pad - ks) / ss + 1, out);
    auto filter = weights.filter(key + ".weight");
    auto bias = weights.get(key + ".bias");
    if (!defer_bias && fast_conv(padded, filter.as<half>(), bias.as<half>(), y, kt, ks, st, ss, pad))
        return y;
    auto& plan = plans[cfg];
    if (!plan)
        plan = std::make_unique<ConvPlan>(gpu, cfg);
    const float one = 1, zero = 0;
    GPU(cudnnConvolutionForward(
        gpu.dnn, &one, plan->input, padded.data(), plan->filter, filter.storage.get(), plan->conv,
        plan->perf.algo, gpu.work.storage.get(), plan->perf.memory, &zero, plan->output, y.data()));
    if (!defer_bias)
        bias_add(y, bias.as<half>());
    return y;
}
Tensor Vae::normalized_conv3(Tensor x, const std::string& norm, const std::string& key,
                             const Buffer& before, const Tensor* skip, Buffer* after) {
    int out = weights.file[key + ".weight"].shape.at(0);
    if (weights.reference_vae_order || x.t < 2 || x.h < 48 || x.w < 48 || x.c < 128 || out < 128) {
        auto activated = group_norm(weights, x, norm, true, before);
        x = {};
        return conv3(activated, key, skip, after);
    }
    int frames = x.t;
    Tensor suffix;
    bool split = frames > 2;
    // The last two normalized frames are both GEMM input and the next
    // invocation's immutable history. Keep a single allocation for those frames.
    auto input = group_norm(weights, x, norm, true, before, split ? &suffix : nullptr);
    x = {};
    auto& history = tails[key];
    Tensor y(frames, input.h, input.w, out);
    winograd6(gpu, weights, key, input, history.data(), y, 3, 1, {skip, after}, suffix.data());
    history = split ? std::move(suffix) : std::move(input);
    return y;
}
Tensor Vae::resnet(const Tensor& x, const std::string& key, const Buffer& before, Buffer* after) {
    Buffer inner_stats;
    auto a = normalized_conv3(x, key + ".norm1", key + ".conv1", before, nullptr,
                              weights.reference_vae_order ? nullptr : &inner_stats);
    if (!weights.file.contains(key + ".conv_shortcut.weight"))
        return normalized_conv3(std::move(a), key + ".norm2", key + ".conv2", inner_stats, &x, after);
    auto y =
        normalized_conv3(std::move(a), key + ".norm2", key + ".conv2", inner_stats, nullptr, nullptr);
    auto skip = conv(x, key + ".conv_shortcut");
    if (after)
        *after = add_with_moments(y, skip);
    else
        add(y, skip);
    return y;
}
Tensor Vae::resnets(Tensor x, const std::string& block, int count, Buffer stats, Buffer* after) {
    for (int j = 0; j < count; ++j)
        x = resnet(x, block + ".resnets." + std::to_string(j), stats,
                   weights.reference_vae_order ? nullptr : (j + 1 < count ? &stats : after));
    return x;
}
Tensor Vae::mid(const Tensor& x, const std::string& key, const Buffer& before, Buffer* after) {
    Buffer stats;
    auto a = resnet(x, key + ".resnets.0", before, weights.reference_vae_order ? nullptr : &stats);
    auto k = key + ".attentions.0";
    auto n = group_norm(weights, a, k + ".group_norm", false, stats);
    auto q = linear(gpu, weights, n, k + ".to_q"), kv = linear(gpu, weights, n, k + ".to_k"),
         v = linear(gpu, weights, n, k + ".to_v");
    Tensor merged(a.t, a.h, a.w, a.c);
    size_t length = size_t(a.h) * a.w * a.c;
    for (int i = 0; i < a.t; ++i) {
        auto o = attention(gpu, q.frame_slice(i, 1), kv.frame_slice(i, 1), v.frame_slice(i, 1), 1);
        GPU(cudaMemcpyAsync(merged.data() + i * length, o.data(), length * 2,
                            cudaMemcpyDeviceToDevice));
    }
    auto projection = linear(gpu, weights, merged, k + ".to_out.0");
    if (weights.reference_vae_order)
        add(a, projection);
    else
        stats = add_with_moments(a, projection);
    return resnet(a, key + ".resnets.1", stats, weights.reference_vae_order ? nullptr : after);
}
__global__ void slice_channels(half* out, const half* in, int c, int n, float scale) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        out[i] = float(in[(i / 16) * c + i % 16]) * scale;
}
Tensor Vae::encode(const Tensor& pixels, bool first) {
    if (first)
        reset();
    if (pixels.c != 3 || pixels.h % 8 || pixels.w % 8 || pixels.t % 4 != (first ? 1 : 0))
        throw std::runtime_error("invalid encoder slice");
    Buffer stats;
    auto prefix = [&](const Tensor& input) {
        auto a = conv(input, "encoder.conv_in");
        a = resnets(std::move(a), "encoder.down_blocks.0", 2);
        return conv(a, "encoder.down_blocks.0.downsamplers.0.conv", 1, 2);
    };
    Tensor a;
    if (!first && !weights.reference_vae_order && pixels.t > 4 && pixels.rows() > 4ull * 768 * 768) {
        // Reduce the spatial grid before joining consecutive causal slices.
        // The following two temporal downsamplers see one contiguous time axis.
        a = Tensor(pixels.t, pixels.h / 2, pixels.w / 2, 128);
        for (int start = 0; start < pixels.t; start += 4) {
            auto slice = pixels.frame_slice(start, 4);
            auto part = prefix(slice);
            GPU(cudaMemcpyAsync(a.data() + size_t(start) * a.h * a.w * a.c, part.data(),
                                part.size() * sizeof(half), cudaMemcpyDeviceToDevice));
        }
    } else
        a = prefix(pixels);
    for (int i = 1; i < 4; ++i) {
        auto key = "encoder.down_blocks." + std::to_string(i);
        a = resnets(std::move(a), key, 2, {}, i == 3 ? &stats : nullptr);
        if (i < 3)
            a = conv(a, key + ".downsamplers.0.conv", 2, 2);
    }
    a = mid(a, "encoder.mid_block", stats, &stats);
    a = group_norm(weights, a, "encoder.conv_norm_out", true, stats);
    a = conv(a, "encoder.conv_out");
    Tensor out(a.t, a.h, a.w, 16);
    slice_channels<<<grid(out.size()), 256>>>(out.data(), a.data(), a.c, out.size(), 0.9152f);
    return out;
}
__global__ void shuffle_up(HalfVector* out, const HalfVector* in, const HalfVector* bias, int t, int h,
                           int w, int c, int ratio, bool first) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= size_t(t) * h * w * c)
        return;
    int ch = i % c, x = i / c % w, y = i / (size_t(c) * w) % h, ft = i / (size_t(c) * w * h);
    int adj = ft + (first && ft > 0 ? ratio - 1 : 0);
    int phase = ((y % 2) * 2 + x % 2) * ratio + adj % ratio;
    out[i] =
        in[(((size_t(adj / ratio) * (h / 2) + y / 2) * (w / 2) + x / 2) * 4 * ratio + phase) * c + ch] +
        bias[phase * c + ch];
}
Tensor Vae::expand(Tensor x, const std::string& key, int ratio, bool first, Buffer* after) {
    if (!first && !weights.reference_vae_order) {
        Tensor shuffled(x.t * ratio, 2 * x.h, 2 * x.w, x.c);
        auto projection = key + ".upscale_conv";
        auto w = weights.filter(projection + ".weight"), b = weights.get(projection + ".bias");
        if (shuffled_projection(x, w.as<half>(), b.as<half>(), ratio, shuffled)) {
            x = {};
            return conv3(shuffled, key + ".conv", nullptr, after);
        }
    }
    Tensor wide = conv(x, key + ".upscale_conv", 1, 1, true);
    auto bias = weights.get(key + ".upscale_conv.bias");
    Tensor up(x.t * ratio - (first ? ratio - 1 : 0), 2 * x.h, 2 * x.w, x.c);
    shuffle_up<<<grid(up.size() / 8), 256>>>(up.buf.as<HalfVector>(), wide.buf.as<HalfVector>(),
                                             bias.as<HalfVector>(), up.t, up.h, up.w, up.c / 8, ratio,
                                             first);
    wide = {};
    return conv3(up, key + ".conv", nullptr, weights.reference_vae_order ? nullptr : after);
}
__global__ void expand_phase(HalfVector* dst, const HalfVector* src, const HalfVector* bias, int h,
                             int w, int c, int ratio, int phase) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < h * w * c) {
        int row = i / (w * c), col = i / c % w;
        int lane = ((row % 2) * 2 + col % 2) * ratio + phase;
        dst[i] = src[(((row / 2) * (w / 2) + col / 2) * 4 * ratio + lane) * c + i % c] +
                 bias[lane * c + i % c];
    }
}
void Vae::decode_frame(Tensor x, int stage, bool first,
                       const std::function<void(const Tensor&)>& emit) {
    auto key = "decoder.up_blocks." + std::to_string(stage);
    x = resnets(std::move(x), key, 3);
    if (stage == 3) {
        auto norm = group_norm(weights, x, "decoder.conv_norm_out", true);
        x = {};
        emit(conv(norm, "decoder.conv_out"));
        return;
    }
    auto up = key + ".upsamplers.0";
    auto wide = conv(x, up + ".upscale_conv", 1, 1, true);
    auto bias = weights.get(up + ".upscale_conv.bias");
    int ratio = stage < 2 ? 2 : 1, count = first ? 1 : ratio, c = x.c, h = x.h * 2, w = x.w * 2;
    x = {};
    for (int phase = 0; phase < count; ++phase) {
        Tensor shuffled(1, h, w, c);
        expand_phase<<<grid(shuffled.size() / 8), 256>>>(
            shuffled.buf.as<HalfVector>(), wide.buf.as<HalfVector>(), bias.as<HalfVector>(), h, w,
            c / 8, ratio, phase);
        auto frame = conv(shuffled, up + ".conv");
        shuffled = {};
        decode_frame(std::move(frame), stage + 1, first && phase == 0, emit);
    }
}
Tensor Vae::finish_decode(Tensor x, const Buffer& before) {
    Buffer stats;
    auto a = resnets(std::move(x), "decoder.up_blocks.3", 3, before, &stats);
    a = group_norm(weights, a, "decoder.conv_norm_out", true, stats);
    return conv(a, "decoder.conv_out");
}
Tensor Vae::decode(const Tensor& z, bool first) {
    if (first)
        reset();
    if (z.c != 16)
        throw std::runtime_error("invalid latent channels");
    Tensor a(z.t, z.h, z.w, z.c);
    slice_channels<<<grid(z.size()), 256>>>(a.data(), z.data(), 16, z.size(), 1.f / 0.9152f);
    a = conv(a, "decoder.conv_in");
    Buffer stats;
    a = mid(a, "decoder.mid_block", {}, stream_tail ? nullptr : &stats);
    if (z.t == 1 && stream_tail) {
        Tensor result(first ? 1 : 4, z.h * 8, z.w * 8, 3);
        int index = 0;
        decode_frame(std::move(a), 0, first, [&](const Tensor& frame) {
            GPU(cudaMemcpyAsync(result.data() + size_t(index++) * frame.size(), frame.data(),
                                frame.size() * 2, cudaMemcpyDeviceToDevice));
        });
        if (index != result.t)
            throw std::runtime_error("decoder emitted incorrect frame count");
        return result;
    }
    for (int i = 0; i < 3; ++i) {
        auto key = "decoder.up_blocks." + std::to_string(i);
        a = resnets(std::move(a), key, 3, stats);
        stats = {};
        if (i == 2 && !first && !weights.reference_vae_order && a.t > highres_frames &&
            a.rows() > size_t(highres_frames) * 768 * 768 / 4) {
            // Keep low-resolution layers together across latent frames, then
            // emit the high-resolution tail in slices that fit the device allowance.
            Tensor result(a.t, a.h * 2, a.w * 2, 3);
            const size_t out_plane = size_t(result.h) * result.w * 3;
            for (int start = 0; start < a.t; start += highres_frames) {
                auto slice = a.frame_slice(start, std::min(highres_frames, a.t - start));
                Buffer up_stats;
                auto up = expand(std::move(slice), key + ".upsamplers.0", 1, false, &up_stats);
                auto rgb = finish_decode(std::move(up), up_stats);
                GPU(cudaMemcpyAsync(result.data() + size_t(start) * out_plane, rgb.data(),
                                    rgb.size() * sizeof(half), cudaMemcpyDeviceToDevice));
            }
            return result;
        }
        a = expand(std::move(a), key + ".upsamplers.0", i < 2 ? 2 : 1, first, &stats);
    }
    return finish_decode(std::move(a), stats);
}
