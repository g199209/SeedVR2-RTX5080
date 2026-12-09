#include "dit.cuh"
#include <algorithm>
#include <cmath>
#include <cub/block/block_reduce.cuh>
#include <numbers>
#include <random>

__global__ void patchify(Brain* out, const half* z, const float* noise, int h, int w, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    int token = i / 132, sub = i % 132 / 33, ch = i % 33;
    int p = ((token / (w / 2) * 2 + sub / 2) * w + (token % (w / 2)) * 2 + sub % 2) * 16;
    out[i] = ch < 16 ? float(noise[p + ch]) : (ch < 32 ? float(z[p + ch - 16]) : 1.f);
}
__global__ void unpatch_step(half* out, const Brain* pred, const float* noise, int h, int w, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    int pixel = i / 16, x = pixel % w, y = (pixel / w) % h, t = pixel / (h * w);
    int token = (t * (h / 2) + y / 2) * (w / 2) + x / 2;
    out[i] = float(noise[i]) - float(pred[(token * 4 + (y % 2) * 2 + x % 2) * 16 + i % 16]);
}
__global__ void silu(Brain* x, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float v = float(x[i]);
        x[i] = v / (1.f + expf(-v));
    }
}
using Reduce256 = cub::BlockReduce<float, 256>;
constexpr int hidden = 3072;
__global__ void prepare_modulation(float2* affine, Brain* gates, const Brain* emb, const Brain* scale,
                                   const Brain* shift, const Brain* gate, int layer) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        const auto* row = emb + 6 * i + 3 * layer;
        Brain sc = __hsub(__hadd(row[1], scale[i]), Brain(1.f));
        affine[i] = make_float2(1.f + float(sc), float(__hadd(row[0], shift[i])));
        gates[i] = __hadd(row[2], gate[i]);
    }
}
template <bool Collect>
__global__ void modulate(Brain* out, const Brain* src, const float2* affine, float* peaks) {
    size_t base = size_t(blockIdx.x) * hidden;
    float s = 0;
    Brain input[hidden / 256];
#pragma unroll
    for (int j = 0; j < hidden / 256; ++j) {
        input[j] = src[base + j * 256 + threadIdx.x];
        float v = float(input[j]);
        s += v * v;
    }
    __shared__ Reduce256::TempStorage tmp;
    __shared__ float inv;
    float acc = Reduce256(tmp).Sum(s);
    if (!threadIdx.x)
        inv = rsqrtf(acc / hidden + 1e-5f);
    __syncthreads();
    float peak = 0;
#pragma unroll
    for (int j = 0; j < hidden / 256; ++j) {
        int i = j * 256 + threadIdx.x;
        auto p = affine[i];
        Brain value = float(input[j]) * inv * p.x + p.y;
        out[base + i] = value;
        if constexpr (Collect)
            peak = fmaxf(peak, fabsf(float(value)));
    }
    if constexpr (Collect) {
        float maximum = Reduce256(tmp).Reduce(peak, cuda::maximum<>{});
        if (!threadIdx.x)
            peaks[blockIdx.x] = maximum;
    }
}
__global__ void gated_add(__nv_bfloat162* x, const __nv_bfloat162* delta, const __nv_bfloat162* gate,
                          size_t pairs) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < pairs)
        x[i] = __hfma2(delta[i], gate[i % (hidden / 2)], x[i]);
}
struct Branch {
    Compute& g;
    DeviceWeights& weights;
    const Tensor& emb;
    std::string key, side;
    Buffer coefficients(int layer) {
        auto name = key + ".ada." + side + (layer ? ".mlp" : ".attn");
        auto& params = weights.cache[name + "@coefficients"];
        if (!params.storage) {
            params = Buffer(hidden * (sizeof(float2) + sizeof(Brain)));
            prepare_modulation<<<grid(hidden), 256>>>(
                params.as<float2>(), reinterpret_cast<Brain*>(params.as<float2>() + hidden), emb.bf(),
                weights.get(name + "_scale").as<Brain>(), weights.get(name + "_shift").as<Brain>(),
                weights.get(name + "_gate").as<Brain>(), layer);
        }
        return params;
    }
    Tensor project_normalized(const Tensor& x, int layer, const std::string& projection_key) {
        Tensor normalized(x.t, x.h, x.w, x.c);
        auto affine = coefficients(layer);
        if (x.rows() >= 256 && weights.file[projection_key + ".weight"].dtype == "U8") {
            Buffer peaks(x.rows() * sizeof(float));
            modulate<true>
                <<<x.rows(), 256>>>(normalized.bf(), x.bf(), affine.as<float2>(), peaks.as<float>());
            return fp4_projection_with_peaks(g, weights, normalized, projection_key, peaks);
        }
        modulate<false><<<x.rows(), 256>>>(normalized.bf(), x.bf(), affine.as<float2>(), nullptr);
        return projection(g, weights, normalized, projection_key);
    }
    void residual(Tensor& x, const Tensor& delta, int layer) {
        auto params = coefficients(layer);
        auto* gate = reinterpret_cast<const __nv_bfloat162*>(params.as<float2>() + hidden);
        gated_add<<<grid(x.size() / 2), 256>>>(x.buf.as<__nv_bfloat162>(),
                                               delta.buf.as<__nv_bfloat162>(), gate, x.size() / 2);
    }
    Tensor qkv(const Tensor& x) {
        return project_normalized(x, 0, key + ".attn.proj_qkv." + side);
    }
    void finish(Tensor& x, const Tensor& attn) {
        auto projected = projection(g, weights, attn, key + ".attn.proj_out." + side);
        residual(x, projected, 0);
        projected = {};
        for (size_t start = 0; start < x.rows(); start += 8192) {
            Tensor slice = x;
            slice.t = slice.h = 1;
            slice.w = std::min<size_t>(8192, x.rows() - start);
            slice.buf.storage = std::shared_ptr<void>(x.buf.storage, x.bf() + start * x.c);
            auto mid = project_normalized(slice, 1, key + ".mlp." + side + ".proj_in");
            residual(slice, projection_from_gelu(g, weights, mid, key + ".mlp." + side + ".proj_out"),
                     1);
        }
    }
};
struct Window {
    int t, h, w, dt, dh, dw;
};
static std::vector<std::pair<int, int>> slices(int dim, int step, bool shifted) {
    std::vector<std::pair<int, int>> result;
    float offset = shifted && step < dim ? .5f : 0.f;
    for (int i = 0;; ++i) {
        int begin = std::max(0, int((i - offset) * step)),
            end = std::min(dim, int((i + 1 - offset) * step));
        if (begin >= dim)
            break;
        if (end > begin)
            result.emplace_back(begin, end - begin);
    }
    return result;
}
static std::vector<Window> windows(const Tensor& x, bool shifted) {
    double scale = std::sqrt(3600. / (x.h * x.w));
    int wh = std::ceil(std::nearbyint(x.h * scale) / 3.),
        ww = std::ceil(std::nearbyint(x.w * scale) / 3.);
    int wt = (std::min(x.t, 30) + 3) / 4;
    std::vector<Window> out;
    for (auto [w, dw] : slices(x.w, ww, shifted))
        for (auto [h, dh] : slices(x.h, wh, shifted))
            for (auto [t, dt] : slices(x.t, wt, shifted))
                out.push_back({t, h, w, dt, dh, dw});
    return out;
}
__device__ int video_index(Window a, int local, int h, int w) {
    return ((a.t + local / (a.dw * a.dh)) * h + a.h + local / a.dw % a.dh) * w + a.w + local % a.dw;
}
struct Norms {
    const Brain *qv, *kv, *qt, *kt;
};
__global__ void gather_qkv(Brain* q, Brain* k, Brain* v, const Brain* vid, const Brain* txt,
                           Norms weights, const Window* windows, int h, int w) {
    Window a = windows[blockIdx.y];
    int head = blockIdx.x % 24, token = blockIdx.x / 24, channel = threadIdx.x,
        video = a.dt * a.dh * a.dw;
    bool text = token >= video;
    auto* src =
        text ? txt + size_t(token - video) * 9216 : vid + size_t(video_index(a, token, h, w)) * 9216;
    int c = head * 128 + channel;
    float qv = float(src[c]), kv = float(src[c + 3072]);
    using Reduce = cub::BlockReduce<float, 128>;
    __shared__ Reduce::TempStorage tmp;
    __shared__ float qi, ki;
    float qs = Reduce(tmp).Sum(qv * qv);
    __syncthreads();
    float ks = Reduce(tmp).Sum(kv * kv);
    if (!channel) {
        qi = rsqrtf(qs / 128 + 1e-5f);
        ki = rsqrtf(ks / 128 + 1e-5f);
    }
    __syncthreads();
    qv = float(Brain(qv * qi * float((text ? weights.qt : weights.qv)[channel])));
    kv = float(Brain(kv * ki * float((text ? weights.kt : weights.kv)[channel])));
    float qpair = __shfl_xor_sync(0xffffffff, qv, 1), kpair = __shfl_xor_sync(0xffffffff, kv, 1);
    if (!text && channel < 60) {
        int axis = channel / 20, coord = axis == 0 ? token / (a.dw * a.dh)
                                                   : (axis == 1 ? token / a.dw % a.dh : token % a.dw);
        int dim = axis == 0 ? a.dt : (axis == 1 ? a.dh : a.dw);
        float p = dim == 1 ? -1.f : 2.f * coord / (dim - 1) - 1.f;
        float angle = p * (1.f + 127.f * (channel % 20 / 2) / 9.f);
        float s, c0;
        sincospif(angle, &s, &c0);
        if (!(channel % 2))
            s = -s;
        qv = qv * c0 + qpair * s;
        kv = kv * c0 + kpair * s;
    }
    size_t i = (size_t(blockIdx.y) * (video + 58) + token) * 3072 + c;
    q[i] = qv;
    k[i] = kv;
    v[i] = src[c + 6144];
}
__global__ void scatter_window(Brain* vid, Brain* txt, const Brain* input, const Window* windows, int h,
                               int w, int n) {
    Window a = windows[blockIdx.y];
    input += size_t(blockIdx.y) * n;
    txt += size_t(blockIdx.y) * 58 * 3072;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    int token = i / 3072, vidlen = a.dt * a.dh * a.dw;
    if (token < vidlen)
        vid[size_t(video_index(a, token, h, w)) * 3072 + i % 3072] = input[i];
    else
        txt[i - vidlen * 3072] = input[i];
}
__global__ void average_text(Brain* out, const Brain* src, int count, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float sum = 0;
        for (int j = 0; j < count; ++j)
            sum += float(src[size_t(j) * n + i]);
        out[i] = sum / count;
    }
}
Dit::Dit(Compute& g, const Weights& f, size_t max_tokens, size_t allowance) : gpu(g), weights(f, true) {
    Tensor e(1, 1, 1, 256);
    std::vector<Brain> time(256);
    for (int i = 0; i < 128; ++i) {
        float angle = 1000.f * std::exp(-std::log(10000.f) * i / 128);
        time[i] = std::sin(angle);
        time[128 + i] = std::cos(angle);
    }
    GPU(cudaMemcpy(e.bf(), time.data(), 512, cudaMemcpyHostToDevice));
    for (const char* k : {"emb_in.proj_in", "emb_in.proj_hid"}) {
        e = linear(g, weights, e, k);
        silu<<<grid(e.size()), 256>>>(e.bf(), e.size());
    }
    embedding = linear(g, weights, e, "emb_in.proj_out");
    Tensor context(1, 1, 58, 5120);
    context.buf = weights.get("positive_conditioning");
    text = linear(g, weights, context, "txt_in");
    size_t avail, total;
    GPU(cudaMemGetInfo(&avail, &total));
    avail = std::min(avail, allowance);
    size_t reserve = (1200ull << 20) + max_tokens * 3072 * 2 * 8;
    size_t bytes = f["blocks.0.mlp.vid.proj_in.weight"].bytes.size() * 6 + 4 * 1024 * 1024;
    resident = avail > reserve ? std::min<size_t>(36, (avail - reserve) / bytes) : 0;
}
Tensor Dit::denoise(const Tensor& latent, const Noise& noise,
                    const std::function<void(const Tensor&)>& first_block) {
    if (latent.c != 16 || latent.h % 2 || latent.w % 2 || noise.t != latent.t || noise.h != latent.h ||
        noise.w != latent.w)
        throw std::runtime_error("invalid DiT latent or noise shape");
    Tensor patches(latent.t, latent.h / 2, latent.w / 2, 132);
    patchify<<<grid(patches.size()), 256>>>(patches.bf(), latent.data(), noise.samples.as<float>(),
                                            latent.h, latent.w, patches.size());
    Tensor x = linear(gpu, weights, patches, "vid_in.proj");
    patches = {};
    Tensor txt(text.t, text.h, text.w, text.c);
    GPU(cudaMemcpyAsync(txt.bf(), text.bf(), text.size() * 2, cudaMemcpyDeviceToDevice));
    struct Layout {
        std::vector<Window> windows;
        Buffer device;
    };
    Layout layouts[2];
    auto length = [](Window w) { return w.dt * w.dh * w.dw + 58; };
    for (int shifted = 0; shifted < 2; ++shifted) {
        auto& l = layouts[shifted];
        l.windows = windows(x, shifted);
        std::stable_sort(l.windows.begin(), l.windows.end(),
                         [&](Window a, Window b) { return length(a) < length(b); });
        l.device = Buffer(l.windows.size() * sizeof(Window));
        GPU(cudaMemcpyAsync(l.device.storage.get(), l.windows.data(), l.windows.size() * sizeof(Window),
                            cudaMemcpyHostToDevice));
    }
    for (int i = 0; i < 36; ++i) {
        DeviceWeights transient(weights.file, true);
        auto& ws = i < resident ? weights : transient;
        auto key = "blocks." + std::to_string(i);
        Branch vb{gpu, ws, embedding, key, "vid"}, tb{gpu, ws, embedding, key, "txt"};
        auto qkv = vb.qkv(x), tqkv = tb.qkv(txt);
        Tensor va(x.t, x.h, x.w, 3072), ta(1, 1, 58, 3072);
        auto& layout = layouts[i % 2];
        auto& win = layout.windows;
        Buffer text_windows(ta.size() * 2 * win.size());
        Norms norms{ws.get(key + ".attn.norm_q.vid.weight").as<Brain>(),
                    ws.get(key + ".attn.norm_k.vid.weight").as<Brain>(),
                    ws.get(key + ".attn.norm_q.txt.weight").as<Brain>(),
                    ws.get(key + ".attn.norm_k.txt.weight").as<Brain>()};
        for (size_t j = 0; j < win.size();) {
            int len = length(win[j]), batch = 1;
            while (j + batch < win.size() && length(win[j + batch]) == len && batch < 8)
                ++batch;
            Tensor q(batch, 1, len, 3072), k(batch, 1, len, 3072), v(batch, 1, len, 3072);
            auto* group = layout.device.as<Window>() + j;
            gather_qkv<<<dim3(len * 24, batch), 128>>>(q.bf(), k.bf(), v.bf(), qkv.bf(), tqkv.bf(),
                                                       norms, group, x.h, x.w);
            auto o = attn.run(gpu, q, k, v, batch);
            scatter_window<<<dim3(grid(size_t(len) * 3072), batch), 256>>>(
                va.bf(), text_windows.as<Brain>() + j * ta.size(), o.bf(), group, x.h, x.w, len * 3072);
            j += batch;
        }
        qkv = {};
        tqkv = {};
        average_text<<<grid(ta.size()), 256>>>(ta.bf(), text_windows.as<Brain>(), win.size(),
                                               ta.size());
        vb.finish(x, va);
        tb.finish(txt, ta);
        if (i == 0 && first_block)
            first_block(x);
    }
    Tensor pred = linear(gpu, weights, x, "vid_out.proj"), out(latent.t, latent.h, latent.w, 16);
    unpatch_step<<<grid(out.size()), 256>>>(out.data(), pred.bf(), noise.samples.as<float>(), latent.h,
                                            latent.w, out.size());
    return out;
}
Noise normal_noise(int t, int h, int w, uint32_t seed) {
    size_t length = size_t(t) * h * w * 16;
    Noise tensor{Buffer(length * 4), t, h, w};
    std::mt19937 gen(seed);
    std::vector<float> host(length);
    const size_t plane = size_t(t) * h * w;
    for (size_t base = 0; base < length; base += 16) {
        float u[16];
        for (auto& f : u)
            f = (gen() & 0xffffff) * (1.f / 16777216.f);
        for (int i = 0; i < 8; ++i) {
            float r = std::sqrt(-2.f * std::log(1.f - u[i])),
                  theta = 2 * std::numbers::pi_v<float> * u[i + 8];
            for (int offset : {0, 8}) {
                auto n = base + i + offset;
                host[(n % plane) * 16 + n / plane] = offset ? r * std::sin(theta) : r * std::cos(theta);
            }
        }
    }
    GPU(cudaMemcpy(tensor.samples.storage.get(), host.data(), host.size() * 4, cudaMemcpyHostToDevice));
    return tensor;
}
