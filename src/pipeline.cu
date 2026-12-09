#include "dit.cuh"
#include "image.cuh"
#include "pipeline.hpp"
#include "vae.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <sys/mman.h>
#include <unistd.h>
namespace fs = std::filesystem;
namespace {
constexpr int H = 1536, W = 2688, LH = H / 8, LW = W / 8, overlap = 64;
constexpr size_t frame_bytes = size_t(W) * H * 3;
using Clock = std::chrono::steady_clock;
class Timer {
    Clock::time_point last = Clock::now(), start = last;

  public:
    void stage(const char* label) {
        GPU(cudaDeviceSynchronize());
        auto now = Clock::now();
        std::cerr << label << " " << std::chrono::duration<double>(now - last).count() << " s\n";
        last = now;
    }
    void total() {
        std::cerr << "total " << std::chrono::duration<double>(Clock::now() - start).count() << " s\n";
    }
};
// Seekable clip intermediates use anonymous, file-backed storage, reclaimed on exit.
class Scratch {
    FILE* file = std::tmpfile();
    size_t length = 0;
    void* mapping = nullptr;

  public:
    Scratch() {
        if (!file)
            throw std::runtime_error("cannot create scratch file");
    }
    Scratch(const Scratch&) = delete;
    ~Scratch() {
        if (mapping)
            munmap(mapping, length);
        if (file)
            fclose(file);
    }
    void append(const std::vector<uint8_t>& v) {
        if (std::fwrite(v.data(), 1, v.size(), file) != v.size())
            throw std::runtime_error("scratch write failed");
        length += v.size();
    }
    void map(size_t bytes = 0) {
        if (bytes) {
            std::ifstream info("/proc/meminfo");
            std::string field, line;
            size_t kib = 0;
            while (info >> field) {
                if (field == "MemAvailable:") {
                    info >> kib;
                    break;
                }
                std::getline(info, line);
            }
            if (bytes <= 12ull * 1024 * 1024 * 1024 && bytes <= kib * 1024ull / 3) {
                void* ptr =
                    mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (ptr != MAP_FAILED) {
                    length = bytes;
                    mapping = ptr;
                    madvise(ptr, bytes, MADV_HUGEPAGE);
                    return;
                }
            }
        }
        if (bytes) {
            int err = posix_fallocate(fileno(file), 0, bytes);
            if (err)
                throw std::runtime_error("cannot allocate video scratch: " +
                                         std::string(strerror(err)));
            length = bytes;
        }
        if (fflush(file))
            throw std::runtime_error("scratch flush failed");
        auto ptr = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, fileno(file), 0);
        if (ptr == MAP_FAILED)
            throw std::runtime_error("scratch mmap failed");
        mapping = ptr;
    }
    template <class T> T* at(size_t i = 0) {
        return static_cast<T*>(mapping) + i;
    }
};
// A bounded staging ring makes the DMA source/destination pinned even when
// long shots spill to file-backed scratch. Events protect the two reused slots.
class TransferRing {
    struct Slot {
        void* host = nullptr;
        cudaEvent_t event = nullptr;
        void* destination = nullptr;
        size_t bytes = 0;
        Slot() {
            GPU(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        }
        ~Slot() {
            cudaEventSynchronize(event);
            if (host)
                cudaFreeHost(host);
            cudaEventDestroy(event);
        }
        void finish() {
            GPU(cudaEventSynchronize(event));
            if (destination) {
                std::memcpy(destination, host, bytes);
                destination = nullptr;
            }
        }
    };
    std::array<Slot, 2> slots;
    size_t capacity;
    unsigned cursor = 0;
    Slot& next(size_t bytes) {
        if (bytes > capacity)
            throw std::runtime_error("transfer exceeds slot capacity");
        auto& slot = slots[cursor++ % slots.size()];
        slot.finish();
        return slot;
    }

  public:
    explicit TransferRing(size_t size) : capacity(size) {
        for (auto& slot : slots)
            GPU(cudaMallocHost(&slot.host, size));
    }
    template <class Fill> void upload(void* device, size_t bytes, Fill fill) {
        auto& slot = next(bytes);
        fill(static_cast<uint8_t*>(slot.host));
        GPU(cudaMemcpyAsync(device, slot.host, bytes, cudaMemcpyHostToDevice));
        GPU(cudaEventRecord(slot.event));
    }
    void download(void* host, const void* device, size_t bytes) {
        auto& slot = next(bytes);
        GPU(cudaMemcpyAsync(slot.host, device, bytes, cudaMemcpyDeviceToHost));
        GPU(cudaEventRecord(slot.event));
        slot.destination = host;
        slot.bytes = bytes;
    }
    void finish() {
        for (auto& slot : slots)
            slot.finish();
    }
};
struct Tile {
    int y, x, h, w;
    size_t offset;
};
__global__ void pixels_to_half(half* out, const uint8_t* src, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        out[i] = float(src[i]) * (2.f / 255) - 1.f;
}
Tensor tile_pixels(Scratch& ref, TransferRing& transfers, int start, int count, int frames, Tile a) {
    Tensor x(count, a.h, a.w, 3);
    Buffer bytes(x.size());
    size_t pitch = a.w * 3;
    size_t per = size_t(a.h) * pitch;
    for (int first = 0; first < count; first += 4) {
        int length = std::min(4, count - first);
        transfers.upload(
            bytes.as<uint8_t>() + size_t(first) * per, size_t(length) * per, [&](uint8_t* dst) {
                for (int i = 0; i < length; ++i) {
                    auto* src =
                        ref.at<uint8_t>(size_t(std::min(start + first + i, frames - 1)) * frame_bytes +
                                        (a.y * W + a.x) * 3);
                    for (int y = 0; y < a.h; ++y) {
                        std::memcpy(dst, src + size_t(y) * W * 3, pitch);
                        dst += pitch;
                    }
                }
            });
    }
    pixels_to_half<<<grid(x.size()), 256>>>(x.data(), bytes.as<uint8_t>(), x.size());
    return x;
}
__device__ float ramp(int i, int n) {
    return n <= 1 ? 0.f : .5f - .5f * cospif(float(i) / (n - 1));
}
__device__ float feather(int index, int length, int start, int full, int overlap_size) {
    int n = min(overlap_size, length / 2);
    if (start > 0 && index < n)
        return ramp(index, n);
    if (start + length < full && index >= length - n)
        return ramp(length - 1 - index, n);
    return 1.f;
}
__global__ void blend(float* sum, float* den, const half* src, int t, Tile a, int height, int width,
                      int c, int ov, bool count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= t * a.h * a.w * c)
        return;
    int x = i / c % a.w, y = i / (c * a.w) % a.h, f = i / (a.w * a.h * c);
    float weight = feather(x, a.w, a.x, width, ov) * feather(y, a.h, a.y, height, ov);
    int pixel = (y + a.y) * width + x + a.x;
    sum[(size_t(f) * height * width + pixel) * c + i % c] += weight * float(src[i]);
    if (count && f == 0 && i % c == 0)
        den[pixel] += weight;
}
__global__ void finish_blend(half* dst, const float* sum, const float* den, int hw, int c, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        dst[i] = sum[i] / fmaxf(1e-6f, den[(i / c) % hw]);
}
__global__ void merge_chunks(half* dst, const half* src, int n, int plane, int fade) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    int t = i / plane;
    if (t < fade) {
        float alpha = ramp(t, fade);
        dst[i] = float(dst[i]) * (1 - alpha) + float(src[i]) * alpha;
    } else
        dst[i] = src[i];
}
Tensor tile_latent(const Tensor& latent, int f, Tile a, int count) {
    Tensor z(count, a.h / 8, a.w / 8, 16);
    const half* src = latent.data() + ((size_t(f) * LH + a.y / 8) * LW + a.x / 8) * 16;
    for (int t = 0; t < count; ++t)
        GPU(cudaMemcpy2DAsync(z.data() + size_t(t) * z.h * z.w * 16, z.w * 32,
                              src + size_t(t) * LH * LW * 16, LW * 32, z.w * 32, z.h,
                              cudaMemcpyDeviceToDevice));
    return z;
}
class PartialOutput {
    fs::path tmp;

  public:
    explicit PartialOutput(const fs::path& dst) {
        std::string name = dst.string() + ".partial.XXXXXX";
        int fd = mkstemp(name.data());
        if (fd < 0)
            throw std::runtime_error("cannot create output beside " + dst.string());
        close(fd);
        tmp = name;
    }
    const fs::path& path() const {
        return tmp;
    }
    void publish(const fs::path& dest) {
        fs::create_hard_link(tmp, dest);
    }
    ~PartialOutput() {
        std::error_code ec;
        fs::remove(tmp, ec);
    }
};
} // namespace
void restore(const Options& options) {
    if (fs::exists(options.output))
        throw std::runtime_error("output already exists: " + options.output.string());
    Timer timer;
    PartialOutput tmp(options.output);
    Weights vae_file(options.models / vae_name),
        dit_file(options.models / (options.nvfp4 ? fp4_name : int8_name));
    validate_vae_schema(vae_file);
    validate_dit_schema(dit_file, options.nvfp4);
    VideoInput input(options.input);
    Compute gpu;
    Scratch refs;
    std::vector<uint8_t> host(frame_bytes);
    auto matrix = color_matrix(input.format->streams[input.video]->codecpar);
    input.read([&](const AVFrame& frame) {
        Buffer rgb = resize_frame(
            frame, matrix, options.reference_mode ? ChromaFilter::bicubic : ChromaFilter::bilinear);
        GPU(cudaMemcpy(host.data(), rgb.storage.get(), frame_bytes, cudaMemcpyDeviceToHost));
        refs.append(host);
    });
    refs.map();
    if (input.timing.size() > size_t(std::numeric_limits<int>::max() - 3))
        throw std::runtime_error("too many frames");
    int frames = static_cast<int>(input.timing.size());
    // ceil((frames-1)/4)+1 including singleton clips.
    int latents = (frames - 1 + 3) / 4 + 1;
    if (size_t(latents) * LH * LW * 16 > std::numeric_limits<int>::max())
        throw std::runtime_error("shot exceeds native latent index range");
    std::vector<Tile> tiles;
    size_t tile_samples = 0;
    for (int y = 0; y < H; y += options.tile - overlap)
        for (int x = 0; x < W; x += options.tile - overlap) {
            Tile a{y, x, std::min(options.tile, H - y), std::min(options.tile, W - x), tile_samples};
            if ((y && a.h <= overlap) || (x && a.w <= overlap))
                continue;
            tiles.push_back(a);
            tile_samples += size_t(frames) * a.h * a.w * 3;
        }
    std::cerr << "frames=" << frames << " latents=" << latents << " tiles=" << tiles.size()
              << " precision=" << (options.nvfp4 ? "nvfp4" : "int8")
              << " mode=" << (options.reference_mode ? "reference" : "fast") << '\n';
    timer.stage("NVDEC + Lanczos");
    Tensor encoded(latents, LH, LW, 16);
    {
        Vae vae(gpu, vae_file, options.reference_mode);
        TransferRing transfers(size_t(options.tile) * options.tile * 3 * 4);
        Buffer acc(encoded.size() * 4), den(LH * LW * 4);
        GPU(cudaMemsetAsync(acc.storage.get(), 0, encoded.size() * 4));
        GPU(cudaMemsetAsync(den.storage.get(), 0, LH * LW * 4));
        for (auto a : tiles) {
            Tile small{a.y / 8, a.x / 8, a.h / 8, a.w / 8, 0};
            int batch = vae.latent_batch_limit(a.h, a.w);
            for (int f = 0; f < latents;) {
                int length = f ? std::min(batch, latents - f) : 1;
                auto x = tile_pixels(refs, transfers, f ? 4 * f - 3 : 0, f ? 4 * length : 1, frames, a);
                auto z = vae.encode(x, f == 0);
                blend<<<grid(z.size()), 256>>>(acc.as<float>() + size_t(f) * LH * LW * 16,
                                               den.as<float>(), z.data(), length, small, LH, LW, 16, 8,
                                               f == 0);
                f += length;
            }
        }
        finish_blend<<<grid(encoded.size()), 256>>>(encoded.data(), acc.as<float>(), den.as<float>(),
                                                    LH * LW, 16, encoded.size());
    }
    timer.stage("VAE encode");
    Tensor merged(latents, LH, LW, 16);
    {
        int chunk = (options.chunk - 1) / 4 + 1, ov = std::min(2, chunk - 1);
        Dit model(gpu, dit_file, size_t(std::min(chunk, latents)) * LH * LW / 4);
        std::map<int, Noise> noise;
        for (int f = 0; f < latents; f += chunk - ov) {
            int length = std::min(chunk, latents - f);
            auto& sample = noise[length];
            if (!sample.samples.storage)
                sample = normal_noise(length, LH, LW, options.seed);
            auto out = model.denoise(encoded.frame_slice(f, length), sample);
            merge_chunks<<<grid(out.size()), 256>>>(merged.frame_slice(f, length).data(), out.data(),
                                                    out.size(), LH * LW * 16,
                                                    f ? std::min(ov, length) : 0);
            if (f + length == latents)
                break;
        }
    }
    encoded = {};
    timer.stage("DiT + merge");
    Scratch tiles_out;
    tiles_out.map(tile_samples * 2);
    {
        Vae vae(gpu, vae_file, options.reference_mode);
        TransferRing transfers(size_t(options.tile) * options.tile * 3 * 4 * sizeof(half));
        for (auto a : tiles) {
            int batch = vae.latent_batch_limit(a.h, a.w);
            for (int f = 0; f < latents;) {
                int length = f ? std::min(batch, latents - f) : 1;
                auto y = vae.decode(tile_latent(merged, f, a, length), f == 0);
                int first = f ? 4 * f - 3 : 0, count = std::min(frames - first, y.t);
                size_t per = size_t(a.h) * a.w * 3;
                for (int start = 0; start < count; start += 4) {
                    int take = std::min(4, count - start);
                    transfers.download(tiles_out.at<half>(a.offset + size_t(first + start) * per),
                                       y.data() + size_t(start) * per, take * per * sizeof(half));
                }
                f += length;
            }
        }
        transfers.finish();
    }
    merged = {};
    timer.stage("VAE decode");
    {
        VideoOutput output(tmp.path(), input);
        size_t features_bytes = tile_samples / frames * sizeof(half);
        Buffer stage(features_bytes + frame_bytes);
        TransferRing transfers(features_bytes + frame_bytes);
        Buffer ref;
        ref.storage = std::shared_ptr<void>(stage.storage, stage.as<uint8_t>() + features_bytes);
        Buffer acc(frame_bytes * 4), den(size_t(H) * W * 4);
        GPU(cudaMemsetAsync(den.storage.get(), 0, size_t(H) * W * 4));
        Tensor decoded(1, H, W, 3);
        for (int f = 0; f < frames; ++f) {
            GPU(cudaMemsetAsync(acc.storage.get(), 0, frame_bytes * 4));
            transfers.upload(stage.storage.get(), features_bytes + frame_bytes, [&](uint8_t* dst) {
                for (auto a : tiles) {
                    size_t elements = size_t(a.h) * a.w * 3;
                    std::memcpy(dst, tiles_out.at<half>(a.offset + size_t(f) * elements),
                                elements * sizeof(half));
                    dst += elements * sizeof(half);
                }
                std::memcpy(dst, refs.at<uint8_t>(size_t(f) * frame_bytes), frame_bytes);
            });
            auto* data = stage.as<half>();
            for (auto a : tiles) {
                size_t elements = size_t(a.h) * a.w * 3;
                blend<<<grid(elements), 256>>>(acc.as<float>(), den.as<float>(), data, 1, a, H, W, 3,
                                               overlap, !f);
                data += elements;
            }
            finish_blend<<<grid(frame_bytes), 256>>>(decoded.data(), acc.as<float>(), den.as<float>(),
                                                     H * W, 3, frame_bytes);
            auto rgb = lab_transfer(gpu, decoded, ref);
            auto surface = output.frame();
            surface->pts = input.timing[f].pts;
            surface->duration = input.timing[f].duration;
            pack_nv12(rgb, *surface, {.2126f, .0722f, false});
            output.write(surface.get());
        }
        output.finish();
    }
    timer.stage("LAB + NVENC");
    tmp.publish(options.output);
    timer.total();
}
