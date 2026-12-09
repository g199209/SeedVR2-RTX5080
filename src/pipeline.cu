#include "device_budget.cuh"
#include "dit.cuh"
#include "image.cuh"
#include "pipeline.hpp"
#include "vae.cuh"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <optional>
#include <unistd.h>
#include <vector>
namespace fs = std::filesystem;
namespace {
constexpr int overlap = 64;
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
// Reuse two pinned DMA slots for tile transfers.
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
Tensor tile_pixels(const uint8_t* ref, ImageSize image, TransferRing& transfers, int start, int count,
                   int frames, Tile a) {
    Tensor x(count, a.h, a.w, 3);
    Buffer bytes(x.size());
    size_t pitch = a.w * 3;
    size_t per = size_t(a.h) * pitch;
    for (int first = 0; first < count; first += 4) {
        int length = std::min(4, count - first);
        transfers.upload(
            bytes.as<uint8_t>() + size_t(first) * per, size_t(length) * per, [&](uint8_t* dst) {
                for (int i = 0; i < length; ++i) {
                    size_t frame = std::min(start + first + i, frames - 1);
                    auto* src = ref + (frame * image.pixels() + size_t(a.y) * image.width + a.x) * 3;
                    for (int y = 0; y < a.h; ++y) {
                        std::memcpy(dst, src + size_t(y) * image.width * 3, pitch);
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
    const half* src = latent.data() + ((size_t(f) * latent.h + a.y / 8) * latent.w + a.x / 8) * 16;
    for (int t = 0; t < count; ++t)
        GPU(cudaMemcpy2DAsync(z.data() + size_t(t) * z.h * z.w * 16, z.w * 32,
                              src + size_t(t) * latent.h * latent.w * 16, latent.w * 32, z.w * 32, z.h,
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
class Stream {
    const Options& options;
    const DeviceUsage& usage;
    VideoInput& input;
    const fs::path& destination;
    Timer& timer;
    const FrameGeometry geometry;
    const size_t frame_bytes;
    Weights vae_weights, dit_weights;
    Compute gpu;
    std::vector<Tile> tiles;
    size_t tile_elements = 0;
    std::unique_ptr<uint8_t[]> resized;
    std::vector<Timing> timing;
    std::optional<DeviceBudget> device;
    size_t workspace_per_frame = 0;
    int capacity = 0;
    int64_t written_frames = 0;

    Tensor encode(int frames, int latents, bool compact) {
        Tensor result(latents, geometry.output.height / 8, geometry.output.width / 8, 16);
        const int latent_pixels = result.h * result.w;
        Vae vae(gpu, vae_weights, options.reference_mode, compact ? 0 : device->available());
        TransferRing transfers(size_t(tiles.front().w) * tiles.front().h * 3 * 4);
        Buffer acc(result.size() * sizeof(float)), den(latent_pixels * sizeof(float));
        GPU(cudaMemsetAsync(acc.storage.get(), 0, result.size() * sizeof(float)));
        GPU(cudaMemsetAsync(den.storage.get(), 0, latent_pixels * sizeof(float)));
        for (auto a : tiles) {
            device->verify();
            Tile small{a.y / 8, a.x / 8, a.h / 8, a.w / 8, 0};
            int batch = vae.latent_batch_limit(a.h, a.w);
            for (int f = 0; f < latents;) {
                int length = f ? std::min(batch, latents - f) : 1;
                auto x = tile_pixels(resized.get(), geometry.output, transfers, f ? 4 * f - 3 : 0,
                                     f ? 4 * length : 1, frames, a);
                auto z = vae.encode(x, f == 0);
                blend<<<grid(z.size()), 256>>>(acc.as<float>() + size_t(f) * latent_pixels * 16,
                                               den.as<float>(), z.data(), length, small, result.h,
                                               result.w, 16, 8, f == 0);
                f += length;
            }
        }
        finish_blend<<<grid(result.size()), 256>>>(result.data(), acc.as<float>(), den.as<float>(),
                                                   latent_pixels, 16, result.size());
        return result;
    }
    Tensor denoise(const Tensor& encoded, bool compact) {
        int chunk = (options.chunk - 1) / 4 + 1, ov = std::min(2, chunk - 1);
        Tensor merged(encoded.t, encoded.h, encoded.w, 16);
        Dit model(gpu, dit_weights, size_t(std::min(chunk, encoded.t)) * encoded.h * encoded.w / 4,
                  compact ? 0 : device->available());
        std::map<int, Noise> noise;
        for (int f = 0; f < encoded.t; f += chunk - ov) {
            device->verify();
            int length = std::min(chunk, encoded.t - f);
            auto& sample = noise[length];
            if (!sample.samples.storage)
                sample = normal_noise(length, encoded.h, encoded.w, options.seed);
            auto out = model.denoise(encoded.frame_slice(f, length), sample);
            auto target = merged.frame_slice(f, length);
            merge_chunks<<<grid(out.size()), 256>>>(target.data(), out.data(), out.size(),
                                                    encoded.h * encoded.w * 16,
                                                    f ? std::min(ov, length) : 0);
            if (f + length == encoded.t)
                break;
        }
        return merged;
    }
    void decode(const Tensor& merged, int frames, half* decoded, bool compact, size_t& next_tile) {
        Vae vae(gpu, vae_weights, options.reference_mode, compact ? 0 : device->available());
        TransferRing transfers(size_t(tiles.front().w) * tiles.front().h * 3 * 4 * sizeof(half));
        for (; next_tile < tiles.size(); ++next_tile) {
            device->verify();
            const auto a = tiles[next_tile];
            int batch = vae.latent_batch_limit(a.h, a.w);
            for (int f = 0; f < merged.t;) {
                int length = f ? std::min(batch, merged.t - f) : 1;
                auto y = vae.decode(tile_latent(merged, f, a, length), f == 0);
                int first = f ? 4 * f - 3 : 0, count = std::min(frames - first, y.t);
                size_t per = size_t(a.h) * a.w * 3;
                for (int start = 0; start < count; start += 4) {
                    int take = std::min(4, count - start);
                    transfers.download(decoded + a.offset * frames + size_t(first + start) * per,
                                       y.data() + size_t(start) * per, take * per * sizeof(half));
                }
                f += length;
            }
            // Commit both DMA slots before advancing the restart point.
            transfers.finish();
        }
    }
    void write(VideoOutput& output, const half* tiles_out, int frames) {
        const auto size = geometry.output;
        size_t features_bytes = tile_elements * sizeof(half);
        Buffer stage(features_bytes + frame_bytes);
        TransferRing transfers(features_bytes + frame_bytes);
        Buffer ref;
        ref.storage = std::shared_ptr<void>(stage.storage, stage.as<uint8_t>() + features_bytes);
        Buffer acc(frame_bytes * 4), den(size.pixels() * 4);
        GPU(cudaMemsetAsync(den.storage.get(), 0, size.pixels() * 4));
        Tensor decoded(1, size.height, size.width, 3);
        for (int f = 0; f < frames; ++f) {
            GPU(cudaMemsetAsync(acc.storage.get(), 0, frame_bytes * 4));
            if (f % 16 == 0)
                device->verify();
            transfers.upload(stage.storage.get(), features_bytes + frame_bytes, [&](uint8_t* dst) {
                for (auto a : tiles) {
                    size_t elements = size_t(a.h) * a.w * 3;
                    std::memcpy(dst, tiles_out + a.offset * frames + size_t(f) * elements,
                                elements * sizeof(half));
                    dst += elements * sizeof(half);
                }
                std::memcpy(dst, resized.get() + size_t(f) * frame_bytes, frame_bytes);
            });
            auto* data = stage.as<half>();
            for (auto a : tiles) {
                size_t elements = size_t(a.h) * a.w * 3;
                blend<<<grid(elements), 256>>>(acc.as<float>(), den.as<float>(), data, 1, a,
                                               size.height, size.width, 3, overlap, !f);
                data += elements;
            }
            finish_blend<<<grid(frame_bytes), 256>>>(decoded.data(), acc.as<float>(), den.as<float>(),
                                                     size.pixels(), 3, frame_bytes);
            auto rgb = lab_transfer(gpu, decoded, ref);
            auto surface = output.frame();
            surface->pts = timing[f].pts;
            surface->duration = timing[f].duration;
            pack_nv12(rgb, *surface, {.2126f, .0722f, false});
            output.write(surface.get());
        }
    }
    void start_segment() {
        // Drop clean mmap pages before reserving the two full mappings in the RSS estimate.
        vae_weights.release_pages();
        dit_weights.release_pages();
        capacity = budget::segment_capacity(budget::resident_bytes(),
                                            vae_weights.mapped_bytes() + dit_weights.mapped_bytes(),
                                            workspace_per_frame, options.chunk, options.segment_frames);
        device.emplace(usage);
        // Release the entire RGB slab when the segment is complete.
        resized = std::make_unique_for_overwrite<uint8_t[]>(size_t(capacity) * frame_bytes);
        timing.reserve(capacity);
        std::cerr << "segment capacity=" << capacity
                  << " frame_workspace_MiB=" << workspace_per_frame * capacity / budget::MiB
                  << " gpu_pool_available_MiB=" << device->available() / budget::MiB << '\n';
    }
    void process(VideoOutput& output) {
        const int frames = static_cast<int>(timing.size()), latents = 1 + (frames + 2) / 4;
        timer.stage("NVDEC + Lanczos");
        // Both frame buffers count towards the same host budget. Allocate the
        // decoded storage once and reuse it if a smaller GPU schedule is required.
        auto decoded = std::make_unique_for_overwrite<half[]>(tile_elements * frames);
        auto run = [&](const char* stage, auto work) {
            try {
                return work(false);
            } catch (const DeviceMemoryError&) {
                device->reclaim();
                device->verify();
                std::cerr << "switching " << stage << " to its low-memory schedule\n";
                try {
                    return work(true);
                } catch (const DeviceMemoryError&) {
                    throw std::runtime_error(std::string(stage) +
                                             " cannot fit the 14 GiB device budget. Use a smaller tile "
                                             "or chunk, or free GPU memory");
                }
            }
        };
        auto encoded =
            run("VAE encode", [&](bool compact) { return encode(frames, latents, compact); });
        timer.stage("VAE encode");
        device->verify();
        vae_weights.release_pages();
        auto merged = run("DiT", [&](bool compact) { return denoise(encoded, compact); });
        encoded = {};
        timer.stage("DiT + merge");
        device->verify();
        dit_weights.release_pages();
        size_t next_tile = 0;
        run("VAE decode",
            [&](bool compact) { decode(merged, frames, decoded.get(), compact, next_tile); });
        merged = {};
        timer.stage("VAE decode");
        device->verify();
        write(output, decoded.get(), frames);
        timer.stage("LAB + NVENC");
        device->verify();
        written_frames += frames;
        std::cerr << "segment frames=" << frames << " total written=" << written_frames << '\n';
        timing.clear();
        resized.reset();
        device.reset();
    }

  public:
    Stream(const Options& opts, const DeviceUsage& usage, VideoInput& in, const fs::path& dst,
           Timer& clock)
        : options(opts), usage(usage), input(in), destination(dst), timer(clock),
          geometry(FrameGeometry::scaled(in.size, opts.scale)),
          frame_bytes(geometry.output.pixels() * 3), vae_weights(opts.models / vae_name),
          dit_weights(opts.models / (opts.nvfp4 ? fp4_name : int8_name)) {
        validate_vae_schema(vae_weights);
        validate_dit_schema(dit_weights, opts.nvfp4);
        for (int y = 0; y < geometry.output.height; y += opts.tile - overlap)
            for (int x = 0; x < geometry.output.width; x += opts.tile - overlap) {
                Tile a{y, x, std::min(opts.tile, geometry.output.height - y),
                       std::min(opts.tile, geometry.output.width - x), tile_elements};
                if ((y && a.h <= overlap) || (x && a.w <= overlap))
                    continue;
                tiles.push_back(a);
                tile_elements += size_t(a.h) * a.w * 3;
            }
    }
    void run() {
        VideoOutput output(destination, input, geometry.output);
        auto* parameters = input.format->streams[input.video]->codecpar;
        workspace_per_frame = frame_bytes + tile_elements * sizeof(half);
        std::cerr << "host_RSS_budget_MiB=16384 device_used_budget_MiB=14336 tiles=" << tiles.size()
                  << " input=" << input.size.width << 'x' << input.size.height
                  << " scale=" << options.scale << " content=" << geometry.content.width << 'x'
                  << geometry.content.height << " output=" << geometry.output.width << 'x'
                  << geometry.output.height << " precision=" << (options.nvfp4 ? "nvfp4" : "int8")
                  << '\n';
        input.read(
            [&](const AVFrame& frame) {
                if (timing.empty())
                    start_segment();
                if (timing.size() % 16 == 0)
                    device->verify();
                {
                    auto rgb = resize_frame(frame, geometry, color_matrix(parameters, &frame),
                                            options.reference_mode ? ChromaFilter::bicubic
                                                                   : ChromaFilter::bilinear);
                    GPU(cudaMemcpy(resized.get() + timing.size() * frame_bytes, rgb.storage.get(),
                                   frame_bytes, cudaMemcpyDeviceToHost));
                    timing.push_back({frame.best_effort_timestamp, frame.duration});
                }
                if (timing.size() == size_t(capacity))
                    process(output);
            },
            [&](AVPacket& pkt) { output.write_audio(pkt); });
        if (!timing.empty())
            process(output);
        output.finish();
        budget::check_host();
    }
};
} // namespace
void restore(const Options& options) {
    if (options.output == "-")
        throw std::runtime_error("output must be an MP4 file path");
    if (fs::exists(options.output))
        throw std::runtime_error("output already exists: " + options.output.string());
    PartialOutput tmp(options.output);
    Timer timer;
    DeviceUsage usage;
    VideoInput input(options.input);
    Stream stream(options, usage, input, tmp.path(), timer);
    stream.run();
    tmp.publish(options.output);
    timer.total();
}
