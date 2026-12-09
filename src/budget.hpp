#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace budget {
inline constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
inline constexpr uint64_t host = 16 * GiB, device = 14 * GiB, frames = 8 * GiB;
// The host allowance also covers both pinned transfer slots and library allocations.
inline constexpr uint64_t host_margin = GiB, device_margin = 768 * MiB;
inline int segment_capacity(uint64_t rss, uint64_t weight_bytes, uint64_t bytes_per_frame, int chunk,
                            int requested) {
    if (rss >= host || weight_bytes + host_margin >= host - rss)
        throw std::runtime_error("insufficient space in 16 GiB host RSS budget");
    auto available = std::min(frames, host - rss - weight_bytes - host_margin);
    int limit = static_cast<int>(available / bytes_per_frame);
    if (limit < 1)
        throw std::runtime_error("a frame exceeds the host memory budget");
    if (requested && requested <= limit)
        return requested;
    int latent_window = (chunk - 1) / 4 + 1;
    int step = 4 * (latent_window - std::min(2, latent_window - 1));
    // Keep subsequent segments on the same VAE and DiT temporal grids as the input.
    // The segment tail can use the existing last-frame padding and output crop.
    int alignment = limit >= step ? step : 4;
    return limit >= alignment ? limit / alignment * alignment : limit;
}
uint64_t resident_bytes();
void check_host();
} // namespace budget
