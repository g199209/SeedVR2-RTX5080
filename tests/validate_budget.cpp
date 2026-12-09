#include "budget.hpp"
#include <iostream>

namespace {
size_t storage_per_frame(int tile) {
    size_t pixels = 0;
    for (int y = 0; y < 1536; y += tile - 64)
        for (int x = 0; x < 2688; x += tile - 64) {
            int h = std::min(tile, 1536 - y), w = std::min(tile, 2688 - x);
            if ((y && h <= 64) || (x && w <= 64))
                continue;
            pixels += size_t(h) * w;
        }
    return size_t(2688) * 1536 * 3 + pixels * 3 * 2;
}
void require(bool ok) {
    if (!ok)
        throw std::runtime_error("segment budget check failed");
}
} // namespace
int main() try {
    auto normal = storage_per_frame(768);
    require(normal == 41140224);
    require(budget::segment_capacity(budget::GiB, 5 * budget::GiB, normal, 13, 0) == 205);
    require(budget::segment_capacity(budget::GiB, 5 * budget::GiB, normal, 13, 7) == 7);
    require(budget::segment_capacity(budget::GiB, 5 * budget::GiB, normal, 13, 999) == 205);
    for (int tile : {128, 256, 640, 768, 1536})
        for (int chunk = 1; chunk <= 129; chunk += 4) {
            const auto bytes = storage_per_frame(tile);
            const uint64_t base = 2 * budget::GiB, weights = 8 * budget::GiB;
            int n = budget::segment_capacity(base, weights, bytes, chunk, 0);
            require(size_t(n) * bytes <= budget::frames);
            require(base + weights + budget::host_margin + size_t(n) * bytes <= budget::host);
            require(n > 0 && (n - 1) % 4 == 0);
            if (n >= chunk) {
                int latent = (chunk - 1) / 4 + 1;
                require((n - chunk) % (4 * (latent - std::min(2, latent - 1))) == 0);
            }
            for (int64_t total : {864000LL, 2160000LL}) {
                int64_t written = 0;
                while (written < total) {
                    int frames = static_cast<int>(std::min<int64_t>(n, total - written));
                    int latents = 1 + (frames + 2) / 4;
                    require(frames <= 4 * latents - 3 && 4 * latents - 3 <= frames + 3);
                    written += frames;
                }
                require(written == total);
            }
        }
    bool refused = false;
    try {
        budget::segment_capacity(9 * budget::GiB, 7 * budget::GiB, normal, 13, 0);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    require(refused);
    std::cout << "RSS planning, window alignment and independent segments passed through 10h at 24 and "
                 "60 fps.\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
