#include "image.cuh"
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) try {
    if (argc < 3)
        return 2;
    bool all = false;
    double scale = 2.0;
    for (int i = 3; i < argc; ++i) {
        std::string_view option = argv[i];
        if (option == "--all-frames") {
            all = true;
        } else if (option == "--scale" && i + 1 < argc) {
            std::string_view value = argv[++i];
            auto [end, ec] = std::from_chars(value.begin(), value.end(), scale);
            if (ec != std::errc{} || end != value.end())
                return 2;
        } else {
            return 2;
        }
    }
    VideoInput input(argv[1]);
    auto geometry = FrameGeometry::scaled(input.size, scale);
    const size_t n = geometry.output.pixels() * 3;
    std::vector<uint8_t> actual(n), ref(n);
    std::ifstream stream(argv[2], std::ios::binary);
    double worst = 0;
    int frames = 0;
    input.read([&](const AVFrame& frame) {
        if (frames && !all)
            return;
        if (!stream.read(reinterpret_cast<char*>(ref.data()), n))
            throw std::runtime_error("truncated RGB8 fixture");
        auto buf = resize_frame(frame, geometry,
                                color_matrix(input.format->streams[input.video]->codecpar, &frame));
        GPU(cudaMemcpy(actual.data(), buf.storage.get(), n, cudaMemcpyDeviceToHost));
        for (int y = 0; y < geometry.output.height; ++y) {
            int sy = std::min(y, geometry.content.height - 1);
            int first = y < geometry.content.height ? geometry.content.width : 0;
            for (int x = first; x < geometry.output.width; ++x) {
                int sx = std::min(x, geometry.content.width - 1);
                auto pixel = [&](int row, int col) {
                    return actual.data() + (size_t(row) * geometry.output.width + col) * 3;
                };
                if (std::memcmp(pixel(y, x), pixel(sy, sx), 3))
                    throw std::runtime_error("RGB edge extension differs from the edge pixel");
            }
        }
        double sum = 0, bias = 0;
        int mx = 0;
        for (size_t i = 0; i < n; ++i) {
            int delta = int(actual[i]) - ref[i];
            sum += delta * delta;
            bias += delta;
            mx = std::max(mx, std::abs(delta));
        }
        double rms = std::sqrt(sum / n);
        if (all)
            std::cout << "frame " << frames << " ";
        std::cout << "RGB8 rms=" << rms << " bias=" << bias / n << " max=" << mx << '\n';
        worst = std::max(worst, rms);
        ++frames;
    });
    if (!frames || (all && stream.peek() != std::char_traits<char>::eof()))
        throw std::runtime_error("video and RGB8 fixture frame counts differ");
    return worst < 1.0 ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
