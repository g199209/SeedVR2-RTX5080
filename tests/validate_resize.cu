#include "image.cuh"
#include <cmath>
#include <fstream>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) try {
    bool all = argc == 4 && std::string_view(argv[3]) == "--all-frames";
    if (argc != 3 && !all)
        return 2;
    VideoInput input(argv[1]);
    auto geometry = FrameGeometry::scaled(input.size, 2.0);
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
