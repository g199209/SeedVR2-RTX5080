#include "image.cuh"
#include <cmath>
#include <fstream>
#include <iostream>
int main(int argc, char** argv) try {
    if (argc != 3)
        return 2;
    VideoInput input(argv[1]);
    size_t n = 2688 * 1536 * 3;
    std::vector<uint8_t> actual(n), ref(n);
    std::ifstream stream(argv[2], std::ios::binary);
    if (!stream.read(reinterpret_cast<char*>(ref.data()), n))
        return 2;
    bool first = true;
    input.read([&](const AVFrame& frame) {
        if (!first)
            return;
        first = false;
        auto buf = resize_frame(frame, color_matrix(input.format->streams[input.video]->codecpar));
        GPU(cudaMemcpy(actual.data(), buf.storage.get(), n, cudaMemcpyDeviceToHost));
    });
    double sum = 0, bias = 0;
    int mx = 0;
    for (size_t i = 0; i < n; ++i) {
        int delta = int(actual[i]) - ref[i];
        sum += delta * delta;
        bias += delta;
        mx = std::max(mx, std::abs(delta));
    }
    std::cout << "RGB8 rms=" << std::sqrt(sum / n) << " bias=" << bias / n << " max=" << mx << '\n';
    return std::sqrt(sum / n) < 1.0 ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
