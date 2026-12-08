#include "vae.cuh"
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
namespace fs = std::filesystem;
std::vector<half> read_half(const fs::path& path, size_t size) {
    if (fs::file_size(path) != size * 2)
        throw std::runtime_error("unexpected size: " + path.string());
    std::vector<half> data(size);
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(data.data()), size * 2))
        throw std::runtime_error("fixture read failed");
    return data;
}
void compare(const Tensor& x, const half* ref, const char* label) {
    std::vector<half> data(x.size());
    GPU(cudaMemcpy(data.data(), x.data(), x.size() * 2, cudaMemcpyDeviceToHost));
    double sum = 0, squares = 0;
    float mx = 0;
    for (size_t i = 0; i < data.size(); ++i) {
        float diff = float(data[i]) - float(ref[i]);
        if (!std::isfinite(diff))
            throw std::runtime_error("nonfinite output");
        sum += diff * diff;
        squares += float(ref[i]) * float(ref[i]);
        mx = std::max(mx, std::abs(diff));
    }
    double rel = std::sqrt(sum / std::max(squares, 1e-15));
    std::cout << label << " rel_rms=" << rel << " max_abs=" << mx << '\n';
    if (rel > 0.025)
        throw std::runtime_error("VAE parity failed");
}
int main(int argc, char** argv) try {
    if (argc != 2)
        return 2;
    fs::path folder = argv[1];
    Compute gpu;
    Weights file(fs::path(model_root) / vae_name);
    Vae vae(gpu, file);
    auto pixels = read_half(folder / "pixels.f16", 9 * 64 * 64 * 3);
    auto z = read_half(folder / "latent.f16", 3 * 8 * 8 * 16);
    auto decoded = read_half(folder / "decoded.f16", 9 * 64 * 64 * 3);
    for (bool decode : {false, true}) {
        int start = 0;
        for (int i = 0; i < 3; ++i) {
            int count = i ? 4 : 1;
            Tensor in = decode ? Tensor(1, 8, 8, 16) : Tensor(count, 64, 64, 3);
            auto ptr = decode ? z.data() + i * 8 * 8 * 16 : pixels.data() + start * 64 * 64 * 3;
            GPU(cudaMemcpy(in.data(), ptr, in.size() * 2, cudaMemcpyHostToDevice));
            auto out = decode ? vae.decode(in, i == 0) : vae.encode(in, i == 0);
            compare(out, decode ? decoded.data() + start * 64 * 64 * 3 : z.data() + i * 8 * 8 * 16,
                    decode ? "decode" : "encode");
            start += count;
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
