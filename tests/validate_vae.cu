#include "conv.cuh"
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
// One nonzero weight per output channel makes the expected permutation
// exact. Odd, unequal spatial dimensions also exercise partial GEMM tiles.
void check_shuffled_projection(int channels, int ratio) {
    Tensor x(3, 3, 7, channels), y(x.t * ratio, 2 * x.h, 2 * x.w, channels);
    int outputs = 4 * ratio * channels;
    std::vector<half> input(x.size()), weight(size_t(outputs) * channels, half(0.f)), bias(outputs),
        got(y.size());
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = half(float(int((13 * (i / channels) + 7 * (i % channels)) % 101) - 50) / 16.f);
    for (int i = 0; i < outputs; ++i) {
        weight[size_t(i) * channels + (i + i / channels) % channels] = half(1.f);
        bias[i] = half(float(i % 13 - 6) / 8.f);
    }
    Buffer w(weight.size() * sizeof(half)), b(bias.size() * sizeof(half));
    GPU(cudaMemcpy(x.data(), input.data(), input.size() * sizeof(half), cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(w.storage.get(), weight.data(), weight.size() * sizeof(half),
                   cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(b.storage.get(), bias.data(), bias.size() * sizeof(half), cudaMemcpyHostToDevice));
    if (!shuffled_projection(x, w.as<half>(), b.as<half>(), ratio, y))
        throw std::runtime_error("missing upsample kernel");
    GPU(cudaMemcpy(got.data(), y.data(), got.size() * sizeof(half), cudaMemcpyDeviceToHost));
    for (int t = 0; t < y.t; ++t)
        for (int row = 0; row < y.h; ++row)
            for (int col = 0; col < y.w; ++col) {
                int phase = ((row % 2) * 2 + col % 2) * ratio + t % ratio;
                size_t src = ((t / ratio * x.h + row / 2) * x.w + col / 2) * channels;
                size_t dst = ((t * y.h + row) * y.w + col) * channels;
                for (int c = 0; c < channels; ++c) {
                    float expected =
                        float(input[src + (c + phase) % channels]) + float(bias[phase * channels + c]);
                    if (float(got[dst + c]) != expected)
                        throw std::runtime_error("incorrect shuffled projection");
                }
            }
}
int main(int argc, char** argv) try {
    if (argc != 2)
        return 2;
    fs::path folder = argv[1];
    Compute gpu;
    check_shuffled_projection(512, 2);
    check_shuffled_projection(256, 1);
    Weights file(fs::path(model_root) / vae_name);
    Vae vae(gpu, file);
    auto pixels = read_half(folder / "pixels.f16", 9 * 64 * 64 * 3);
    auto z = read_half(folder / "latent.f16", 3 * 8 * 8 * 16);
    auto decoded = read_half(folder / "decoded.f16", 9 * 64 * 64 * 3);
    for (bool decode : {false, true}) {
        for (int batch : {1, 2}) {
            for (int latent = 0; latent < 3;) {
                int length = latent ? std::min(batch, 3 - latent) : 1;
                int frame = latent ? 4 * latent - 3 : 0, count = latent ? 4 * length : 1;
                Tensor in = decode ? Tensor(length, 8, 8, 16) : Tensor(count, 64, 64, 3);
                auto ptr =
                    decode ? z.data() + latent * 8 * 8 * 16 : pixels.data() + frame * 64 * 64 * 3;
                GPU(cudaMemcpy(in.data(), ptr, in.size() * sizeof(half), cudaMemcpyHostToDevice));
                auto out = decode ? vae.decode(in, latent == 0) : vae.encode(in, latent == 0);
                if (out.t != (decode ? count : length))
                    throw std::runtime_error("incorrect causal slice length");
                compare(out,
                        decode ? decoded.data() + frame * 64 * 64 * 3 : z.data() + latent * 8 * 8 * 16,
                        decode ? "decode" : "encode");
                latent += length;
            }
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
