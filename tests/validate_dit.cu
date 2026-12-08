#include "dit.cuh"
#include <cmath>
#include <fstream>
#include <iostream>
namespace fs = std::filesystem;
std::vector<half> read(const fs::path& path, size_t length) {
    if (fs::file_size(path) != length * 2)
        throw std::runtime_error("fixture size: " + path.string());
    std::vector<half> data(length);
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(data.data()), length * 2))
        throw std::runtime_error("fixture read");
    return data;
}
double check_tensor(const Tensor& x, const fs::path& path, bool brain = false) {
    std::vector<half> actual(x.size());
    auto ref = read(path, x.size());
    GPU(cudaMemcpy(actual.data(), x.data(), x.size() * 2, cudaMemcpyDeviceToHost));
    double sum = 0, norm = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        float a = brain ? float(reinterpret_cast<const Brain*>(actual.data())[i]) : float(actual[i]),
              b = float(ref[i]);
        if (!std::isfinite(a) || !std::isfinite(b))
            throw std::runtime_error("non-finite tensor: " + path.string());
        sum += (a - b) * (a - b);
        norm += b * b;
    }
    double err = std::sqrt(sum / norm);
    std::cout << path.filename() << " relative RMS " << err << std::endl;
    return err;
}
int main(int argc, char** argv) try {
    if (argc != 3)
        return 2;
    Weights ws(argv[1]);
    fs::path dir = argv[2];
    Compute g;
    Dit model(g, ws, 1536);
    double linear_error;
    {
        Tensor probe(1, 1, 128, 3072);
        auto fixture = read(dir / "linear_in.f16", probe.size());
        std::vector<Brain> input(fixture.size());
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = float(fixture[i]);
        GPU(cudaMemcpy(probe.bf(), input.data(), input.size() * 2, cudaMemcpyHostToDevice));
        DeviceWeights w(ws, true);
        auto y = projection(g, w, probe, "blocks.0.attn.proj_qkv.vid");
        linear_error = check_tensor(y, dir / "linear_out.f16", true);
    }
    Tensor z(3, 32, 64, 16);
    auto input = read(dir / "z.f16", z.size());
    GPU(cudaMemcpy(z.data(), input.data(), z.size() * 2, cudaMemcpyHostToDevice));
    auto noise = normal_noise(3, 32, 64, 42);
    std::vector<float> actual(z.size());
    GPU(cudaMemcpy(actual.data(), noise.samples.storage.get(), z.size() * 4, cudaMemcpyDeviceToHost));
    auto target = read(dir / "noise.f16", z.size());
    double noise_err = 0;
    for (size_t i = 0; i < actual.size(); ++i)
        noise_err = std::max(noise_err, double(std::abs(actual[i] - float(target[i]))));
    std::cout << "noise max error " << noise_err << std::endl;
    double block_err = 0;
    auto out = model.denoise(z, noise, [&](const Tensor& block) {
        block_err = check_tensor(block, dir / "block0.f16", true);
    });
    double final_err = check_tensor(out, dir / "result.f16");
    return linear_error < 0.001 && noise_err < 0.002 && block_err < 0.05 && final_err < 0.12 ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
