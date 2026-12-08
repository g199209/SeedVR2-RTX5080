#include "vae.cuh"
#include <chrono>
#include <iostream>
int main(int argc, char** argv) try {
    int tile = argc > 1 ? std::stoi(argv[1]) : 768, repeats = argc > 2 ? std::stoi(argv[2]) : 3;
    Compute g;
    Weights f(std::filesystem::path(model_root) / vae_name);
    Vae vae(g, f);
    Tensor z(1, tile / 8, tile / 8, 16);
    GPU(cudaMemset(z.data(), 0, z.size() * 2));
    for (int i = 0; i < repeats; ++i) {
        auto start = std::chrono::steady_clock::now();
        auto y = vae.decode(z, !i);
        GPU(cudaDeviceSynchronize());
        std::cout << "decode " << y.t << "x" << y.h << "x" << y.w << " "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                  << " s\n";
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
