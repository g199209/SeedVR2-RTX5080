#pragma once
#include <cstdint>
#include <filesystem>
struct Options {
    std::filesystem::path input, output, models;
    bool nvfp4 = false;
    int chunk = 13, tile = 768;
    uint32_t seed = 42;
};
void restore(const Options&);
