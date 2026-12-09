#pragma once
#include <cstdint>
#include <filesystem>
struct Options {
    std::filesystem::path input, output, models;
    bool nvfp4 = true;
    bool reference_mode = false;
    int chunk = 13, tile = 768;
    uint32_t seed = 42;
    int segment_frames = 0;
    double scale = 2.0;
};
void restore(const Options&);
