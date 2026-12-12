#include "pipeline.hpp"
#include "weights.hpp"
#include <charconv>
#include <iostream>
#include <string_view>
template <class T> T number(std::string_view value) {
    T result{};
    auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), result);
    if (ec != std::errc() || end != value.data() + value.size())
        throw std::runtime_error("invalid number: " + std::string(value));
    return result;
}
int main(int argc, char** argv) try {
    if (argc == 3 && std::string_view(argv[1]) == "inspect") {
        Weights weights(argv[2]);
        if (weights.contains("encoder.conv_in.weight"))
            validate_vae_schema(weights);
        if (weights.contains("blocks.0.attn.proj_qkv.vid.weight"))
            validate_dit_schema(weights, weights["blocks.0.attn.proj_qkv.vid.weight"].dtype == "U8");
        std::cout << argv[2] << ": " << weights.size() << " tensors\n";
        return 0;
    }
    if (argc < 3) {
        std::cerr << "Usage: seedvr2 INPUT.mp4 OUTPUT.mp4 [--scale 1.0..4.0] [--precision nvfp4|int8] "
                     "[--mode "
                     "fast|reference] [--chunk 13] "
                     "[--tile 768] [--seed 42] [--models DIR] [--segment-frames N]\n"
                     "       seedvr2 inspect CHECKPOINT\n"
                     "Default model directory: $SEEDVR2_MODEL_DIR or ./models\n";
        return argc == 2 && std::string_view(argv[1]) == "--help" ? 0 : 2;
    }
    Options opts{argv[1], argv[2], default_model_dir()};
    for (int i = 3; i < argc; i += 2) {
        if (i + 1 == argc)
            throw std::runtime_error("missing option value");
        std::string_view key = argv[i], value = argv[i + 1];
        if (key == "--scale") {
            opts.scale = number<double>(value);
            if (!(opts.scale >= 1.0 && opts.scale <= 4.0))
                throw std::runtime_error("scale must be in [1.0, 4.0]");
        } else if (key == "--precision") {
            if (value != "int8" && value != "nvfp4")
                throw std::runtime_error("unknown DiT precision");
            opts.nvfp4 = value == "nvfp4";
        } else if (key == "--mode" || key == "--vae") {
            if (value != "fast" && value != "reference")
                throw std::runtime_error("unknown execution mode");
            opts.reference_mode = value == "reference";
        } else if (key == "--chunk")
            opts.chunk = number<int>(value);
        else if (key == "--tile")
            opts.tile = number<int>(value);
        else if (key == "--seed")
            opts.seed = number<uint32_t>(value);
        else if (key == "--segment-frames") {
            opts.segment_frames = number<int>(value);
            if (opts.segment_frames < 1)
                throw std::runtime_error("segment-frames must be positive");
        } else if (key == "--models")
            opts.models = value;
        else
            throw std::runtime_error("unknown option: " + std::string(key));
    }
    if (opts.chunk < 1 || opts.chunk > 129 || (opts.chunk - 1) % 4)
        throw std::runtime_error("chunk must be 4n+1 in [1,129]");
    if (opts.tile < 128 || opts.tile > 1536 || opts.tile % 16)
        throw std::runtime_error("tile must be a multiple of 16 in [128,1536]");
    restore(opts);
} catch (const std::exception& e) {
    std::cerr << "seedvr2: " << e.what() << '\n';
    return 1;
}
