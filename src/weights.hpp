#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <vector>

struct Weight {
    std::string dtype;
    std::vector<int64_t> shape;
    std::span<const std::byte> bytes;
};
class Weights {
  public:
    explicit Weights(const std::filesystem::path& path);
    ~Weights();
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;
    const Weight& operator[](const std::string& key) const;
    void expect(const std::string& key, std::string_view type,
                std::initializer_list<int64_t> shape) const;
    bool contains(const std::string& key) const {
        return entries.contains(key);
    }
    size_t mapped_bytes() const {
        return length;
    }
    void release_pages() const;
    size_t size() const {
        return entries.size();
    }

  private:
    void* mapping{};
    size_t length{};
    std::map<std::string, Weight> entries;
};
inline constexpr auto model_root = "./models";
inline constexpr auto vae_name = "seedvr2_ema_vae_fp16.safetensors";
inline constexpr auto int8_name = "seedvr2_7b_int8_convrot.safetensors";
inline constexpr auto fp4_name = "seedvr2_7b_nvfp4.safetensors";

void validate_vae_schema(const Weights&);
void validate_dit_schema(const Weights&, bool nvfp4);
