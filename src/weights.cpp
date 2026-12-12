#include "weights.hpp"
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <yyjson.h>

std::filesystem::path default_model_dir() {
    if (const char* dir = std::getenv("SEEDVR2_MODEL_DIR"); dir && *dir)
        return dir;
    return "models";
}

static uint64_t field(yyjson_val* array, size_t index) {
    auto* value = yyjson_arr_get(array, index);
    if (!yyjson_is_uint(value))
        throw std::runtime_error("invalid safetensors integer");
    return yyjson_get_uint(value);
}
Weights::Weights(const std::filesystem::path& path) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        throw std::runtime_error("cannot open " + path.string());
    struct stat st{};
    if (fstat(fd, &st) || st.st_size < 10) {
        close(fd);
        throw std::runtime_error("invalid file: " + path.string());
    }
    length = st.st_size;
    mapping = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapping == MAP_FAILED)
        throw std::runtime_error("mmap failed: " + path.string());
    try {
        uint64_t header;
        std::memcpy(&header, mapping, sizeof(header));
        if (header > length - 8 || header > 100'000'000)
            throw std::runtime_error("invalid safetensors header length");
        auto* start = static_cast<char*>(mapping) + 8;
        std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(yyjson_read(start, header, 0),
                                                                    yyjson_doc_free);
        auto* root = yyjson_doc_get_root(doc.get());
        if (!yyjson_is_obj(root))
            throw std::runtime_error("invalid safetensors JSON");
        size_t i, n;
        yyjson_val *key, *object;
        yyjson_obj_foreach(root, i, n, key, object) {
            std::string name = yyjson_get_str(key);
            if (name == "__metadata__")
                continue;
            auto* type = yyjson_obj_get(object, "dtype");
            auto* dims = yyjson_obj_get(object, "shape");
            auto* offsets = yyjson_obj_get(object, "data_offsets");
            if (!yyjson_is_str(type) || !yyjson_is_arr(dims) || yyjson_arr_size(offsets) != 2)
                throw std::runtime_error("invalid tensor: " + name);
            auto begin = field(offsets, 0), end = field(offsets, 1);
            if (end < begin || end > length - 8 - header)
                throw std::runtime_error("invalid offsets: " + name);
            Weight entry{yyjson_get_str(type),
                         {},
                         {reinterpret_cast<std::byte*>(start + header + begin), end - begin}};
            size_t unit = 0;
            if (entry.dtype == "F16" || entry.dtype == "BF16")
                unit = 2;
            if (entry.dtype == "F32")
                unit = 4;
            if (entry.dtype == "U8" || entry.dtype == "I8" || entry.dtype == "F8_E4M3")
                unit = 1;
            if (!unit)
                throw std::runtime_error("unsupported dtype: " + entry.dtype);
            size_t bytes = unit;
            for (size_t j = 0; j < yyjson_arr_size(dims); ++j) {
                auto d = field(dims, j);
                if (d > INT32_MAX || __builtin_mul_overflow(bytes, d, &bytes))
                    throw std::runtime_error("invalid shape: " + name);
                entry.shape.push_back(d);
            }
            if (bytes != end - begin || !entries.emplace(name, std::move(entry)).second)
                throw std::runtime_error("inconsistent tensor: " + name);
        }
    } catch (...) {
        munmap(mapping, length);
        throw;
    }
}
void Weights::release_pages() const {
    if (madvise(mapping, length, MADV_DONTNEED))
        throw std::runtime_error("cannot release resident weight pages");
}
Weights::~Weights() {
    munmap(mapping, length);
}

const Weight& Weights::operator[](const std::string& key) const {
    auto it = entries.find(key);
    if (it == entries.end())
        throw std::runtime_error("missing model tensor " + key);
    return it->second;
}
void Weights::expect(const std::string& key, std::string_view dtype,
                     std::initializer_list<int64_t> shape) const {
    const auto& value = (*this)[key];
    if (value.dtype != dtype ||
        !std::equal(shape.begin(), shape.end(), value.shape.begin(), value.shape.end()))
        throw std::runtime_error("unexpected shape or dtype for " + key);
}
void validate_vae_schema(const Weights& w) {
    auto norm = [&](const std::string& name, int c) {
        w.expect(name + ".weight", "F16", {c});
        w.expect(name + ".bias", "F16", {c});
    };
    auto conv = [&](const std::string& name, int out, int in, int kt, int ks) {
        w.expect(name + ".weight", "F16", {out, in, kt, ks, ks});
        w.expect(name + ".bias", "F16", {out});
    };
    auto resnet = [&](const std::string& name, int in, int out) {
        norm(name + ".norm1", in);
        norm(name + ".norm2", out);
        conv(name + ".conv1", out, in, 3, 3);
        conv(name + ".conv2", out, out, 3, 3);
        if (in != out)
            conv(name + ".conv_shortcut", out, in, 1, 1);
    };
    for (bool decode : {false, true}) {
        std::string side = decode ? "decoder" : "encoder";
        int c = decode ? 512 : 128;
        conv(side + ".conv_in", c, decode ? 16 : 3, 3, 3);
        for (int i = 0; i < 4; ++i) {
            constexpr int channels[]{128, 256, 512, 512};
            int next = channels[decode ? 3 - i : i];
            auto name = side + (decode ? ".up_blocks." : ".down_blocks.") + std::to_string(i);
            for (int j = 0; j < (decode ? 3 : 2); ++j) {
                resnet(name + ".resnets." + std::to_string(j), c, next);
                c = next;
            }
            if (i < 3) {
                if (decode) {
                    auto up = name + ".upsamplers.0";
                    conv(up + ".upscale_conv", c * 4 * (i < 2 ? 2 : 1), c, 1, 1);
                    conv(up + ".conv", c, c, 3, 3);
                } else
                    conv(name + ".downsamplers.0.conv", c, c, i == 0 ? 1 : 3, 3);
            }
        }
        auto mid = side + ".mid_block";
        for (int j = 0; j < 2; ++j)
            resnet(mid + ".resnets." + std::to_string(j), 512, 512);
        auto attn = mid + ".attentions.0";
        norm(attn + ".group_norm", 512);
        for (auto proj : {".to_q", ".to_k", ".to_v", ".to_out.0"}) {
            w.expect(attn + proj + ".weight", "F16", {512, 512});
            w.expect(attn + proj + ".bias", "F16", {512});
        }
        norm(side + ".conv_norm_out", c);
        conv(side + ".conv_out", decode ? 3 : 32, c, 3, 3);
    }
}
void validate_dit_schema(const Weights& w, bool fp4) {
    auto dense = [&](const std::string& key, int out, int in) {
        w.expect(key + ".weight", "F16", {out, in});
        w.expect(key + ".bias", "F16", {out});
    };
    w.expect("positive_conditioning", "BF16", {58, 5120});
    dense("txt_in", 3072, 5120);
    dense("vid_in.proj", 3072, 132);
    dense("vid_out.proj", 64, 3072);
    dense("emb_in.proj_in", 3072, 256);
    dense("emb_in.proj_hid", 3072, 3072);
    dense("emb_in.proj_out", 18432, 3072);
    auto quantized = [&](const std::string& key, int out, int in, bool bias) {
        w.expect(key + ".weight", fp4 ? "U8" : "I8", {out, fp4 ? in / 2 : in});
        if (fp4) {
            w.expect(key + ".weight_scale", "F8_E4M3", {out, in / 16});
            w.expect(key + ".weight_scale_2", "F32", {});
        } else
            w.expect(key + ".weight_scale", "F32", {out, 1});
        if (bias)
            w.expect(key + ".bias", "F16", {out});
        auto& config = w[key + ".comfy_quant"];
        std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
            yyjson_read(reinterpret_cast<const char*>(config.bytes.data()), config.bytes.size(), 0),
            yyjson_doc_free);
        auto* root = yyjson_doc_get_root(doc.get());
        auto fmt = yyjson_get_str(yyjson_obj_get(root, "format"));
        if (!fmt || std::string_view(fmt) != (fp4 ? "nvfp4" : "int8_tensorwise") ||
            (!fp4 && (!yyjson_get_bool(yyjson_obj_get(root, "convrot")) ||
                      yyjson_get_int(yyjson_obj_get(root, "convrot_groupsize")) != 256)))
            throw std::runtime_error("unsupported quantization for " + key);
    };
    for (int i = 0; i < 36; ++i) {
        auto base = "blocks." + std::to_string(i);
        for (std::string side : {"vid", "txt"}) {
            quantized(base + ".attn.proj_qkv." + side, 9216, 3072, false);
            quantized(base + ".attn.proj_out." + side, 3072, 3072, true);
            quantized(base + ".mlp." + side + ".proj_in", 12288, 3072, true);
            quantized(base + ".mlp." + side + ".proj_out", 3072, 12288, true);
            for (auto norm : {"norm_q", "norm_k"})
                w.expect(base + ".attn." + norm + "." + side + ".weight", "F16", {128});
            for (std::string layer : {"attn", "mlp"})
                for (auto field : {"_scale", "_shift", "_gate"})
                    w.expect(base + ".ada." + side + "." + layer + field, "F16", {3072});
        }
    }
}
