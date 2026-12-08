#include "weights.hpp"
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <yyjson.h>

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
Weights::~Weights() {
    munmap(mapping, length);
}
