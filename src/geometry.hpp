#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

struct ImageSize {
    int width, height;
    constexpr size_t pixels() const {
        return size_t(width) * height;
    }
};

struct FrameGeometry {
    ImageSize content, output;

    static FrameGeometry scaled(ImageSize input, double scale) {
        if (!(scale >= 1.0 && scale <= 4.0))
            throw std::runtime_error("scale must be in [1.0, 4.0]");
        auto dimension = [scale](int size) {
            if (size < 1 || size * scale > std::numeric_limits<int>::max() - 16)
                throw std::runtime_error("invalid scaled video dimensions");
            // NV12 stores one chroma pair per 2x2 block. Resolve ties upwards.
            return 2 * static_cast<int>(std::round(size * scale / 2.0));
        };
        ImageSize content{dimension(input.width), dimension(input.height)};
        ImageSize output{(content.width + 15) / 16 * 16, (content.height + 15) / 16 * 16};
        if (output.pixels() > (std::numeric_limits<int>::max() - 255) / 3)
            throw std::runtime_error("scaled frame exceeds CUDA image indexing range");
        return {content, output};
    }
};
