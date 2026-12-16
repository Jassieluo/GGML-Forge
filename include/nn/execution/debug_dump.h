#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace nn::debug {

inline const std::string& dump_dir() {
    static const std::string cached = []() -> std::string {
        const char* val = std::getenv("GGML_FORGE_DUMP_DIR");
        return val ? std::string(val) : std::string{};
    }();
    return cached;
}

inline bool dump_enabled(const std::string& override_dir = "") {
    return !override_dir.empty() || !dump_dir().empty();
}

inline void dump_vector(
    const std::string& name,
    const float* data,
    size_t count,
    const std::string& override_dir = ""
) {
    if (!data || count == 0 || !dump_enabled(override_dir)) return;
    const std::string& dir = !override_dir.empty() ? override_dir : dump_dir();
    const std::filesystem::path dir_path = std::filesystem::u8path(dir);
    std::filesystem::create_directories(dir_path);

    const std::filesystem::path file_path = dir_path / (name + ".bin");
    std::ofstream out(file_path, std::ios::binary);
    if (out) {
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(float)));
    }

    double sq_sum = 0.0;
    float lo = std::numeric_limits<float>::infinity();
    float hi = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < count; ++i) {
        const float v = data[i];
        sq_sum += static_cast<double>(v) * v;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    const double rms = std::sqrt(sq_sum / static_cast<double>(count));
    std::cerr << "[nn::debug] dumped " << name << " (count=" << count
              << ", rms=" << rms << ", min=" << lo << ", max=" << hi
              << ") -> " << file_path.string() << '\n';
}

inline void dump_tensor(
    const std::string& name,
    const ggml_tensor* tensor,
    const std::string& override_dir = ""
) {
    if (!tensor || !dump_enabled(override_dir)) return;
    const size_t n = static_cast<size_t>(ggml_nelements(tensor));
    if (n == 0) return;

    std::vector<float> buf(n);
    if (tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor)) {
        if (tensor->buffer) {
            ggml_backend_tensor_get(tensor, buf.data(), 0, n * sizeof(float));
        } else if (tensor->data) {
            std::memcpy(buf.data(), tensor->data, n * sizeof(float));
        } else {
            return;
        }
    } else if (tensor->type == GGML_TYPE_F16 && ggml_is_contiguous(tensor)) {
        std::vector<ggml_fp16_t> raw(n);
        if (tensor->buffer) {
            ggml_backend_tensor_get(tensor, raw.data(), 0, n * sizeof(ggml_fp16_t));
        } else if (tensor->data) {
            std::memcpy(raw.data(), tensor->data, n * sizeof(ggml_fp16_t));
        } else {
            return;
        }
        ggml_fp16_to_fp32_row(raw.data(), buf.data(), static_cast<int64_t>(n));
    } else {
        // Fallback: copy raw bytes only if F32 non-contiguous isn't straightforward;
        // callers typically dump materialized contiguous F32/F16 tensors.
        return;
    }

    dump_vector(name, buf.data(), n, override_dir);
}

} // namespace nn::debug
