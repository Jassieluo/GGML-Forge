#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "io/fs.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace runtime::debug {

inline const std::string& dump_dir() {
    static const std::string cached = []() -> std::string {
        const char* val = std::getenv("GGML_FORGE_DUMP_DIR");
        return val != nullptr ? std::string(val) : std::string{};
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
    if (data == nullptr || count == 0 || !dump_enabled(override_dir)) {
        return;
    }
    const std::string& dir = !override_dir.empty() ? override_dir : dump_dir();
    const std::filesystem::path dir_path = ::io::utf8_to_path(dir);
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
    std::cerr << "[runtime::debug] dumped " << name << " (count=" << count
              << ", rms=" << rms << ", min=" << lo << ", max=" << hi
              << ") -> " << ::io::path_to_utf8(file_path) << '\n';
}

inline void dump_tensor(
    const std::string& name,
    const ggml_tensor* tensor,
    const std::string& override_dir = ""
) {
    if (tensor == nullptr || !dump_enabled(override_dir)) {
        return;
    }
    const size_t n = static_cast<size_t>(ggml_nelements(tensor));
    if (n == 0) {
        return;
    }

    std::vector<float> buf(n);
    if (tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor)) {
        if (tensor->buffer != nullptr) {
            ggml_backend_tensor_get(tensor, buf.data(), 0, n * sizeof(float));
        } else if (tensor->data != nullptr) {
            std::memcpy(buf.data(), tensor->data, n * sizeof(float));
        } else {
            return;
        }
        dump_vector(name, buf.data(), n, override_dir);
    } else if (tensor->type == GGML_TYPE_F16 && ggml_is_contiguous(tensor)) {
        std::vector<ggml_fp16_t> hbuf(n);
        if (tensor->buffer != nullptr) {
            ggml_backend_tensor_get(tensor, hbuf.data(), 0, n * sizeof(ggml_fp16_t));
        } else if (tensor->data != nullptr) {
            std::memcpy(hbuf.data(), tensor->data, n * sizeof(ggml_fp16_t));
        } else {
            return;
        }
        ggml_fp16_to_fp32_row(hbuf.data(), buf.data(), static_cast<int64_t>(n));
        dump_vector(name, buf.data(), n, override_dir);
    }
}

} // namespace runtime::debug
