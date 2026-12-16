#pragma once

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace quantize {

struct FileCloser {
    void operator()(std::FILE* fp) const noexcept {
        if (fp) {
            std::fclose(fp);
        }
    }
};

using FileHandle = std::unique_ptr<std::FILE, FileCloser>;

FileHandle open_binary_file(const std::filesystem::path& path, const char* mode);
int seek_file(std::FILE* fp, uint64_t offset);
int runtime_n_dims(const ggml_tensor* t);

void permute_axes_0_1_f32(
    const float* src,
    float* dst,
    int64_t ne0,
    int64_t ne1,
    int64_t ne2,
    int64_t ne3
);

void read_existing_nn_metadata(
    const gguf_context* ctx,
    std::map<std::string, std::vector<int32_t>>& layouts,
    std::map<std::string, std::vector<int64_t>>& logical_shapes
);

void write_nn_metadata(
    gguf_context* ctx,
    const std::map<std::string, std::vector<int32_t>>& layouts,
    const std::map<std::string, std::vector<int64_t>>& logical_shapes
);

} // namespace quantize
