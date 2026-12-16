#include "gguf_metadata.h"

namespace quantize {
namespace {

bool read_integer_array(const gguf_context* ctx, int64_t key_id, std::vector<int64_t>& out) {
    if (gguf_get_kv_type(ctx, key_id) != GGUF_TYPE_ARRAY) {
        return false;
    }
    const size_t n = gguf_get_arr_n(ctx, key_id);
    const void* data = gguf_get_arr_data(ctx, key_id);
    out.resize(n);
    if (n == 0) {
        return true;
    }
    switch (gguf_get_arr_type(ctx, key_id)) {
        case GGUF_TYPE_UINT32:
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<const uint32_t*>(data)[i];
            return true;
        case GGUF_TYPE_INT32:
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<const int32_t*>(data)[i];
            return true;
        case GGUF_TYPE_UINT64:
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(static_cast<const uint64_t*>(data)[i]);
            return true;
        case GGUF_TYPE_INT64:
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<const int64_t*>(data)[i];
            return true;
        default:
            return false;
    }
}

} // namespace

FileHandle open_binary_file(const std::filesystem::path& path, const char* mode) {
#ifdef _WIN32
    std::wstring wmode;
    for (const char* p = mode; *p; ++p) {
        wmode.push_back(static_cast<wchar_t>(*p));
    }
    return FileHandle(_wfopen(path.c_str(), wmode.c_str()));
#else
    return FileHandle(std::fopen(path.c_str(), mode));
#endif
}

int seek_file(std::FILE* fp, uint64_t offset) {
#ifdef _WIN32
    return _fseeki64(fp, static_cast<__int64>(offset), SEEK_SET);
#else
    return fseeko(fp, static_cast<off_t>(offset), SEEK_SET);
#endif
}

int runtime_n_dims(const ggml_tensor* t) {
    int n_dims = GGML_MAX_DIMS;
    while (n_dims > 1 && t->ne[n_dims - 1] == 1) {
        --n_dims;
    }
    return n_dims;
}

void permute_axes_0_1_f32(
    const float* src,
    float* dst,
    int64_t ne0,
    int64_t ne1,
    int64_t ne2,
    int64_t ne3
) {
    const int64_t slice01 = ne0 * ne1;
    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            const float* src_plane = src + (i3 * ne2 + i2) * slice01;
            float* dst_plane = dst + (i3 * ne2 + i2) * slice01;
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    dst_plane[i1 + i0 * ne1] = src_plane[i0 + i1 * ne0];
                }
            }
        }
    }
}

void read_existing_nn_metadata(
    const gguf_context* ctx,
    std::map<std::string, std::vector<int32_t>>& layouts,
    std::map<std::string, std::vector<int64_t>>& logical_shapes
) {
    const int64_t l_names = gguf_find_key(ctx, "nn.storage_layout.names");
    const int64_t l_offsets = gguf_find_key(ctx, "nn.storage_layout.offsets");
    const int64_t l_axes = gguf_find_key(ctx, "nn.storage_layout.axes");
    if (l_names >= 0 && l_offsets >= 0 && l_axes >= 0 &&
        gguf_get_kv_type(ctx, l_names) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(ctx, l_names) == GGUF_TYPE_STRING) {
        std::vector<int64_t> offsets, axes;
        if (read_integer_array(ctx, l_offsets, offsets) && read_integer_array(ctx, l_axes, axes)) {
            const size_t count = gguf_get_arr_n(ctx, l_names);
            if (offsets.size() == count + 1) {
                for (size_t i = 0; i < count; ++i) {
                    const char* name = gguf_get_arr_str(ctx, l_names, i);
                    std::vector<int32_t> perm;
                    for (int64_t j = offsets[i]; j < offsets[i + 1]; ++j) {
                        perm.push_back(static_cast<int32_t>(axes[static_cast<size_t>(j)]));
                    }
                    layouts.emplace(name, std::move(perm));
                }
            }
        }
    }

    const int64_t s_names = gguf_find_key(ctx, "nn.logical_shape.names");
    const int64_t s_offsets = gguf_find_key(ctx, "nn.logical_shape.offsets");
    const int64_t s_dims = gguf_find_key(ctx, "nn.logical_shape.dimensions");
    if (s_names >= 0 && s_offsets >= 0 && s_dims >= 0 &&
        gguf_get_kv_type(ctx, s_names) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(ctx, s_names) == GGUF_TYPE_STRING) {
        std::vector<int64_t> offsets, dims;
        if (read_integer_array(ctx, s_offsets, offsets) && read_integer_array(ctx, s_dims, dims)) {
            const size_t count = gguf_get_arr_n(ctx, s_names);
            if (offsets.size() == count + 1) {
                for (size_t i = 0; i < count; ++i) {
                    const char* name = gguf_get_arr_str(ctx, s_names, i);
                    std::vector<int64_t> shape;
                    for (int64_t j = offsets[i]; j < offsets[i + 1]; ++j) {
                        shape.push_back(dims[static_cast<size_t>(j)]);
                    }
                    logical_shapes.emplace(name, std::move(shape));
                }
            }
        }
    }
}

void write_nn_metadata(
    gguf_context* ctx,
    const std::map<std::string, std::vector<int32_t>>& layouts,
    const std::map<std::string, std::vector<int64_t>>& logical_shapes
) {
    gguf_remove_key(ctx, "nn.storage_layout.names");
    gguf_remove_key(ctx, "nn.storage_layout.offsets");
    gguf_remove_key(ctx, "nn.storage_layout.axes");
    if (!layouts.empty()) {
        std::vector<const char*> names;
        std::vector<int32_t> offsets{0};
        std::vector<int32_t> axes;
        for (const auto& [name, perm] : layouts) {
            names.push_back(name.c_str());
            axes.insert(axes.end(), perm.begin(), perm.end());
            offsets.push_back(static_cast<int32_t>(axes.size()));
        }
        gguf_set_arr_str(ctx, "nn.storage_layout.names", names.data(), names.size());
        gguf_set_arr_data(ctx, "nn.storage_layout.offsets", GGUF_TYPE_INT32, offsets.data(), offsets.size());
        gguf_set_arr_data(ctx, "nn.storage_layout.axes", GGUF_TYPE_INT32, axes.data(), axes.size());
    }

    gguf_remove_key(ctx, "nn.logical_shape.names");
    gguf_remove_key(ctx, "nn.logical_shape.offsets");
    gguf_remove_key(ctx, "nn.logical_shape.dimensions");
    if (!logical_shapes.empty()) {
        std::vector<const char*> names;
        std::vector<int32_t> offsets{0};
        std::vector<int64_t> dims;
        for (const auto& [name, shape] : logical_shapes) {
            names.push_back(name.c_str());
            dims.insert(dims.end(), shape.begin(), shape.end());
            offsets.push_back(static_cast<int32_t>(dims.size()));
        }
        gguf_set_arr_str(ctx, "nn.logical_shape.names", names.data(), names.size());
        gguf_set_arr_data(ctx, "nn.logical_shape.offsets", GGUF_TYPE_INT32, offsets.data(), offsets.size());
        gguf_set_arr_data(ctx, "nn.logical_shape.dimensions", GGUF_TYPE_INT64, dims.data(), dims.size());
    }
}

} // namespace quantize
