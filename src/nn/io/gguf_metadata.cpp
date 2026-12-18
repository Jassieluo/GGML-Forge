#include "nn/io/gguf_metadata.h"

#include "gguf.h"

#include <algorithm>

namespace nn::io {

bool read_u32(const gguf_context* gctx, const char* key, uint32_t& out) {
    if (!gctx || !key) return false;
    const int64_t idx = gguf_find_key(gctx, key);
    if (idx < 0) return false;
    switch (gguf_get_kv_type(gctx, idx)) {
        case GGUF_TYPE_UINT32: out = gguf_get_val_u32(gctx, idx); return true;
        case GGUF_TYPE_INT32: out = static_cast<uint32_t>(gguf_get_val_i32(gctx, idx)); return true;
        default: return false;
    }
}

bool read_u32(const gguf_context* gctx, const char* key, int& out) {
    uint32_t v = 0;
    if (!read_u32(gctx, key, v)) return false;
    out = static_cast<int>(v);
    return true;
}

bool read_i32(const gguf_context* gctx, const char* key, int32_t& out) {
    if (!gctx || !key) return false;
    const int64_t idx = gguf_find_key(gctx, key);
    if (idx < 0) return false;
    switch (gguf_get_kv_type(gctx, idx)) {
        case GGUF_TYPE_INT32: out = gguf_get_val_i32(gctx, idx); return true;
        case GGUF_TYPE_UINT32: out = static_cast<int32_t>(gguf_get_val_u32(gctx, idx)); return true;
        default: return false;
    }
}

bool read_f32(const gguf_context* gctx, const char* key, float& out) {
    if (!gctx || !key) return false;
    const int64_t idx = gguf_find_key(gctx, key);
    if (idx < 0 || gguf_get_kv_type(gctx, idx) != GGUF_TYPE_FLOAT32) return false;
    out = gguf_get_val_f32(gctx, idx);
    return true;
}

bool read_bool(const gguf_context* gctx, const char* key, bool& out) {
    if (!gctx || !key) return false;
    const int64_t idx = gguf_find_key(gctx, key);
    if (idx < 0 || gguf_get_kv_type(gctx, idx) != GGUF_TYPE_BOOL) return false;
    out = gguf_get_val_bool(gctx, idx);
    return true;
}

bool read_str(const gguf_context* gctx, const char* key, std::string& out) {
    if (!gctx || !key) return false;
    const int64_t idx = gguf_find_key(gctx, key);
    if (idx < 0 || gguf_get_kv_type(gctx, idx) != GGUF_TYPE_STRING) return false;
    const char* s = gguf_get_val_str(gctx, idx);
    if (!s) return false;
    out = s;
    return true;
}

bool read_str_array(const gguf_context* gctx, const char* key, std::vector<std::string>& out) {
    if (!gctx || !key) return false;
    const int64_t idx = gguf_find_key(gctx, key);
    if (idx < 0 || gguf_get_kv_type(gctx, idx) != GGUF_TYPE_ARRAY) return false;
    if (gguf_get_arr_type(gctx, idx) != GGUF_TYPE_STRING) return false;
    const size_t n = gguf_get_arr_n(gctx, idx);
    out.clear();
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const char* s = gguf_get_arr_str(gctx, idx, i);
        out.emplace_back(s ? s : "");
    }
    return true;
}

bool read_i32_array(const gguf_context* gctx, const char* key, std::vector<int32_t>& out) {
    if (!gctx || !key) return false;
    const int64_t idx = gguf_find_key(gctx, key);
    if (idx < 0 || gguf_get_kv_type(gctx, idx) != GGUF_TYPE_ARRAY) return false;
    const gguf_type t = gguf_get_arr_type(gctx, idx);
    const size_t n = gguf_get_arr_n(gctx, idx);
    const void* data = gguf_get_arr_data(gctx, idx);
    if (n > 0 && !data) return false;
    out.resize(n);
    if (t == GGUF_TYPE_INT32) {
        const auto* p = static_cast<const int32_t*>(data);
        std::copy_n(p, n, out.data());
        return true;
    }
    if (t == GGUF_TYPE_UINT32) {
        const auto* p = static_cast<const uint32_t*>(data);
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(p[i]);
        return true;
    }
    out.clear();
    return false;
}

} // namespace nn::io
