#include "nn/functional/attention.h"

#include "ops/ops.h"

#include <cstring>

namespace nn::functional {

ggml_tensor* attention(
    ggml_context* ctx, ggml_tensor* query, ggml_tensor* key, ggml_tensor* value,
    ggml_tensor* mask, ggml_tensor* weights, float scale, int sliding_window,
    ggml_backend_t backend
) {
    return ggml_ops_attention(
        ctx, query, key, value, mask, weights, scale, sliding_window, backend);
}

ggml_tensor* relative_position_keys(
    ggml_context* ctx, ggml_tensor* query, ggml_tensor* embedding,
    float scale, int window, ggml_backend_t backend
) {
    return ggml_ops_relative_pe_keys(ctx, query, embedding, scale, window, backend);
}

ggml_tensor* relative_position_values(
    ggml_context* ctx, ggml_tensor* weights, ggml_tensor* embedding,
    ggml_tensor* attention_output, int window, ggml_backend_t backend
) {
    return ggml_ops_relative_pe_values(
        ctx, weights, embedding, attention_output, window, backend);
}

std::vector<float> causal_mask(int seq_len, int n_heads, int window_size) {
    if (seq_len <= 0 || n_heads <= 0) return {};
    std::vector<float> mask(static_cast<size_t>(seq_len) * seq_len * n_heads, 0.0f);
    for (int r = 0; r < seq_len; ++r) {
        for (int c = 0; c < seq_len; ++c) {
            if (c > r || (window_size > 0 && (r - c) >= window_size)) {
                mask[static_cast<size_t>(r) * seq_len + c] = -1e9f;
            }
        }
    }
    const size_t plane = static_cast<size_t>(seq_len) * seq_len;
    for (int h = 1; h < n_heads; ++h) {
        std::memcpy(
            mask.data() + static_cast<size_t>(h) * plane,
            mask.data(),
            plane * sizeof(float));
    }
    return mask;
}

} // namespace nn::functional
