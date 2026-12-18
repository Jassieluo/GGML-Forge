#include "nn/functional/attention.h"

#include "ops/builders.h"

#include <cstring>
#include <stdexcept>

namespace nn::functional {
namespace detail {

ggml_tensor* attention(
    ggml_context* ctx, ggml_tensor* query, ggml_tensor* key, ggml_tensor* value,
    ggml_tensor* mask, ggml_tensor* weights, float scale, int sliding_window,
    ggml_backend_t backend) {
    return ggml_ops_attention(
        ctx, query, key, value, mask, weights, scale, sliding_window, backend);
}

ggml_tensor* relative_position_keys(
    ggml_context* ctx, ggml_tensor* query, ggml_tensor* embedding,
    float scale, int window, ggml_backend_t backend) {
    return ggml_ops_relative_pe_keys(ctx, query, embedding, scale, window, backend);
}

ggml_tensor* relative_position_values(
    ggml_context* ctx, ggml_tensor* weights, ggml_tensor* embedding,
    ggml_tensor* attention_output, int window, ggml_backend_t backend) {
    return ggml_ops_relative_pe_values(
        ctx, weights, embedding, attention_output, window, backend);
}

} // namespace detail

tensor::Tensor attention(
    const tensor::Tensor& q,
    const tensor::Tensor& k,
    const tensor::Tensor& v,
    const tensor::Tensor& mask,
    ggml_tensor* weights,
    float scale,
    int sliding_window) {
    if (!q.defined() || !k.defined() || !v.defined()) {
        throw std::invalid_argument("nn::F::attention: q, k, v must not be empty");
    }
    tensor::Context& ctx = tensor::require_same_context(q, k, v, mask);
    ggml_tensor* out = detail::attention(
        ctx.native_handle(),
        q.as_ggml_nd(),
        k.as_ggml_nd(),
        v.as_ggml_nd(),
        mask.defined() ? mask.as_ggml_nd() : nullptr,
        weights,
        scale,
        sliding_window,
        ctx.backend());
    if (!out) throw std::runtime_error("nn::F::attention returned nullptr");
    tensor::Shape out_shape = q.shape();
    out_shape.back() = out->ne[0];
    return tensor::Tensor::from_ggml(ctx, out, std::move(out_shape));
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
