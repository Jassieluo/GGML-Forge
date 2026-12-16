#include "nn/execution/kv_cache.h"

#include "ops/ops.h"

#include <stdexcept>
#include <string>

namespace nn {

ggml_tensor* KVCache::prefill_attention(
    Context& context,
    int layer,
    ggml_tensor* q,
    ggml_tensor* new_k,
    ggml_tensor* new_v,
    float scale,
    ggml_tensor* mask
) {
    ggml_backend_t target = backend_ ? backend_ : context.backend();
    if (!k || !v || !target) throw std::logic_error("KVCache must be allocated before prefill");
    if (layer < 0 || layer >= n_layers) throw std::out_of_range("KVCache layer is out of range");
    const int64_t length = new_k->ne[1];
    if (length <= 0 || length > max_len || new_v->ne[1] != length) {
        throw std::invalid_argument("KVCache prefill length is invalid");
    }
    ggml_context* native = context.native_handle();
    const size_t k_offset = static_cast<size_t>(layer) * k->nb[3];
    const size_t v_offset = static_cast<size_t>(layer) * v->nb[3];
    // Write through the same kv_cache_update kernel decode uses (ggml_cpy
    // cannot write quantized cache views), then attend with the update node as
    // an explicit dependency so write-before-read is a graph edge — no
    // caller-side graph expansion needed for the cache writes to happen.
    ggml_tensor* full_k = ggml_view_3d(
        native, k, head_dim, max_len, n_heads, k->nb[1], k->nb[2], k_offset);
    ggml_tensor* full_v = ggml_view_3d(
        native, v, head_dim, max_len, n_heads, v->nb[1], v->nb[2], v_offset);
    const int32_t start = 0;
    ggml_tensor* position = context.constant<int32_t>(
        "kv_cache.prefill.position." + std::to_string(layer), {1}, data::copy(&start, 1));
    ggml_tensor* update = ggml_ops_kv_cache_update(
        native, full_k, full_v, new_k, new_v, position, target);
    if (!update) throw std::runtime_error("backend does not support KV cache update");
    ggml_tensor* layer_k = ggml_view_3d(
        native, k, head_dim, length, n_heads, k->nb[1], k->nb[2], k_offset);
    ggml_tensor* layer_v = ggml_view_3d(
        native, v, head_dim, length, n_heads, v->nb[1], v->nb[2], v_offset);
    ggml_tensor* output = ggml_ops_attention(
        native, q, layer_k, layer_v, mask, nullptr, scale, -1, target, nullptr, update);
    if (!output) throw std::runtime_error("backend does not support KV cache prefill attention");
    return output;
}

ggml_tensor* KVCache::decode_attention(
    Context& context,
    int layer,
    ggml_tensor* q,
    ggml_tensor* new_k,
    ggml_tensor* new_v,
    ggml_tensor* position,
    ggml_tensor* valid_length,
    float scale,
    ggml_tensor* mask
) {
    ggml_backend_t target = backend_ ? backend_ : context.backend();
    if (!k || !v || !target) throw std::logic_error("KVCache must be allocated before decode");
    if (layer < 0 || layer >= n_layers) throw std::out_of_range("KVCache layer is out of range");
    if (!q || !new_k || !new_v || !position || !valid_length) {
        throw std::invalid_argument("KVCache decode tensors cannot be null");
    }

    ggml_context* native = context.native_handle();
    const size_t k_offset = static_cast<size_t>(layer) * k->nb[3];
    const size_t v_offset = static_cast<size_t>(layer) * v->nb[3];
    ggml_tensor* layer_k = ggml_view_3d(
        native, k, head_dim, max_len, n_heads, k->nb[1], k->nb[2], k_offset);
    ggml_tensor* layer_v = ggml_view_3d(
        native, v, head_dim, max_len, n_heads, v->nb[1], v->nb[2], v_offset);
    ggml_tensor* update = ggml_ops_kv_cache_update(
        native, layer_k, layer_v, new_k, new_v, position, target);
    if (!update) throw std::runtime_error("backend does not support KV cache update");
    ggml_tensor* output = ggml_ops_attention(
        native, q, layer_k, layer_v, mask, nullptr, scale, -1, target,
        valid_length, update);
    if (!output) throw std::runtime_error("backend does not support runtime-length KV attention");
    return output;
}

} // namespace nn
