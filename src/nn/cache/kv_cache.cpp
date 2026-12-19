#include "nn/cache/kv_cache.h"

#include "ops/builders.h"

#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace nn {

KVCache::KVCache(KVCache&& other) noexcept
    : head_dim(other.head_dim),
      max_len(other.max_len),
      n_heads(other.n_heads),
      n_layers(other.n_layers),
      max_batch(other.max_batch),
      config(other.config),
      backend_(std::exchange(other.backend_, nullptr)),
      k_layers_(std::move(other.k_layers_)),
      v_layers_(std::move(other.v_layers_)),
      kv_ctx_(std::exchange(other.kv_ctx_, nullptr)),
      buffer_(std::exchange(other.buffer_, nullptr)) {}

KVCache& KVCache::operator=(KVCache&& other) noexcept {
    if (this != &other) {
        release();
        head_dim = other.head_dim;
        max_len = other.max_len;
        n_heads = other.n_heads;
        n_layers = other.n_layers;
        max_batch = other.max_batch;
        config = other.config;
        backend_ = std::exchange(other.backend_, nullptr);
        k_layers_ = std::move(other.k_layers_);
        v_layers_ = std::move(other.v_layers_);
        kv_ctx_ = std::exchange(other.kv_ctx_, nullptr);
        buffer_ = std::exchange(other.buffer_, nullptr);
    }
    return *this;
}

void KVCache::release() noexcept {
    if (buffer_) {
        ggml_backend_buffer_free(buffer_);
        buffer_ = nullptr;
    }
    if (kv_ctx_) {
        ggml_free(kv_ctx_);
        kv_ctx_ = nullptr;
    }
    backend_ = nullptr;
    k_layers_.clear();
    v_layers_.clear();
}

bool KVCache::allocate(
    ggml_backend_t backend,
    int dimension,
    int capacity,
    int heads,
    int layers,
    KVCacheConfig cache_config,
    int batch_capacity) {
    release();
    head_dim = dimension;
    max_len = capacity;
    n_heads = heads;
    n_layers = layers;
    max_batch = batch_capacity;
    config = cache_config;
    backend_ = backend;

    const auto valid_type = [dimension](ggml_type type) {
        return (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 ||
                type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0) &&
               dimension > 0 && dimension % ggml_blck_size(type) == 0;
    };
    if (!backend || capacity <= 0 || heads <= 0 || layers <= 0 || batch_capacity <= 0 ||
        !valid_type(config.key_type) || !valid_type(config.value_type)) {
        release();
        return false;
    }

    const size_t ctx_size =
        ggml_tensor_overhead() * (2 * static_cast<size_t>(layers) + 4) + 64 * 1024;
    kv_ctx_ = ggml_init({ctx_size, nullptr, true});
    if (!kv_ctx_) {
        release();
        return false;
    }
    k_layers_.resize(static_cast<size_t>(layers), nullptr);
    v_layers_.resize(static_cast<size_t>(layers), nullptr);
    for (int layer = 0; layer < layers; ++layer) {
        ggml_tensor* k_tensor = ggml_new_tensor_4d(
            kv_ctx_, config.key_type, dimension, capacity, heads, batch_capacity);
        ggml_tensor* v_tensor = ggml_new_tensor_4d(
            kv_ctx_, config.value_type, dimension, capacity, heads, batch_capacity);
        if (!k_tensor || !v_tensor) {
            release();
            return false;
        }
        const std::string suffix = "." + std::to_string(layer);
        ggml_set_name(k_tensor, ("kv_cache.key" + suffix).c_str());
        ggml_set_name(v_tensor, ("kv_cache.value" + suffix).c_str());
        k_layers_[static_cast<size_t>(layer)] = k_tensor;
        v_layers_[static_cast<size_t>(layer)] = v_tensor;
    }

    buffer_ = ggml_backend_alloc_ctx_tensors(kv_ctx_, backend);
    if (!buffer_) {
        release();
        return false;
    }
    return true;
}

tensor::Tensor KVCache::prefill_attention(
    int layer,
    const tensor::Tensor& query,
    const tensor::Tensor& new_key,
    const tensor::Tensor& new_value,
    float scale,
    const tensor::Tensor& mask) {
    if (!query.defined() || !new_key.defined() || !new_value.defined()) {
        throw std::invalid_argument("KVCache prefill tensors cannot be empty");
    }
    tensor::Context& context = tensor::require_same_context(query, new_key, new_value, mask);
    ggml_backend_t target = backend_ ? backend_ : context.backend();
    if (k_layers_.empty() || v_layers_.empty() || !target) {
        throw std::logic_error("KVCache must be allocated before prefill");
    }
    if (layer < 0 || layer >= n_layers) throw std::out_of_range("KVCache layer is out of range");

    ggml_tensor* q_raw = query.ndim() >= 4 ? query.as_ggml_4d() : query.as_ggml_3d();
    ggml_tensor* k_raw = new_key.ndim() >= 4 ? new_key.as_ggml_4d() : new_key.as_ggml_3d();
    ggml_tensor* v_raw = new_value.ndim() >= 4 ? new_value.as_ggml_4d() : new_value.as_ggml_3d();
    const int64_t length = k_raw->ne[1];
    const int64_t batch = q_raw->ne[3];
    if (length <= 0 || length > max_len || v_raw->ne[1] != length) {
        throw std::invalid_argument("KVCache prefill length is invalid");
    }
    if (batch <= 0 || batch > max_batch || k_raw->ne[3] != batch || v_raw->ne[3] != batch) {
        throw std::invalid_argument("KVCache prefill batch exceeds allocated batch_capacity or mismatches");
    }

    ggml_context* native = context.native_handle();
    ggml_tensor* k_layer = k_layers_[static_cast<size_t>(layer)];
    ggml_tensor* v_layer = v_layers_[static_cast<size_t>(layer)];
    ggml_tensor* full_k = ggml_view_4d(
        native, k_layer, head_dim, max_len, n_heads, batch,
        k_layer->nb[1], k_layer->nb[2], k_layer->nb[3], 0);
    ggml_tensor* full_v = ggml_view_4d(
        native, v_layer, head_dim, max_len, n_heads, batch,
        v_layer->nb[1], v_layer->nb[2], v_layer->nb[3], 0);
    const int32_t start = 0;
    tensor::Tensor pos_tensor = context.constant<int32_t>(
        "kv_cache.prefill.position." + std::to_string(layer), {1},
        std::span<const int32_t>(&start, 1));
    ggml_tensor* update = ggml_ops_kv_cache_update(
        native, full_k, full_v, k_raw, v_raw, pos_tensor.raw(), target);
    if (!update) throw std::runtime_error("backend does not support KV cache update");

    ggml_tensor* layer_k = ggml_view_4d(
        native, k_layer, head_dim, length, n_heads, batch,
        k_layer->nb[1], k_layer->nb[2], k_layer->nb[3], 0);
    ggml_tensor* layer_v = ggml_view_4d(
        native, v_layer, head_dim, length, n_heads, batch,
        v_layer->nb[1], v_layer->nb[2], v_layer->nb[3], 0);
    ggml_tensor* mask_raw = mask.defined() ? mask.as_ggml_nd() : nullptr;
    ggml_tensor* output = ggml_ops_attention(
        native, q_raw, layer_k, layer_v, mask_raw, nullptr, scale, -1, target, nullptr, update);
    if (!output) throw std::runtime_error("backend does not support KV cache prefill attention");

    tensor::Tensor result = tensor::Tensor::from_ggml(context, output, query.shape());
    if (backend_) result = result.pin(backend_);
    return result;
}

tensor::Tensor KVCache::decode_attention(
    int layer,
    const tensor::Tensor& query,
    const tensor::Tensor& new_key,
    const tensor::Tensor& new_value,
    const tensor::Tensor& position,
    const tensor::Tensor& valid_length,
    float scale,
    const tensor::Tensor& mask) {
    if (!query.defined() || !new_key.defined() || !new_value.defined() ||
        !position.defined() || !valid_length.defined()) {
        throw std::invalid_argument("KVCache decode tensors cannot be null");
    }
    tensor::Context& context = tensor::require_same_context(
        query, new_key, new_value, position, valid_length, mask);
    ggml_backend_t target = backend_ ? backend_ : context.backend();
    if (k_layers_.empty() || v_layers_.empty() || !target) {
        throw std::logic_error("KVCache must be allocated before decode");
    }
    if (layer < 0 || layer >= n_layers) throw std::out_of_range("KVCache layer is out of range");

    ggml_tensor* q_raw = query.ndim() >= 4 ? query.as_ggml_4d() : query.as_ggml_3d();
    ggml_tensor* k_raw = new_key.ndim() >= 4 ? new_key.as_ggml_4d() : new_key.as_ggml_3d();
    ggml_tensor* v_raw = new_value.ndim() >= 4 ? new_value.as_ggml_4d() : new_value.as_ggml_3d();
    const int64_t batch = q_raw->ne[3];
    if (batch <= 0 || batch > max_batch || k_raw->ne[3] != batch || v_raw->ne[3] != batch) {
        throw std::invalid_argument("KVCache decode batch exceeds allocated batch_capacity or mismatches");
    }
    ggml_context* native = context.native_handle();
    ggml_tensor* k_layer = k_layers_[static_cast<size_t>(layer)];
    ggml_tensor* v_layer = v_layers_[static_cast<size_t>(layer)];
    ggml_tensor* layer_k = ggml_view_4d(
        native, k_layer, head_dim, max_len, n_heads, batch,
        k_layer->nb[1], k_layer->nb[2], k_layer->nb[3], 0);
    ggml_tensor* layer_v = ggml_view_4d(
        native, v_layer, head_dim, max_len, n_heads, batch,
        v_layer->nb[1], v_layer->nb[2], v_layer->nb[3], 0);
    ggml_tensor* update = ggml_ops_kv_cache_update(
        native, layer_k, layer_v, k_raw, v_raw, position.as_ggml_1d(), target);
    if (!update) throw std::runtime_error("backend does not support KV cache update");

    ggml_tensor* mask_raw = mask.defined() ? mask.as_ggml_nd() : nullptr;
    ggml_tensor* output = ggml_ops_attention(
        native, q_raw, layer_k, layer_v, mask_raw, nullptr, scale, -1, target,
        valid_length.as_ggml_1d(), update);
    if (!output) throw std::runtime_error("backend does not support runtime-length KV attention");

    tensor::Tensor result = tensor::Tensor::from_ggml(context, output, query.shape());
    if (backend_) result = result.pin(backend_);
    return result;
}

} // namespace nn
