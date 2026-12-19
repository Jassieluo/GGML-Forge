#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <vector>

namespace nn {

struct KVCacheConfig {
    ggml_type key_type = GGML_TYPE_F16;
    ggml_type value_type = GGML_TYPE_F16;
};

class KVCache {
public:
    int head_dim = 0;
    int max_len = 512;
    int n_heads = 0;
    int n_layers = 0;
    int max_batch = 1;
    KVCacheConfig config;

    KVCache() = default;
    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;

    KVCache(KVCache&& other) noexcept;
    KVCache& operator=(KVCache&& other) noexcept;
    ~KVCache() { release(); }

    ggml_backend_t backend() const noexcept { return backend_; }

    bool allocate(
        ggml_backend_t backend,
        int dimension,
        int capacity,
        int heads,
        int layers,
        KVCacheConfig cache_config = {},
        int batch_capacity = 1);

    tensor::Tensor decode_attention(
        int layer,
        const tensor::Tensor& query,
        const tensor::Tensor& new_key,
        const tensor::Tensor& new_value,
        const tensor::Tensor& position,
        const tensor::Tensor& valid_length,
        float scale,
        const tensor::Tensor& mask = {});

    tensor::Tensor prefill_attention(
        int layer,
        const tensor::Tensor& query,
        const tensor::Tensor& new_key,
        const tensor::Tensor& new_value,
        float scale,
        const tensor::Tensor& mask = {});

private:
    ggml_backend_t backend_ = nullptr;
    std::vector<ggml_tensor*> k_layers_;
    std::vector<ggml_tensor*> v_layers_;
    ggml_context* kv_ctx_ = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;

    void release() noexcept;
};

} // namespace nn
