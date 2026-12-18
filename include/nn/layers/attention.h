#pragma once

#include "nn/cache/kv_cache.h"
#include "nn/core/module.h"
#include "nn/layers/linear.h"
#include "nn/layers/normalization.h"
#include "tensor/tensor.h"

#include <optional>

namespace nn {

class MultiHeadAttention : public Module {
public:
    enum class RoPEMode {
        AllHeads,
        FirstHeadOnly,
    };

    Linear q_proj;
    Linear k_proj;
    Linear v_proj;
    Linear out_proj;
    std::optional<RMSNorm> q_norm;
    std::optional<RMSNorm> k_norm;

    int n_heads = 1;
    int n_kv_heads = 0; // 0 => equal to n_heads (standard MHA); >0 enables GQA when n_heads % n_kv_heads == 0
    int head_dim = 64;

    RoPEMode rope_mode = RoPEMode::AllHeads;
    int rope_type = GGML_ROPE_TYPE_NORMAL;
    float rope_freq_base = 10000.0f;
    int rope_n_ctx = 32768;
    int rope_dims = 0; // 0 => head_dim

    MultiHeadAttention() = default;
    MultiHeadAttention(int heads, int dimension, int kv_heads = 0)
        : n_heads(heads), n_kv_heads(kv_heads), head_dim(dimension) {}

    void enable_qk_norm(float eps = 1e-6f);

    NN_MODULE(q_proj, k_proj, v_proj, out_proj, q_norm, k_norm)

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& input,
        const tensor::Tensor& mask = {},
        const tensor::Tensor& position = {});

    tensor::Tensor forward_cross(
        tensor::Context& context,
        const tensor::Tensor& query_input,
        const tensor::Tensor& kv_input,
        const tensor::Tensor& mask = {},
        const tensor::Tensor& q_position = {},
        const tensor::Tensor& k_position = {});
};

class KVHeadAttention : public Module {
public:
    enum class PackedMode { None, QK, QKV };

    Linear q_proj;
    Linear k_proj;
    Linear v_proj;
    Linear out_proj;
    int n_heads = 1;
    int head_dim = 64;
    int layer_idx = 0;

    KVHeadAttention() = default;
    ~KVHeadAttention();
    KVHeadAttention(const KVHeadAttention&) = delete;
    KVHeadAttention& operator=(const KVHeadAttention&) = delete;
    KVHeadAttention(KVHeadAttention&& other) noexcept;
    KVHeadAttention& operator=(KVHeadAttention&& other) noexcept;

    NN_MODULE(q_proj, k_proj, v_proj, out_proj)

    bool pack_projections(ggml_backend_t backend);
    void reset_packed_projections();

    tensor::Tensor prefill(
        tensor::Context& context,
        const tensor::Tensor& input,
        KVCache& cache,
        const tensor::Tensor& mask = {});

    tensor::Tensor decode(
        tensor::Context& context,
        const tensor::Tensor& input,
        KVCache& cache,
        const tensor::Tensor& position,
        const tensor::Tensor& valid_length);

private:
    PackedMode packed_mode_ = PackedMode::None;
    ggml_backend_t packed_backend_ = nullptr;
    ggml_context* packed_ctx_ = nullptr;
    ggml_backend_buffer_t packed_buffer_ = nullptr;
    ggml_tensor* packed_weight_ = nullptr;
    ggml_tensor* packed_bias_ = nullptr;
};

} // namespace nn
