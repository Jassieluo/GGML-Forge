#pragma once

#include "nn/core/context.h"
#include "nn/layers/linear.h"
#include "nn/layers/normalization.h"

namespace nn {

class KVCache;

class MultiHeadAttention : public Module<MultiHeadAttention> {
public:
    enum class RoPEMode {
        AllHeads,
        FirstHeadOnly,
    };

    Linear& q_proj = submodule<Linear>("q_proj");
    Linear& k_proj = submodule<Linear>("k_proj");
    Linear& v_proj = submodule<Linear>("v_proj");
    Linear& out_proj = submodule<Linear>("out_proj");
    RMSNorm* q_norm = nullptr;
    RMSNorm* k_norm = nullptr;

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

    ggml_tensor* forward(
        Context& context,
        ggml_tensor* input,
        ggml_tensor* mask = nullptr,
        ggml_tensor* position = nullptr);

    ggml_tensor* forward_cross(
        Context& context,
        ggml_tensor* query_input,
        ggml_tensor* kv_input,
        ggml_tensor* mask = nullptr,
        ggml_tensor* q_position = nullptr,
        ggml_tensor* k_position = nullptr);
};

class KVHeadAttention : public Module<KVHeadAttention> {
public:
    enum class PackedMode { None, QK, QKV };

    Linear& q_proj = submodule<Linear>("q_proj");
    Linear& k_proj = submodule<Linear>("k_proj");
    Linear& v_proj = submodule<Linear>("v_proj");
    Linear& out_proj = submodule<Linear>("out_proj");
    int n_heads = 1;
    int head_dim = 64;
    int layer_idx = 0;

    KVHeadAttention() = default;
    ~KVHeadAttention();

    bool pack_projections(ggml_backend_t backend);
    void reset_packed_projections();

    ggml_tensor* prefill(
        Context& context,
        ggml_tensor* input,
        KVCache& cache,
        ggml_tensor* mask = nullptr);

    ggml_tensor* decode(
        Context& context,
        ggml_tensor* input,
        KVCache& cache,
        ggml_tensor* position,
        ggml_tensor* valid_length);

private:
    PackedMode packed_mode_ = PackedMode::None;
    ggml_backend_t packed_backend_ = nullptr;
    ggml_context* packed_ctx_ = nullptr;
    ggml_backend_buffer_t packed_buffer_ = nullptr;
    ggml_tensor* packed_weight_ = nullptr;
    ggml_tensor* packed_bias_ = nullptr;
};

} // namespace nn
