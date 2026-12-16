#pragma once

#include "nn/core/context.h"
#include "nn/layers/linear.h"

namespace nn {

class KVCache;

class MultiHeadAttention : public Module<MultiHeadAttention> {
public:
    Linear& q_proj = submodule<Linear>("q_proj");
    Linear& k_proj = submodule<Linear>("k_proj");
    Linear& v_proj = submodule<Linear>("v_proj");
    Linear& out_proj = submodule<Linear>("out_proj");
    int n_heads = 1;
    int head_dim = 64;

    MultiHeadAttention() = default;
    MultiHeadAttention(int heads, int dimension) : n_heads(heads), head_dim(dimension) {}

    ggml_tensor* forward(
        Context& context,
        ggml_tensor* input,
        ggml_tensor* mask,
        ggml_backend_t backend = nullptr,
        ggml_tensor* position = nullptr);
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
        ggml_tensor* mask = nullptr,
        ggml_backend_t backend = nullptr);

    ggml_tensor* decode(
        Context& context,
        ggml_tensor* input,
        KVCache& cache,
        ggml_tensor* position,
        ggml_tensor* valid_length,
        ggml_backend_t backend = nullptr);

private:
    PackedMode packed_mode_ = PackedMode::None;
    ggml_backend_t packed_backend_ = nullptr;
    ggml_context* packed_ctx_ = nullptr;
    ggml_backend_buffer_t packed_buffer_ = nullptr;
    ggml_tensor* packed_weight_ = nullptr;
    ggml_tensor* packed_bias_ = nullptr;
};

} // namespace nn
