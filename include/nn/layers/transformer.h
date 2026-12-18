#pragma once

#include "nn/cache/kv_cache.h"
#include "nn/core/module.h"
#include "nn/layers/attention.h"
#include "nn/layers/feedforward.h"
#include "nn/layers/normalization.h"
#include "tensor/tensor.h"

#include <optional>
#include <vector>

namespace nn {

class TransformerEncoderLayer : public Module {
public:
    MultiHeadAttention self_attn;
    FeedForward ffn;
    LayerNorm norm1;
    LayerNorm norm2;
    bool pre_ln = false;

    TransformerEncoderLayer() = default;
    TransformerEncoderLayer(
        int heads, int dimension, ActivationType activation,
        float epsilon = 1e-5f, bool use_pre_ln = false)
        : pre_ln(use_pre_ln) {
        self_attn.n_heads = heads;
        self_attn.head_dim = dimension;
        ffn.act_type = activation;
        norm1.eps = epsilon;
        norm2.eps = epsilon;
    }

    NN_MODULE(self_attn, ffn, norm1, norm2)

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& input,
        const tensor::Tensor& mask = {});
};

class DiTBlock : public Module {
public:
    AdaLayerNormZero attn_norm;
    MultiHeadAttention attn;
    FeedForward ff;
    std::optional<LayerNorm> cross_norm;
    std::optional<MultiHeadAttention> cross_attn;
    std::optional<SwiGLU> ff_swiglu;
    float ff_norm_eps = 1e-5f;

    void enable_cross_attn(int heads, int dim, int kv_heads = 0, float norm_eps = 1e-5f);
    void enable_swiglu();

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("attn_norm", self.attn_norm);
        fn("attn", self.attn);
        if (self.ff_swiglu.has_value()) {
            fn("ff_swiglu", self.ff_swiglu);
        } else {
            fn("ff", self.ff);
        }
        if (self.cross_norm.has_value()) {
            fn("cross_norm", self.cross_norm);
        }
        if (self.cross_attn.has_value()) {
            fn("cross_attn", self.cross_attn);
        }
    }

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& input,
        const tensor::Tensor& timestep,
        const tensor::Tensor& mask = {},
        const tensor::Tensor& position = {},
        const tensor::Tensor& kv_context = {},
        const tensor::Tensor& cross_mask = {});
};

class TransformerDecoderLayer : public Module {
public:
    KVHeadAttention self_attn;
    LayerNorm ln1;
    LayerNorm ln2;
    FeedForward ffn;

    NN_MODULE(self_attn, ln1, ln2, ffn)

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
};

class TransformerEncoder : public Module {
public:
    std::vector<TransformerEncoderLayer> layers;

    TransformerEncoder() = default;
    TransformerEncoder(
        int count, int heads, int dimension, ActivationType activation,
        float epsilon = 1e-5f, bool pre_ln = false) {
        layers.reserve(static_cast<size_t>(count));
        for (int index = 0; index < count; ++index) {
            layers.emplace_back(heads, dimension, activation, epsilon, pre_ln);
        }
    }

    NN_MODULE(layers)

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& input,
        const tensor::Tensor& mask = {});
};

class TransformerDecoder : public Module {
public:
    std::vector<TransformerDecoderLayer> layers;

    TransformerDecoder() = default;
    TransformerDecoder(
        int count, int heads, int dimension, ActivationType activation,
        float epsilon = 1e-5f) {
        reset(count, heads, dimension, activation, epsilon);
    }

    void reset(
        int count, int heads, int dimension, ActivationType activation,
        float epsilon = 1e-5f) {
        layers.clear();
        layers.reserve(static_cast<size_t>(count));
        for (int index = 0; index < count; ++index) {
            TransformerDecoderLayer& layer = layers.emplace_back();
            layer.self_attn.n_heads = heads;
            layer.self_attn.head_dim = dimension;
            layer.self_attn.layer_idx = index;
            layer.ln1.eps = epsilon;
            layer.ln2.eps = epsilon;
            layer.ffn.act_type = activation;
        }
    }

    NN_MODULE(layers)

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
};

} // namespace nn
