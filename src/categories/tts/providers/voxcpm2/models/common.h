#pragma once

#include "nn/nn.h"
#include "nn/functional/attention.h"
#include "ops/ops.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

namespace voxcpm2 {

// MiniCPM4 Grouped-Query Attention with optional LongRoPE (NeoX) and zero projection bias.
struct VoxCPMAttention : public nn::Module {
    nn::Linear q_proj;
    nn::Linear k_proj;
    nn::Linear v_proj;
    nn::Linear o_proj;

    int n_heads = 16;
    int n_kv_heads = 2;
    int head_dim = 128;
    float rope_theta = 10000.0f;
    int orig_max_pos = 32768;
    float rope_attn_factor = 1.0f;
    bool no_rope = false;

    NN_MODULE(q_proj, k_proj, v_proj, o_proj)

    void project_qkv(
        tensor::Context& context,
        const tensor::Tensor& x,              // [S, H] or [B, S, H]
        const tensor::Tensor& pos_tensor,     // [S] I32 or empty
        const tensor::Tensor& freq_factors,   // [head_dim/2] F32 or empty
        tensor::Tensor& out_q,
        tensor::Tensor& out_k,
        tensor::Tensor& out_v
    ) {
        const bool is_2d = (x.ndim() <= 2);
        const int64_t B = is_2d ? 1 : x.size(0);
        const int64_t S = is_2d ? x.size(0) : x.size(1);

        tensor::Tensor q = q_proj.forward(context, x);
        tensor::Tensor k = k_proj.forward(context, x);
        tensor::Tensor v = v_proj.forward(context, x);

        if (is_2d) {
            q = q.reshape({S, n_heads, head_dim});
            k = k.reshape({S, n_kv_heads, head_dim});
            v = v.reshape({S, n_kv_heads, head_dim});
        } else {
            q = q.reshape({B, S, n_heads, head_dim});
            k = k.reshape({B, S, n_kv_heads, head_dim});
            v = v.reshape({B, S, n_kv_heads, head_dim});
        }

        if (!no_rope && pos_tensor.defined()) {
            ggml_context* ctx = context.native_handle();
            ggml_tensor* pos_raw = pos_tensor.as_ggml_1d();
            ggml_tensor* ff_raw = freq_factors.defined() ? freq_factors.as_ggml_1d() : nullptr;
            ggml_tensor* q_raw = is_2d ? q.as_ggml_3d() : q.as_ggml_4d();
            ggml_tensor* k_raw = is_2d ? k.as_ggml_3d() : k.as_ggml_4d();

            ggml_tensor* q_rope = ggml_rope_ext(
                ctx, q_raw, pos_raw, ff_raw, head_dim, GGML_ROPE_TYPE_NEOX,
                orig_max_pos, rope_theta, 1.0f, 0.0f, rope_attn_factor, 32.0f, 1.0f);
            ggml_tensor* k_rope = ggml_rope_ext(
                ctx, k_raw, pos_raw, ff_raw, head_dim, GGML_ROPE_TYPE_NEOX,
                orig_max_pos, rope_theta, 1.0f, 0.0f, rope_attn_factor, 32.0f, 1.0f);
            q = tensor::Tensor::from_ggml(context, q_rope, q.shape());
            k = tensor::Tensor::from_ggml(context, k_rope, k.shape());
        }

        if (is_2d) {
            out_q = q.permute({1, 0, 2}).contiguous();
            out_k = k.permute({1, 0, 2}).contiguous();
            out_v = v.permute({1, 0, 2}).contiguous();
        } else {
            out_q = q.permute({0, 2, 1, 3}).contiguous();
            out_k = k.permute({0, 2, 1, 3}).contiguous();
            out_v = v.permute({0, 2, 1, 3}).contiguous();
        }
    }

    tensor::Tensor finish_output(
        tensor::Context& context,
        const tensor::Tensor& attn_out,
        int64_t S,
        int64_t B,
        bool is_2d
    ) {
        const int64_t proj_in = static_cast<int64_t>(n_heads) * head_dim;
        tensor::Tensor merged;
        if (is_2d && B == 1) {
            merged = attn_out.permute({1, 0, 2}).contiguous().reshape({S, proj_in});
        } else {
            merged = attn_out.permute({0, 2, 1, 3}).contiguous().reshape({B, S, proj_in});
        }
        return o_proj.forward(context, merged);
    }

    // Batched non-causal (kv_cache == nullptr, B >= 1) or causal KV-filling prefill (kv_cache != nullptr, B == 1).
    tensor::Tensor forward_full(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& freq_factors,
        const tensor::Tensor& mask,
        nn::KVCache* kv_cache,
        int layer_idx
    ) {
        tensor::Context::BackendGuard guard = enter_backend(context);
        const bool is_2d = (x.ndim() <= 2);
        const int64_t B = is_2d ? 1 : x.size(0);
        const int64_t S = is_2d ? x.size(0) : x.size(1);
        tensor::Tensor q;
        tensor::Tensor k;
        tensor::Tensor v;
        project_qkv(context, x, pos_tensor, freq_factors, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const tensor::Tensor attn_out = kv_cache
            ? kv_cache->prefill_attention(context, layer_idx, q, k, v, scale, mask)
            : nn::functional::attention(context, q, k, v, mask, nullptr, scale, -1);
        return finish_output(context, attn_out, S, B, is_2d);
    }

    tensor::Tensor forward_decode(
        tensor::Context& context,
        const tensor::Tensor& x,
        nn::KVCache& kv_cache,
        int layer_idx,
        const tensor::Tensor& position_tensor,
        const tensor::Tensor& valid_length_tensor,
        const tensor::Tensor& freq_factors,
        const tensor::Tensor& mask = {}
    ) {
        const bool is_2d = (x.ndim() <= 2);
        const int64_t B = is_2d ? 1 : x.size(0);
        const int64_t S = is_2d ? x.size(0) : x.size(1);
        tensor::Tensor q;
        tensor::Tensor k;
        tensor::Tensor v;
        project_qkv(context, x, position_tensor, freq_factors, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const tensor::Tensor attn_out = kv_cache.decode_attention(
            context, layer_idx, q, k, v, position_tensor, valid_length_tensor, scale, mask);
        return finish_output(context, attn_out, S, B, is_2d);
    }
};

struct VoxCPMDecoderLayer : public nn::Module {
    nn::RMSNorm input_layernorm;
    VoxCPMAttention self_attn;
    nn::RMSNorm post_attention_layernorm;
    nn::SwiGLU mlp;

    bool use_mup = false;
    float mup_residual_scale = 1.0f;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("in_norm", self.input_layernorm);
        fn("self_attn", self.self_attn);
        fn("post_norm", self.post_attention_layernorm);
        fn("mlp", self.mlp);
    }

    tensor::Tensor forward_full(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& freq_factors,
        const tensor::Tensor& mask,
        nn::KVCache* kv_cache,
        int layer_idx
    ) {
        tensor::Tensor h = input_layernorm.forward(context, x);
        h = self_attn.forward_full(context, h, pos_tensor, freq_factors, mask, kv_cache, layer_idx);
        if (use_mup && mup_residual_scale != 1.0f) {
            h = h * mup_residual_scale;
        }
        const tensor::Tensor residual = x + h;

        h = post_attention_layernorm.forward(context, residual);
        h = mlp.forward(context, h);
        if (use_mup && mup_residual_scale != 1.0f) {
            h = h * mup_residual_scale;
        }
        return residual + h;
    }

    tensor::Tensor forward_decode(
        tensor::Context& context,
        const tensor::Tensor& x,
        nn::KVCache& kv_cache,
        int layer_idx,
        const tensor::Tensor& position_tensor,
        const tensor::Tensor& valid_length_tensor,
        const tensor::Tensor& freq_factors,
        const tensor::Tensor& mask = {}
    ) {
        tensor::Tensor h = input_layernorm.forward(context, x);
        h = self_attn.forward_decode(
            context, h, kv_cache, layer_idx, position_tensor, valid_length_tensor,
            freq_factors, mask);
        if (use_mup && mup_residual_scale != 1.0f) {
            h = h * mup_residual_scale;
        }
        const tensor::Tensor residual = x + h;

        h = post_attention_layernorm.forward(context, residual);
        h = mlp.forward(context, h);
        if (use_mup && mup_residual_scale != 1.0f) {
            h = h * mup_residual_scale;
        }
        return residual + h;
    }
};

struct VoxCPMOptionalEmbedding : public nn::Module {
    nn::Parameter weight = nn::Parameter::optional(
        std::nullopt, nn::Parameter::Usage::embedding_weight);

    NN_MODULE(weight)
};

struct MiniCPMBackbone : public nn::Module {
    std::optional<VoxCPMOptionalEmbedding> embed_tokens;
    std::vector<VoxCPMDecoderLayer> layers;
    nn::RMSNorm norm;

    NN_MODULE(embed_tokens, layers, norm)

    void configure_backbone(
        int num_layers,
        int hidden_size,
        int num_heads,
        int num_kv_heads,
        int head_dim,
        float rms_eps,
        float rope_theta,
        int orig_max_pos,
        float rope_attn_factor,
        bool no_rope,
        bool has_embed_tokens,
        bool use_mup,
        float scale_depth
    ) {
        if (has_embed_tokens) {
            if (!embed_tokens) embed_tokens.emplace();
        } else {
            embed_tokens.reset();
        }
        norm.eps = rms_eps;

        const float mup_scale = (use_mup && num_layers > 0)
            ? (scale_depth / std::sqrt(static_cast<float>(num_layers)))
            : 1.0f;

        layers.resize(static_cast<size_t>(std::max(0, num_layers)));
        for (size_t i = 0; i < layers.size(); ++i) {
            VoxCPMDecoderLayer& layer = layers[i];
            layer.input_layernorm.eps = rms_eps;
            layer.post_attention_layernorm.eps = rms_eps;
            layer.self_attn.n_heads = num_heads;
            layer.self_attn.n_kv_heads = num_kv_heads;
            layer.self_attn.head_dim = head_dim;
            layer.self_attn.rope_theta = rope_theta;
            layer.self_attn.orig_max_pos = orig_max_pos;
            layer.self_attn.rope_attn_factor = rope_attn_factor;
            layer.self_attn.no_rope = no_rope;
            layer.use_mup = use_mup;
            layer.mup_residual_scale = mup_scale;
        }
        (void)hidden_size;
    }

    tensor::Tensor forward_full(
        tensor::Context& context,
        const tensor::Tensor& inputs_embeds,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& freq_factors,
        const tensor::Tensor& mask,
        nn::KVCache* kv_cache
    ) {
        tensor::Tensor h = inputs_embeds;
        for (size_t i = 0; i < layers.size(); ++i) {
            h = layers[i].forward_full(
                context, h, pos_tensor, freq_factors, mask, kv_cache, static_cast<int>(i));
        }
        return norm.forward(context, h);
    }

    tensor::Tensor forward_decode(
        tensor::Context& context,
        const tensor::Tensor& inputs_embeds,
        nn::KVCache& kv_cache,
        const tensor::Tensor& position_tensor,
        const tensor::Tensor& valid_length_tensor,
        const tensor::Tensor& freq_factors,
        const tensor::Tensor& mask = {}
    ) {
        tensor::Tensor h = inputs_embeds;
        for (size_t i = 0; i < layers.size(); ++i) {
            h = layers[i].forward_decode(
                context, h, kv_cache, static_cast<int>(i), position_tensor, valid_length_tensor,
                freq_factors, mask);
        }
        return norm.forward(context, h);
    }
};

} // namespace voxcpm2
