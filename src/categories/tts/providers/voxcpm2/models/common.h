#pragma once

#include "nn/nn.h"
#include "ops/ops.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace voxcpm2 {

// MiniCPM4 Grouped-Query Attention with optional LongRoPE (NeoX) and zero projection bias.
struct VoxCPMAttention : public nn::Module<VoxCPMAttention> {
    nn::Linear& q_proj = submodule<nn::Linear>("q_proj");
    nn::Linear& k_proj = submodule<nn::Linear>("k_proj");
    nn::Linear& v_proj = submodule<nn::Linear>("v_proj");
    nn::Linear& o_proj = submodule<nn::Linear>("o_proj");

    int n_heads = 16;
    int n_kv_heads = 2;
    int head_dim = 128;
    float rope_theta = 10000.0f;
    int orig_max_pos = 32768;
    float rope_attn_factor = 1.0f;
    bool no_rope = false;

    void project_qkv(
        nn::Context& context,
        ggml_tensor* x,              // [hidden, S, B] (or [hidden, S])
        ggml_tensor* pos_tensor,     // [S] I32 or nullptr
        ggml_tensor* freq_factors,   // [head_dim/2] F32 or nullptr
        ggml_tensor*& out_q,
        ggml_tensor*& out_k,
        ggml_tensor*& out_v
    ) {
        ggml_context* ctx = context.native_handle();
        const int64_t S = x->ne[1];
        const int64_t B = x->ne[2];

        ggml_tensor* q = q_proj.forward(context, x);
        ggml_tensor* k = k_proj.forward(context, x);
        ggml_tensor* v = v_proj.forward(context, x);

        q = ggml_reshape_4d(ctx, q, head_dim, n_heads, S, B);
        k = ggml_reshape_4d(ctx, k, head_dim, n_kv_heads, S, B);
        v = ggml_reshape_4d(ctx, v, head_dim, n_kv_heads, S, B);

        if (!no_rope && pos_tensor != nullptr) {
            q = ggml_rope_ext(
                ctx, q, pos_tensor, freq_factors, head_dim, GGML_ROPE_TYPE_NEOX,
                orig_max_pos, rope_theta, 1.0f, 0.0f, rope_attn_factor, 32.0f, 1.0f);
            k = ggml_rope_ext(
                ctx, k, pos_tensor, freq_factors, head_dim, GGML_ROPE_TYPE_NEOX,
                orig_max_pos, rope_theta, 1.0f, 0.0f, rope_attn_factor, 32.0f, 1.0f);
        }

        out_q = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3)), head_dim, S, n_heads, B);
        out_k = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3)), head_dim, S, n_kv_heads, B);
        out_v = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3)), head_dim, S, n_kv_heads, B);
    }

    ggml_tensor* finish_output(nn::Context& context, ggml_tensor* attn_out, int64_t S, int64_t B, bool is_2d) {
        ggml_context* ctx = context.native_handle();
        attn_out = ggml_cont(ctx, ggml_permute(ctx, attn_out, 0, 2, 1, 3));
        const int64_t proj_in = static_cast<int64_t>(n_heads) * head_dim;
        if (is_2d && B == 1) {
            attn_out = ggml_reshape_2d(ctx, attn_out, proj_in, S);
        } else {
            attn_out = ggml_reshape_3d(ctx, attn_out, proj_in, S, B);
        }
        return o_proj.forward(context, attn_out);
    }

    // Batched non-causal (kv_cache == nullptr, B >= 1) or causal KV-filling prefill (kv_cache != nullptr, B == 1).
    ggml_tensor* forward_full(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* pos_tensor,
        ggml_tensor* freq_factors,
        ggml_tensor* mask,
        nn::KVCache* kv_cache,
        int layer_idx,
        ggml_backend_t selected_backend = nullptr
    ) {
        ggml_backend_t target = selected_backend ? selected_backend : backend;
        const int64_t S = x->ne[1];
        const int64_t B = x->ne[2];
        const bool is_2d = (ggml_n_dims(x) <= 2);
        ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
        project_qkv(context, x, pos_tensor, freq_factors, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        ggml_tensor* attn_out = kv_cache
            ? kv_cache->prefill_attention(context, layer_idx, q, k, v, scale, mask)
            : ggml_ops_attention(context.native_handle(), q, k, v, mask, nullptr, scale, -1, target);
        return finish_output(context, attn_out, S, B, is_2d);
    }

    ggml_tensor* forward_decode(
        nn::Context& context,
        ggml_tensor* x,
        nn::KVCache& kv_cache,
        int layer_idx,
        ggml_tensor* position_tensor,
        ggml_tensor* valid_length_tensor,
        ggml_tensor* freq_factors,
        ggml_backend_t selected_backend = nullptr,
        ggml_tensor* mask = nullptr
    ) {
        (void)selected_backend;
        const int64_t S = x->ne[1];
        const int64_t B = x->ne[2];
        const bool is_2d = (ggml_n_dims(x) <= 2);
        ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
        project_qkv(context, x, position_tensor, freq_factors, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        ggml_tensor* attn_out = kv_cache.decode_attention(
            context, layer_idx, q, k, v, position_tensor, valid_length_tensor, scale, mask);
        return finish_output(context, attn_out, S, B, is_2d);
    }
};

struct VoxCPMDecoderLayer : public nn::Module<VoxCPMDecoderLayer> {
    nn::RMSNorm& input_layernorm = submodule<nn::RMSNorm>("in_norm");
    VoxCPMAttention& self_attn = submodule<VoxCPMAttention>("self_attn");
    nn::RMSNorm& post_attention_layernorm = submodule<nn::RMSNorm>("post_norm");
    nn::SwiGLU& mlp = submodule<nn::SwiGLU>("mlp");

    bool use_mup = false;
    float mup_residual_scale = 1.0f;

    ggml_tensor* forward_full(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* pos_tensor,
        ggml_tensor* freq_factors,
        ggml_tensor* mask,
        nn::KVCache* kv_cache,
        int layer_idx,
        ggml_backend_t selected_backend = nullptr
    ) {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* h = input_layernorm.forward(context, x);
        h = self_attn.forward_full(
            context, h, pos_tensor, freq_factors, mask, kv_cache, layer_idx, selected_backend);
        if (use_mup && mup_residual_scale != 1.0f) {
            h = ggml_scale(ctx, h, mup_residual_scale);
        }
        x = ggml_add(ctx, x, h);

        h = post_attention_layernorm.forward(context, x);
        h = mlp.forward(context, h);
        if (use_mup && mup_residual_scale != 1.0f) {
            h = ggml_scale(ctx, h, mup_residual_scale);
        }
        return ggml_add(ctx, x, h);
    }

    ggml_tensor* forward_decode(
        nn::Context& context,
        ggml_tensor* x,
        nn::KVCache& kv_cache,
        int layer_idx,
        ggml_tensor* position_tensor,
        ggml_tensor* valid_length_tensor,
        ggml_tensor* freq_factors,
        ggml_backend_t selected_backend = nullptr,
        ggml_tensor* mask = nullptr
    ) {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* h = input_layernorm.forward(context, x);
        h = self_attn.forward_decode(
            context, h, kv_cache, layer_idx, position_tensor, valid_length_tensor,
            freq_factors, selected_backend, mask);
        if (use_mup && mup_residual_scale != 1.0f) {
            h = ggml_scale(ctx, h, mup_residual_scale);
        }
        x = ggml_add(ctx, x, h);

        h = post_attention_layernorm.forward(context, x);
        h = mlp.forward(context, h);
        if (use_mup && mup_residual_scale != 1.0f) {
            h = ggml_scale(ctx, h, mup_residual_scale);
        }
        return ggml_add(ctx, x, h);
    }
};

struct VoxCPMOptionalEmbedding : public nn::Module<VoxCPMOptionalEmbedding> {
    nn::Parameter& weight = parameter("weight", nn::Parameter::optional(
        std::nullopt, nn::Parameter::Usage::embedding_weight));
};

struct MiniCPMBackbone : public nn::Module<MiniCPMBackbone> {
    VoxCPMOptionalEmbedding* embed_tokens = nullptr;
    nn::ModuleList<VoxCPMDecoderLayer>* layers = nullptr;
    nn::RMSNorm* norm = nullptr;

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
        clear_submodules();
        embed_tokens = nullptr;
        if (has_embed_tokens) {
            embed_tokens = &submodule<VoxCPMOptionalEmbedding>("embed_tokens");
        }
        layers = &submodule<nn::ModuleList<VoxCPMDecoderLayer>>("layers");
        norm = &submodule<nn::RMSNorm>("norm", rms_eps);

        const float mup_scale = (use_mup && num_layers > 0)
            ? (scale_depth / std::sqrt(static_cast<float>(num_layers)))
            : 1.0f;

        layers->clear();
        for (int i = 0; i < num_layers; ++i) {
            auto& layer = layers->emplace_back();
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

    ggml_tensor* forward_full(
        nn::Context& context,
        ggml_tensor* inputs_embeds,
        ggml_tensor* pos_tensor,
        ggml_tensor* freq_factors,
        ggml_tensor* mask,
        nn::KVCache* kv_cache,
        ggml_backend_t selected_backend = nullptr
    ) {
        ggml_tensor* h = inputs_embeds;
        for (size_t i = 0; i < layers->size(); ++i) {
            h = (*layers)[i].forward_full(
                context, h, pos_tensor, freq_factors, mask, kv_cache, static_cast<int>(i), selected_backend);
        }
        return norm->forward(context, h);
    }

    ggml_tensor* forward_decode(
        nn::Context& context,
        ggml_tensor* inputs_embeds,
        nn::KVCache& kv_cache,
        ggml_tensor* position_tensor,
        ggml_tensor* valid_length_tensor,
        ggml_tensor* freq_factors,
        ggml_backend_t selected_backend = nullptr,
        ggml_tensor* mask = nullptr
    ) {
        ggml_tensor* h = inputs_embeds;
        for (size_t i = 0; i < layers->size(); ++i) {
            h = (*layers)[i].forward_decode(
                context, h, kv_cache, static_cast<int>(i), position_tensor, valid_length_tensor,
                freq_factors, selected_backend, mask);
        }
        return norm->forward(context, h);
    }
};

} // namespace voxcpm2
