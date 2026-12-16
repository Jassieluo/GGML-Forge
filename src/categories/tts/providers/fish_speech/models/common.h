#pragma once

#include "nn/nn.h"
#include "ops/ops.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace fish_speech {

// Qwen3 / Fish-Speech Attention with optional per-head Q/K RMSNorm (before RoPE)
// and GGML_ROPE_TYPE_NORMAL (interleaved pairs, matching apply_rotary_emb).
struct FishAttention : public nn::Module<FishAttention> {
    nn::Linear* q_proj = &submodule<nn::Linear>("q_proj");
    nn::Linear* k_proj = &submodule<nn::Linear>("k_proj");
    nn::Linear* v_proj = &submodule<nn::Linear>("v_proj");
    nn::Linear* wo = &submodule<nn::Linear>("wo");
    nn::RMSNorm* q_norm = nullptr;
    nn::RMSNorm* k_norm = nullptr;

    int n_heads = 32;
    int n_kv_heads = 8;
    int head_dim = 128;
    float rope_base = 1000000.0f;
    float norm_eps = 1e-6f;
    bool qk_norm = false;

    void configure(
        int heads,
        int kv_heads,
        int hdim,
        float rope_theta,
        float eps,
        bool enable_qk_norm
    ) {
        n_heads = heads;
        n_kv_heads = kv_heads;
        head_dim = hdim;
        rope_base = rope_theta;
        norm_eps = eps;
        qk_norm = enable_qk_norm;

        clear_submodules();
        q_proj = &submodule<nn::Linear>("q_proj");
        k_proj = &submodule<nn::Linear>("k_proj");
        v_proj = &submodule<nn::Linear>("v_proj");
        wo = &submodule<nn::Linear>("wo");
        if (qk_norm) {
            q_norm = &submodule<nn::RMSNorm>("q_norm", eps);
            k_norm = &submodule<nn::RMSNorm>("k_norm", eps);
        } else {
            q_norm = nullptr;
            k_norm = nullptr;
        }
    }

    void project_qkv(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* pos_tensor,
        ggml_tensor*& out_q,
        ggml_tensor*& out_k,
        ggml_tensor*& out_v
    ) {
        ggml_context* ctx = context.native_handle();
        const int64_t S = x->ne[1];
        const int64_t B = x->ne[2];

        ggml_tensor* q = q_proj->forward(context, x);
        ggml_tensor* k = k_proj->forward(context, x);
        ggml_tensor* v = v_proj->forward(context, x);

        q = ggml_reshape_4d(ctx, q, head_dim, n_heads, S, B);
        k = ggml_reshape_4d(ctx, k, head_dim, n_kv_heads, S, B);
        v = ggml_reshape_4d(ctx, v, head_dim, n_kv_heads, S, B);

        if (qk_norm && q_norm && k_norm) {
            q = q_norm->forward(context, q);
            k = k_norm->forward(context, k);
        }

        if (pos_tensor != nullptr) {
            // Interleaved rotary pairs (GGML_ROPE_TYPE_NORMAL = 0)
            q = ggml_rope_ext(
                ctx, q, pos_tensor, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(
                ctx, k, pos_tensor, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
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
        return wo->forward(context, attn_out);
    }

    ggml_tensor* forward_full(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* pos_tensor,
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
        project_qkv(context, x, pos_tensor, q, k, v);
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
        ggml_backend_t selected_backend = nullptr,
        ggml_tensor* mask = nullptr
    ) {
        (void)selected_backend;
        const int64_t S = x->ne[1];
        const int64_t B = x->ne[2];
        const bool is_2d = (ggml_n_dims(x) <= 2);
        ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
        project_qkv(context, x, position_tensor, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        ggml_tensor* attn_out = kv_cache.decode_attention(
            context, layer_idx, q, k, v, position_tensor, valid_length_tensor, scale, mask);
        return finish_output(context, attn_out, S, B, is_2d);
    }
};

struct FishTransformerBlock : public nn::Module<FishTransformerBlock> {
    nn::RMSNorm* attention_norm = &submodule<nn::RMSNorm>("attention_norm");
    FishAttention* attention = &submodule<FishAttention>("attention");
    nn::RMSNorm* ffn_norm = &submodule<nn::RMSNorm>("ffn_norm");
    nn::SwiGLU* feed_forward = &submodule<nn::SwiGLU>("feed_forward", "w1", "w3", "w2");
    nn::LayerScale* attention_layer_scale = nullptr;
    nn::LayerScale* ffn_layer_scale = nullptr;

    void configure(
        int n_heads,
        int n_kv_heads,
        int head_dim,
        float rope_theta,
        float eps,
        bool qk_norm,
        bool use_layer_scale
    ) {
        clear_submodules();
        attention_norm = &submodule<nn::RMSNorm>("attention_norm", eps);
        attention = &submodule<FishAttention>("attention");
        attention->configure(n_heads, n_kv_heads, head_dim, rope_theta, eps, qk_norm);
        ffn_norm = &submodule<nn::RMSNorm>("ffn_norm", eps);
        feed_forward = &submodule<nn::SwiGLU>("feed_forward", "w1", "w3", "w2");
        if (use_layer_scale) {
            attention_layer_scale = &submodule<nn::LayerScale>("attn_ls");
            ffn_layer_scale = &submodule<nn::LayerScale>("ffn_ls");
        } else {
            attention_layer_scale = nullptr;
            ffn_layer_scale = nullptr;
        }
    }

    ggml_tensor* forward_full(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* pos_tensor,
        ggml_tensor* mask,
        nn::KVCache* kv_cache,
        int layer_idx,
        ggml_backend_t selected_backend = nullptr
    ) {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* h = attention->forward_full(
            context, attention_norm->forward(context, x), pos_tensor, mask, kv_cache, layer_idx, selected_backend);
        if (attention_layer_scale) h = attention_layer_scale->forward(context, h);
        x = ggml_add(ctx, x, h);

        ggml_tensor* f = feed_forward->forward(context, ffn_norm->forward(context, x));
        if (ffn_layer_scale) f = ffn_layer_scale->forward(context, f);
        return ggml_add(ctx, x, f);
    }

    ggml_tensor* forward_decode(
        nn::Context& context,
        ggml_tensor* x,
        nn::KVCache& kv_cache,
        int layer_idx,
        ggml_tensor* position_tensor,
        ggml_tensor* valid_length_tensor,
        ggml_backend_t selected_backend = nullptr,
        ggml_tensor* mask = nullptr
    ) {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* h = attention->forward_decode(
            context, attention_norm->forward(context, x), kv_cache, layer_idx,
            position_tensor, valid_length_tensor, selected_backend, mask);
        if (attention_layer_scale) h = attention_layer_scale->forward(context, h);
        x = ggml_add(ctx, x, h);

        ggml_tensor* f = feed_forward->forward(context, ffn_norm->forward(context, x));
        if (ffn_layer_scale) f = ffn_layer_scale->forward(context, f);
        return ggml_add(ctx, x, f);
    }
};

} // namespace fish_speech
