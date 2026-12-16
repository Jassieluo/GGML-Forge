#pragma once

#include "nn/nn.h"
#include "ops/ops.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace qwen3_tts {

// Grouped-Query Attention with NeoX RoPE and optional per-head QK-RMSNorm.
struct Qwen3Attention : public nn::Module<Qwen3Attention> {
    nn::Linear& q_proj = submodule<nn::Linear>("q_proj");
    nn::Linear& k_proj = submodule<nn::Linear>("k_proj");
    nn::Linear& v_proj = submodule<nn::Linear>("v_proj");
    nn::Linear& o_proj = submodule<nn::Linear>("o_proj");
    nn::RMSNorm* q_norm = nullptr;
    nn::RMSNorm* k_norm = nullptr;

    int n_heads = 16;
    int n_kv_heads = 8;
    int head_dim = 128;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    int max_position_embeddings = 32768;
    bool has_qk_norm = true;

    Qwen3Attention() = default;

    explicit Qwen3Attention(
        int heads,
        int kv_heads,
        int hdim,
        float norm_eps = 1e-6f,
        float theta = 1000000.0f,
        int max_pos = 32768,
        bool use_qk_norm = true
    ) : n_heads(heads), n_kv_heads(kv_heads), head_dim(hdim),
        rms_norm_eps(norm_eps), rope_theta(theta), max_position_embeddings(max_pos) {
        configure_qk_norm(use_qk_norm);
    }

    void configure_qk_norm(bool use_qk_norm) {
        has_qk_norm = use_qk_norm;
        if (use_qk_norm && !q_norm) {
            q_norm = &submodule<nn::RMSNorm>("q_norm", rms_norm_eps);
            k_norm = &submodule<nn::RMSNorm>("k_norm", rms_norm_eps);
        }
        if (q_norm) q_norm->eps = rms_norm_eps;
        if (k_norm) k_norm->eps = rms_norm_eps;
    }

    // Project, reshape, apply optional QK-Norm, and apply NeoX RoPE -> [head_dim, T, n_heads/n_kv_heads, 1]
    void project_qkv(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* pos_tensor,
        ggml_tensor*& out_q,
        ggml_tensor*& out_k,
        ggml_tensor*& out_v
    ) {
        ggml_context* ctx = context.native_handle();
        const int64_t T = x->ne[1];

        ggml_tensor* q = q_proj.forward(context, x);
        ggml_tensor* k = k_proj.forward(context, x);
        ggml_tensor* v = v_proj.forward(context, x);

        q = ggml_reshape_3d(ctx, q, head_dim, n_heads, T);
        k = ggml_reshape_3d(ctx, k, head_dim, n_kv_heads, T);
        v = ggml_reshape_3d(ctx, v, head_dim, n_kv_heads, T);

        if (has_qk_norm && q_norm && q_norm->weight.is_bound()) {
            q = q_norm->forward(context, q);
        }
        if (has_qk_norm && k_norm && k_norm->weight.is_bound()) {
            k = k_norm->forward(context, k);
        }

        if (pos_tensor != nullptr) {
            q = ggml_rope_ext(
                ctx, q, pos_tensor, nullptr, head_dim, GGML_ROPE_TYPE_NEOX,
                max_position_embeddings, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(
                ctx, k, pos_tensor, nullptr, head_dim, GGML_ROPE_TYPE_NEOX,
                max_position_embeddings, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        }

        out_q = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3)), head_dim, T, n_heads, 1);
        out_k = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3)), head_dim, T, n_kv_heads, 1);
        out_v = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3)), head_dim, T, n_kv_heads, 1);
    }

    ggml_tensor* finish_output(nn::Context& context, ggml_tensor* attn_out, int64_t T) {
        ggml_context* ctx = context.native_handle();
        attn_out = ggml_cont(ctx, ggml_permute(ctx, attn_out, 0, 2, 1, 3));
        attn_out = ggml_reshape_2d(ctx, attn_out, static_cast<int64_t>(n_heads) * head_dim, T);
        return o_proj.forward(context, attn_out);
    }

    ggml_tensor* forward_prefill(
        nn::Context& context,
        ggml_tensor* x,
        nn::KVCache& kv_cache,
        int layer,
        ggml_tensor* pos_tensor,
        ggml_tensor* mask,
        ggml_backend_t selected_backend = nullptr
    ) {
        (void)selected_backend;
        ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
        project_qkv(context, x, pos_tensor, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        ggml_tensor* attn_out = kv_cache.prefill_attention(context, layer, q, k, v, scale, mask);
        return finish_output(context, attn_out, x->ne[1]);
    }

    ggml_tensor* forward_decode(
        nn::Context& context,
        ggml_tensor* x,
        nn::KVCache& kv_cache,
        int layer,
        ggml_tensor* position_tensor,
        ggml_tensor* valid_length_tensor,
        ggml_backend_t selected_backend = nullptr,
        ggml_tensor* mask = nullptr,
        ggml_tensor* kv_position_tensor = nullptr
    ) {
        (void)selected_backend;
        ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
        project_qkv(context, x, position_tensor, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        ggml_tensor* attn_out = kv_cache.decode_attention(
            context, layer, q, k, v,
            kv_position_tensor ? kv_position_tensor : position_tensor,
            valid_length_tensor, scale, mask);
        return finish_output(context, attn_out, x->ne[1]);
    }

    ggml_tensor* forward_full(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* pos_tensor,
        ggml_tensor* mask,
        ggml_backend_t selected_backend = nullptr
    ) {
        ggml_backend_t target = selected_backend ? selected_backend : backend;
        ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
        project_qkv(context, x, pos_tensor, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        ggml_tensor* attn_out = ggml_ops_attention(
            context.native_handle(), q, k, v, mask, nullptr, scale, -1, target);
        return finish_output(context, attn_out, x->ne[1]);
    }
};

// Qwen3 Decoder Layer (RMSNorm + GQA w/ NeoX RoPE & QK-Norm + SwiGLU)
struct Qwen3DecoderLayer : public nn::Module<Qwen3DecoderLayer> {
    nn::RMSNorm& input_layernorm = submodule<nn::RMSNorm>("in_norm");
    Qwen3Attention& self_attn = submodule<Qwen3Attention>("self_attn");
    nn::RMSNorm& post_attention_layernorm = submodule<nn::RMSNorm>("post_norm");
    nn::SwiGLU& mlp = submodule<nn::SwiGLU>("mlp");

    ggml_tensor* forward_prefill(
        nn::Context& context,
        ggml_tensor* x,
        nn::KVCache& kv_cache,
        int layer,
        ggml_tensor* pos_tensor,
        ggml_tensor* mask,
        ggml_backend_t selected_backend = nullptr
    ) {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* h = input_layernorm.forward(context, x);
        h = self_attn.forward_prefill(context, h, kv_cache, layer, pos_tensor, mask, selected_backend);
        x = ggml_add(ctx, x, h);
        h = post_attention_layernorm.forward(context, x);
        h = mlp.forward(context, h);
        return ggml_add(ctx, x, h);
    }

    ggml_tensor* forward_decode(
        nn::Context& context,
        ggml_tensor* x,
        nn::KVCache& kv_cache,
        int layer,
        ggml_tensor* position_tensor,
        ggml_tensor* valid_length_tensor,
        ggml_backend_t selected_backend = nullptr,
        ggml_tensor* mask = nullptr,
        ggml_tensor* kv_position_tensor = nullptr
    ) {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* h = input_layernorm.forward(context, x);
        h = self_attn.forward_decode(
            context, h, kv_cache, layer, position_tensor, valid_length_tensor,
            selected_backend, mask, kv_position_tensor);
        x = ggml_add(ctx, x, h);
        h = post_attention_layernorm.forward(context, x);
        h = mlp.forward(context, h);
        return ggml_add(ctx, x, h);
    }
};

} // namespace qwen3_tts
