#pragma once

#include "nn/nn.h"
#include "nn/functional/attention.h"
#include "ops/ops.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace qwen3_tts {

// Grouped-Query Attention with NeoX RoPE and optional per-head QK-RMSNorm.
struct Qwen3Attention : public nn::Module {
    nn::Linear q_proj;
    nn::Linear k_proj;
    nn::Linear v_proj;
    nn::Linear o_proj;
    std::optional<nn::RMSNorm> q_norm;
    std::optional<nn::RMSNorm> k_norm;

    int n_heads = 16;
    int n_kv_heads = 8;
    int head_dim = 128;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    int max_position_embeddings = 32768;
    bool has_qk_norm = true;

    NN_MODULE(q_proj, k_proj, v_proj, o_proj, q_norm, k_norm)

    Qwen3Attention() {
        configure_qk_norm(true);
    }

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
        if (use_qk_norm) {
            if (!q_norm) q_norm.emplace(rms_norm_eps);
            if (!k_norm) k_norm.emplace(rms_norm_eps);
            q_norm->eps = rms_norm_eps;
            k_norm->eps = rms_norm_eps;
        } else {
            q_norm.reset();
            k_norm.reset();
        }
    }

    // Project, reshape, apply optional QK-Norm, and apply NeoX RoPE -> [heads, T, head_dim]
    void project_qkv(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& pos_tensor,
        tensor::Tensor& out_q,
        tensor::Tensor& out_k,
        tensor::Tensor& out_v
    ) {
        const int64_t T = x.size(0);

        tensor::Tensor q = q_proj.forward(context, x).reshape({T, n_heads, head_dim});
        tensor::Tensor k = k_proj.forward(context, x).reshape({T, n_kv_heads, head_dim});
        tensor::Tensor v = v_proj.forward(context, x).reshape({T, n_kv_heads, head_dim});

        if (has_qk_norm && q_norm && q_norm->weight.is_bound()) {
            q = q_norm->forward(context, q);
        }
        if (has_qk_norm && k_norm && k_norm->weight.is_bound()) {
            k = k_norm->forward(context, k);
        }

        if (pos_tensor.defined()) {
            ggml_context* ctx = context.native_handle();
            ggml_tensor* pos_raw = pos_tensor.as_ggml_1d();
            ggml_tensor* q_rope = ggml_rope_ext(
                ctx, q.as_ggml_3d(), pos_raw, nullptr, head_dim, GGML_ROPE_TYPE_NEOX,
                max_position_embeddings, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* k_rope = ggml_rope_ext(
                ctx, k.as_ggml_3d(), pos_raw, nullptr, head_dim, GGML_ROPE_TYPE_NEOX,
                max_position_embeddings, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            q = tensor::Tensor::from_ggml(context, q_rope, {T, n_heads, head_dim});
            k = tensor::Tensor::from_ggml(context, k_rope, {T, n_kv_heads, head_dim});
        }

        out_q = q.permute({1, 0, 2}).contiguous();
        out_k = k.permute({1, 0, 2}).contiguous();
        out_v = v.permute({1, 0, 2}).contiguous();
    }

    tensor::Tensor finish_output(
        tensor::Context& context,
        const tensor::Tensor& attn_out,
        int64_t T
    ) {
        const tensor::Tensor merged = attn_out.permute({1, 0, 2})
                                              .contiguous()
                                              .reshape({T, static_cast<int64_t>(n_heads) * head_dim});
        return o_proj.forward(context, merged);
    }

    tensor::Tensor forward_prefill(
        tensor::Context& context,
        const tensor::Tensor& x,
        nn::KVCache& kv_cache,
        int layer,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& mask
    ) {
        tensor::Tensor q;
        tensor::Tensor k;
        tensor::Tensor v;
        project_qkv(context, x, pos_tensor, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const tensor::Tensor attn_out = kv_cache.prefill_attention(context, layer, q, k, v, scale, mask);
        return finish_output(context, attn_out, x.size(0));
    }

    tensor::Tensor forward_decode(
        tensor::Context& context,
        const tensor::Tensor& x,
        nn::KVCache& kv_cache,
        int layer,
        const tensor::Tensor& position_tensor,
        const tensor::Tensor& valid_length_tensor,
        const tensor::Tensor& mask = {},
        const tensor::Tensor& kv_position_tensor = {}
    ) {
        tensor::Tensor q;
        tensor::Tensor k;
        tensor::Tensor v;
        project_qkv(context, x, position_tensor, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const tensor::Tensor& kv_pos = kv_position_tensor.defined() ? kv_position_tensor : position_tensor;
        const tensor::Tensor attn_out = kv_cache.decode_attention(
            context, layer, q, k, v, kv_pos, valid_length_tensor, scale, mask);
        return finish_output(context, attn_out, x.size(0));
    }

    tensor::Tensor forward_full(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& mask
    ) {
        tensor::Context::BackendGuard guard = enter_backend(context);
        tensor::Tensor q;
        tensor::Tensor k;
        tensor::Tensor v;
        project_qkv(context, x, pos_tensor, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const tensor::Tensor attn_out = nn::functional::attention(
            context, q, k, v, mask, nullptr, scale, -1);
        return finish_output(context, attn_out, x.size(0));
    }
};

// Qwen3 Decoder Layer (RMSNorm + GQA w/ NeoX RoPE & QK-Norm + SwiGLU)
struct Qwen3DecoderLayer : public nn::Module {
    nn::RMSNorm input_layernorm;
    Qwen3Attention self_attn;
    nn::RMSNorm post_attention_layernorm;
    nn::SwiGLU mlp;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("in_norm", self.input_layernorm);
        fn("self_attn", self.self_attn);
        fn("post_norm", self.post_attention_layernorm);
        fn("mlp", self.mlp);
    }

    tensor::Tensor forward_prefill(
        tensor::Context& context,
        const tensor::Tensor& x,
        nn::KVCache& kv_cache,
        int layer,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& mask
    ) {
        tensor::Tensor h = input_layernorm.forward(context, x);
        h = self_attn.forward_prefill(context, h, kv_cache, layer, pos_tensor, mask);
        const tensor::Tensor residual = x + h;
        h = post_attention_layernorm.forward(context, residual);
        h = mlp.forward(context, h);
        return residual + h;
    }

    tensor::Tensor forward_decode(
        tensor::Context& context,
        const tensor::Tensor& x,
        nn::KVCache& kv_cache,
        int layer,
        const tensor::Tensor& position_tensor,
        const tensor::Tensor& valid_length_tensor,
        const tensor::Tensor& mask = {},
        const tensor::Tensor& kv_position_tensor = {}
    ) {
        tensor::Tensor h = input_layernorm.forward(context, x);
        h = self_attn.forward_decode(
            context, h, kv_cache, layer, position_tensor, valid_length_tensor,
            mask, kv_position_tensor);
        const tensor::Tensor residual = x + h;
        h = post_attention_layernorm.forward(context, residual);
        h = mlp.forward(context, h);
        return residual + h;
    }
};

} // namespace qwen3_tts
