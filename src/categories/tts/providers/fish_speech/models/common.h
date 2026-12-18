#pragma once

#include "nn/functional/attention.h"
#include "nn/nn.h"
#include "ops/ops.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

namespace fish_speech {

// Qwen3 / Fish-Speech Attention with optional per-head Q/K RMSNorm (before RoPE)
// and GGML_ROPE_TYPE_NORMAL (interleaved pairs, matching apply_rotary_emb).
struct FishAttention : public nn::Module {
    nn::Linear q_proj;
    nn::Linear k_proj;
    nn::Linear v_proj;
    nn::Linear wo;
    std::optional<nn::RMSNorm> q_norm;
    std::optional<nn::RMSNorm> k_norm;

    int n_heads = 32;
    int n_kv_heads = 8;
    int head_dim = 128;
    float rope_base = 1000000.0f;
    float norm_eps = 1e-6f;
    bool qk_norm = false;

    NN_MODULE(q_proj, k_proj, v_proj, wo, q_norm, k_norm)

    void configure(
        int heads,
        int kv_heads,
        int hdim,
        float rope_theta,
        float eps,
        bool enable_qk_norm) {
        n_heads = heads;
        n_kv_heads = kv_heads;
        head_dim = hdim;
        rope_base = rope_theta;
        norm_eps = eps;
        qk_norm = enable_qk_norm;

        if (qk_norm) {
            q_norm.emplace(eps);
            k_norm.emplace(eps);
        } else {
            q_norm.reset();
            k_norm.reset();
        }
    }

    void project_qkv(
        const tensor::Tensor& x,
        const tensor::Tensor& pos_tensor,
        tensor::Tensor& out_q,
        tensor::Tensor& out_k,
        tensor::Tensor& out_v) {
        tensor::Context& context = tensor::require_same_context(x, pos_tensor);
        ggml_context* ctx = context.native_handle();
        const bool was_2d = (x.ndim() == 2);
        const int64_t B = was_2d ? 1 : x.size(0);
        const int64_t S = x.size(-2);

        tensor::Tensor q = q_proj.forward(x);
        tensor::Tensor k = k_proj.forward(x);
        tensor::Tensor v = v_proj.forward(x);

        if (was_2d) {
            q = q.reshape({S, n_heads, head_dim});
            k = k.reshape({S, n_kv_heads, head_dim});
            v = v.reshape({S, n_kv_heads, head_dim});
            if (qk_norm && q_norm.has_value() && k_norm.has_value()) {
                q = q_norm->forward(q);
                k = k_norm->forward(k);
            }
            if (pos_tensor.defined()) {
                ggml_tensor* q_rope = ggml_rope_ext(
                    ctx, q.as_ggml_3d(), pos_tensor.as_ggml_1d(), nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                    0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                ggml_tensor* k_rope = ggml_rope_ext(
                    ctx, k.as_ggml_3d(), pos_tensor.as_ggml_1d(), nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                    0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                q = tensor::Tensor::from_ggml(context, q_rope, {S, n_heads, head_dim});
                k = tensor::Tensor::from_ggml(context, k_rope, {S, n_kv_heads, head_dim});
            }
            out_q = q.transpose(0, 1); // [n_heads, S, head_dim]
            out_k = k.transpose(0, 1);
            out_v = v.transpose(0, 1);
        } else {
            q = q.reshape({B, S, n_heads, head_dim});
            k = k.reshape({B, S, n_kv_heads, head_dim});
            v = v.reshape({B, S, n_kv_heads, head_dim});
            if (qk_norm && q_norm.has_value() && k_norm.has_value()) {
                q = q_norm->forward(q);
                k = k_norm->forward(k);
            }
            if (pos_tensor.defined()) {
                ggml_tensor* q_rope = ggml_rope_ext(
                    ctx, q.as_ggml_4d(), pos_tensor.as_ggml_1d(), nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                    0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                ggml_tensor* k_rope = ggml_rope_ext(
                    ctx, k.as_ggml_4d(), pos_tensor.as_ggml_1d(), nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                    0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                q = tensor::Tensor::from_ggml(context, q_rope, {B, S, n_heads, head_dim});
                k = tensor::Tensor::from_ggml(context, k_rope, {B, S, n_kv_heads, head_dim});
            }
            out_q = q.transpose(1, 2); // [B, n_heads, S, head_dim]
            out_k = k.transpose(1, 2);
            out_v = v.transpose(1, 2);
        }
    }

    tensor::Tensor finish_output(
        const tensor::Tensor& attn_out, int64_t S, int64_t B, bool was_2d) {
        const int64_t proj_in = static_cast<int64_t>(n_heads) * head_dim;
        tensor::Tensor merged = was_2d
            ? attn_out.transpose(0, 1).contiguous().reshape({S, proj_in})
            : attn_out.transpose(1, 2).contiguous().reshape({B, S, proj_in});
        return wo.forward(merged);
    }

    tensor::Tensor forward_full(
        const tensor::Tensor& x,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& mask,
        nn::KVCache* kv_cache,
        int layer_idx) {
        tensor::Context& context = tensor::require_same_context(x, pos_tensor, mask);
        tensor::Context::BackendGuard guard = enter_backend(context);
        const bool was_2d = (x.ndim() == 2);
        const int64_t B = was_2d ? 1 : x.size(0);
        const int64_t S = x.size(-2);
        tensor::Tensor q;
        tensor::Tensor k;
        tensor::Tensor v;
        project_qkv(x, pos_tensor, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        tensor::Tensor attn_out = kv_cache
            ? kv_cache->prefill_attention(layer_idx, q, k, v, scale, mask)
            : nn::F::attention(q, k, v, mask, nullptr, scale, -1);
        return finish_output(attn_out, S, B, was_2d);
    }

    tensor::Tensor forward_decode(
        const tensor::Tensor& x,
        nn::KVCache& kv_cache,
        int layer_idx,
        const tensor::Tensor& position_tensor,
        const tensor::Tensor& valid_length_tensor,
        const tensor::Tensor& mask = {}) {
        tensor::Context& context = tensor::require_same_context(
            x, position_tensor, valid_length_tensor, mask);
        tensor::Context::BackendGuard guard = enter_backend(context);
        const bool was_2d = (x.ndim() == 2);
        const int64_t B = was_2d ? 1 : x.size(0);
        const int64_t S = x.size(-2);
        tensor::Tensor q;
        tensor::Tensor k;
        tensor::Tensor v;
        project_qkv(x, position_tensor, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        tensor::Tensor attn_out = kv_cache.decode_attention(
            layer_idx, q, k, v, position_tensor, valid_length_tensor, scale, mask);
        return finish_output(attn_out, S, B, was_2d);
    }
};

struct FishTransformerBlock : public nn::Module {
    nn::RMSNorm attention_norm;
    FishAttention attention;
    nn::RMSNorm ffn_norm;
    nn::SwiGLU feed_forward{"w1", "w3", "w2"};
    std::optional<nn::LayerScale> attention_layer_scale;
    std::optional<nn::LayerScale> ffn_layer_scale;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("attention_norm", self.attention_norm);
        fn("attention", self.attention);
        fn("ffn_norm", self.ffn_norm);
        fn("feed_forward", self.feed_forward);
        fn("attn_ls", self.attention_layer_scale);
        fn("ffn_ls", self.ffn_layer_scale);
    }

    void configure(
        int n_heads,
        int n_kv_heads,
        int head_dim,
        float rope_theta,
        float eps,
        bool qk_norm,
        bool use_layer_scale) {
        attention_norm.eps = eps;
        attention.configure(n_heads, n_kv_heads, head_dim, rope_theta, eps, qk_norm);
        ffn_norm.eps = eps;
        if (use_layer_scale) {
            attention_layer_scale.emplace();
            ffn_layer_scale.emplace();
        } else {
            attention_layer_scale.reset();
            ffn_layer_scale.reset();
        }
    }

    tensor::Tensor forward_full(
        const tensor::Tensor& x_in,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& mask,
        nn::KVCache* kv_cache,
        int layer_idx) {
        tensor::Context& context = tensor::require_same_context(x_in, pos_tensor, mask);
        tensor::Context::BackendGuard guard = enter_backend(context);
        tensor::Tensor h = attention.forward_full(
            attention_norm.forward(x_in), pos_tensor, mask, kv_cache, layer_idx);
        if (attention_layer_scale.has_value()) {
            h = attention_layer_scale->forward(h);
        }
        tensor::Tensor x = x_in + h;

        tensor::Tensor f = feed_forward.forward(ffn_norm.forward(x));
        if (ffn_layer_scale.has_value()) {
            f = ffn_layer_scale->forward(f);
        }
        return x + f;
    }

    tensor::Tensor forward_decode(
        const tensor::Tensor& x_in,
        nn::KVCache& kv_cache,
        int layer_idx,
        const tensor::Tensor& position_tensor,
        const tensor::Tensor& valid_length_tensor,
        const tensor::Tensor& mask = {}) {
        tensor::Context& context = tensor::require_same_context(
            x_in, position_tensor, valid_length_tensor, mask);
        tensor::Context::BackendGuard guard = enter_backend(context);
        tensor::Tensor h = attention.forward_decode(
            attention_norm.forward(x_in), kv_cache, layer_idx,
            position_tensor, valid_length_tensor, mask);
        if (attention_layer_scale.has_value()) {
            h = attention_layer_scale->forward(h);
        }
        tensor::Tensor x = x_in + h;

        tensor::Tensor f = feed_forward.forward(ffn_norm.forward(x));
        if (ffn_layer_scale.has_value()) {
            f = ffn_layer_scale->forward(f);
        }
        return x + f;
    }
};

} // namespace fish_speech
