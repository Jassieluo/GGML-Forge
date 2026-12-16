#pragma once

#include "nn/nn.h"
#include "ops/ops.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace fish_speech {

inline ggml_tensor* fish_linear_forward(nn::Context& context, nn::Linear& layer, ggml_tensor* x) {
    ggml_context* ctx = context.native_handle();
    if (ggml_n_dims(x) <= 2 && x->ne[2] == 1 && x->ne[3] == 1) {
        return layer.forward(context, x);
    }
    const int64_t d_in = x->ne[0];
    const int64_t s = x->ne[1];
    const int64_t b = x->ne[2];
    const int64_t d4 = x->ne[3];
    ggml_tensor* flat = ggml_reshape_2d(ctx, ggml_cont(ctx, x), d_in, s * b * d4);
    ggml_tensor* y = layer.forward(context, flat);
    const int64_t d_out = y->ne[0];
    if (d4 > 1) {
        return ggml_reshape_4d(ctx, y, d_out, s, b, d4);
    }
    return ggml_reshape_3d(ctx, y, d_out, s, b);
}

struct FishRMSNorm : public nn::Module<FishRMSNorm> {
    nn::Parameter& weight = parameter("weight", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));
    float eps = 1e-6f;

    FishRMSNorm() = default;
    explicit FishRMSNorm(float eps_value) : eps(eps_value) {}

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input) {
        return nn::functional::rms_norm(context.native_handle(), input, weight.tensor(), eps);
    }
};

struct FishSwiGLU : public nn::Module<FishSwiGLU> {
    nn::Linear& w1 = submodule<nn::Linear>("w1");
    nn::Linear& w3 = submodule<nn::Linear>("w3");
    nn::Linear& w2 = submodule<nn::Linear>("w2");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input) {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* gate = ggml_silu(ctx, fish_linear_forward(context, w1, input));
        ggml_tensor* up = fish_linear_forward(context, w3, input);
        return fish_linear_forward(context, w2, ggml_mul(ctx, gate, up));
    }
};

// Snake1d: x + sin^2(alpha * x) / (alpha + 1e-9).
// Uses ggml_ops_snake_beta with beta = alpha + 1e-9f precomputed at export.
struct FishSnake1d : public nn::Module<FishSnake1d> {
    nn::Parameter& alpha = parameter("alpha", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));
    nn::Parameter& beta = parameter("beta", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr) {
        ggml_backend_t target = selected_backend ? selected_backend : backend;
        return ggml_ops_snake_beta(
            context.native_handle(), input, alpha.tensor(), beta.tensor(), target);
    }
};

// LayerScale: x * gamma along ne[1] (channel dim in LCN layout) or ne[0].
struct FishLayerScaleLCN : public nn::Module<FishLayerScaleLCN> {
    nn::Parameter& gamma = parameter("gamma", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input) {
        // input: [L, C], gamma: [C] -> reshape gamma to [1, C]
        ggml_context* ctx = context.native_handle();
        ggml_tensor* g = ggml_reshape_2d(ctx, gamma.tensor(), 1, gamma.tensor()->ne[0]);
        return ggml_mul(ctx, input, g);
    }
};

struct FishLayerScaleCL : public nn::Module<FishLayerScaleCL> {
    nn::Parameter& gamma = parameter("gamma", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input) {
        // input: [C, L] (Channel-first / linear layout)
        return ggml_mul(context.native_handle(), input, gamma.tensor());
    }
};

inline ggml_tensor* conv1d_lcn_forward(
    nn::Context& context,
    nn::Conv1d& layer,
    ggml_tensor* input,
    ggml_backend_t selected_backend = nullptr
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = selected_backend ? selected_backend : layer.backend;
    ggml_backend_dev_t dev = target ? ggml_backend_get_device(target) : nullptr;
    const bool use_f16 = context.compute_policy().activation_type == GGML_TYPE_F16 &&
                         dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU &&
                         input && input->type == GGML_TYPE_F32;
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, input, GGML_TYPE_F16) : input;
    ggml_tensor* out = nn::functional::conv1d_no_transpose(
        ctx, conv_input, layer.weight.tensor(), layer.bias.local_tensor(),
        layer.stride, layer.padding, layer.dilation, layer.groups, target);
    return (use_f16 && out && out->type != GGML_TYPE_F32)
        ? ggml_cast(ctx, out, GGML_TYPE_F32)
        : out;
}

inline ggml_tensor* conv_transpose1d_lcn_forward(
    nn::Context& context,
    nn::ConvTranspose1d& layer,
    ggml_tensor* input,
    ggml_backend_t selected_backend = nullptr
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = selected_backend ? selected_backend : layer.backend;
    ggml_backend_dev_t dev = target ? ggml_backend_get_device(target) : nullptr;
    const bool use_f16 = context.compute_policy().activation_type == GGML_TYPE_F16 &&
                         dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU &&
                         input && input->type == GGML_TYPE_F32;
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, input, GGML_TYPE_F16) : input;
    ggml_tensor* out = ggml_ops_conv_transpose_1d(
        ctx, layer.weight.tensor(), conv_input,
        layer.stride, layer.padding, layer.dilation, layer.groups, target,
        layer.bias.local_tensor());
    return (use_f16 && out && out->type != GGML_TYPE_F32)
        ? ggml_cast(ctx, out, GGML_TYPE_F32)
        : out;
}

// Causal Conv1d matching modded_dac.py / rvq.py CausalConvNet:
//   k_eff = (kernel_size - 1) * dilation + 1
//   pad_left = k_eff - stride
//   pad_right = get_extra_padding_for_conv1d(L, k_eff, stride, pad_left)
struct FishCausalConv1d : public nn::Module<FishCausalConv1d> {
    nn::Conv1d& conv = submodule<nn::Conv1d>("conv");
    int kernel_size = 1;

    FishCausalConv1d() = default;
    FishCausalConv1d(int ksize, int stride, int dilation, int groups)
        : kernel_size(ksize) {
        conv.stride = stride;
        conv.padding = 0;
        conv.dilation = dilation;
        conv.groups = groups;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr) {
        ggml_backend_t target = selected_backend ? selected_backend : backend;
        const int64_t length = input->ne[0];
        const int k_eff = (kernel_size - 1) * conv.dilation + 1;
        const int stride = conv.stride;
        const int pad_left = std::max(0, k_eff - stride);
        const double n_frames = static_cast<double>(length - k_eff + pad_left) / static_cast<double>(stride) + 1.0;
        const int64_t ideal_len = (static_cast<int64_t>(std::ceil(n_frames)) - 1) * stride + (k_eff - pad_left);
        const int pad_right = static_cast<int>(std::max<int64_t>(0, ideal_len - length));

        ggml_tensor* x = input;
        if (pad_left > 0 || pad_right > 0) {
            ggml_ops_ext::ops_pad_nd_config pad_cfg;
            pad_cfg.spatial_dims = 1;
            pad_cfg.input_size[0] = static_cast<int32_t>(length);
            pad_cfg.padding_before[0] = pad_left;
            pad_cfg.padding_after[0] = pad_right;
            pad_cfg.mode = ggml_ops_ext::ops_pad_mode::constant;
            pad_cfg.value = 0.0f;
            x = nn::functional::pad1d(context.native_handle(), x, pad_cfg, target);
        }
        return conv1d_lcn_forward(context, conv, x, target);
    }
};

// Causal ConvTranspose1d matching modded_dac.py / rvq.py CausalTransConvNet:
//   runs padding=0 ConvTranspose1d, then unpads (0, kernel_size - stride) on spatial dim 0.
struct FishCausalConvTranspose1d : public nn::Module<FishCausalConvTranspose1d> {
    nn::ConvTranspose1d& conv = submodule<nn::ConvTranspose1d>("conv");
    int kernel_size = 1;

    FishCausalConvTranspose1d() = default;
    FishCausalConvTranspose1d(int ksize, int stride, int groups = 1)
        : kernel_size(ksize) {
        conv.stride = stride;
        conv.padding = 0;
        conv.dilation = 1;
        conv.groups = groups;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr) {
        ggml_backend_t target = selected_backend ? selected_backend : backend;
        ggml_tensor* out = conv_transpose1d_lcn_forward(context, conv, input, target);
        const int right_trim = std::max(0, kernel_size - conv.stride);
        if (right_trim > 0 && out->ne[0] > right_trim) {
            ggml_context* ctx = context.native_handle();
            const int64_t trimmed_len = out->ne[0] - right_trim;
            if (ggml_n_dims(out) <= 2) {
                out = ggml_view_2d(ctx, out, trimmed_len, out->ne[1], out->nb[1], 0);
            } else {
                out = ggml_view_3d(ctx, out, trimmed_len, out->ne[1], out->ne[2], out->nb[1], out->nb[2], 0);
            }
            out = ggml_cont(ctx, out);
        }
        return out;
    }
};

// Causal / window-limited causal additive F32 mask: [seq_len, seq_len, n_heads].
// window_size <= 0 means full causal attention; window_size > 0 means window_limited causal (r - c < window_size).
inline std::vector<float> build_causal_window_mask(int seq_len, int n_heads, int window_size = -1) {
    std::vector<float> mask(static_cast<size_t>(seq_len) * seq_len * n_heads, 0.0f);
    for (int r = 0; r < seq_len; ++r) {
        const int valid_start = (window_size > 0) ? std::max(0, r - window_size + 1) : 0;
        for (int c = 0; c < seq_len; ++c) {
            if (c > r || c < valid_start) {
                mask[static_cast<size_t>(r) * seq_len + c] = -1e9f;
            }
        }
    }
    const size_t plane = static_cast<size_t>(seq_len) * seq_len;
    for (int h = 1; h < n_heads; ++h) {
        std::memcpy(mask.data() + static_cast<size_t>(h) * plane, mask.data(), plane * sizeof(float));
    }
    return mask;
}

// Qwen3 / Fish-Speech Attention with optional per-head Q/K RMSNorm (before RoPE)
// and GGML_ROPE_TYPE_NORMAL (interleaved pairs, matching apply_rotary_emb).
struct FishAttention : public nn::Module<FishAttention> {
    nn::Linear* q_proj = &submodule<nn::Linear>("q_proj");
    nn::Linear* k_proj = &submodule<nn::Linear>("k_proj");
    nn::Linear* v_proj = &submodule<nn::Linear>("v_proj");
    nn::Linear* wo = &submodule<nn::Linear>("wo");
    FishRMSNorm* q_norm = nullptr;
    FishRMSNorm* k_norm = nullptr;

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
            q_norm = &submodule<FishRMSNorm>("q_norm", eps);
            k_norm = &submodule<FishRMSNorm>("k_norm", eps);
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

        ggml_tensor* q = fish_linear_forward(context, *q_proj, x);
        ggml_tensor* k = fish_linear_forward(context, *k_proj, x);
        ggml_tensor* v = fish_linear_forward(context, *v_proj, x);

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
        return fish_linear_forward(context, *wo, attn_out);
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
            ? kv_cache->prefill_attention(context, layer_idx, q, k, v, scale, target, mask)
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
        ggml_backend_t target = selected_backend ? selected_backend : backend;
        const int64_t S = x->ne[1];
        const int64_t B = x->ne[2];
        const bool is_2d = (ggml_n_dims(x) <= 2);
        ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
        project_qkv(context, x, position_tensor, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        ggml_tensor* attn_out = kv_cache.decode_attention(
            context, layer_idx, q, k, v, position_tensor, valid_length_tensor, scale, target, mask);
        return finish_output(context, attn_out, S, B, is_2d);
    }
};

struct FishTransformerBlock : public nn::Module<FishTransformerBlock> {
    FishRMSNorm* attention_norm = &submodule<FishRMSNorm>("attention_norm");
    FishAttention* attention = &submodule<FishAttention>("attention");
    FishRMSNorm* ffn_norm = &submodule<FishRMSNorm>("ffn_norm");
    FishSwiGLU* feed_forward = &submodule<FishSwiGLU>("feed_forward");
    FishLayerScaleCL* attention_layer_scale = nullptr;
    FishLayerScaleCL* ffn_layer_scale = nullptr;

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
        attention_norm = &submodule<FishRMSNorm>("attention_norm", eps);
        attention = &submodule<FishAttention>("attention");
        attention->configure(n_heads, n_kv_heads, head_dim, rope_theta, eps, qk_norm);
        ffn_norm = &submodule<FishRMSNorm>("ffn_norm", eps);
        feed_forward = &submodule<FishSwiGLU>("feed_forward");
        if (use_layer_scale) {
            attention_layer_scale = &submodule<FishLayerScaleCL>("attn_ls");
            ffn_layer_scale = &submodule<FishLayerScaleCL>("ffn_ls");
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
