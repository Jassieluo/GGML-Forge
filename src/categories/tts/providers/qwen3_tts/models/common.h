#pragma once

#include "nn/nn.h"
#include "ops/ops.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace qwen3_tts {

// RMSNorm matching PyTorch: y = (x / sqrt(mean(x^2) + eps)) * weight.
struct Qwen3RMSNorm : public nn::Module<Qwen3RMSNorm> {
    nn::Parameter& weight = parameter("weight", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));
    float eps = 1e-6f;

    Qwen3RMSNorm() = default;
    explicit Qwen3RMSNorm(float eps_value) : eps(eps_value) {}

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input) {
        return nn::functional::rms_norm(context.native_handle(), input, weight.tensor(), eps);
    }
};

// SwiGLU MLP: down_proj(silu(gate_proj(x)) * up_proj(x))
struct Qwen3SwiGLU : public nn::Module<Qwen3SwiGLU> {
    nn::Linear& gate_proj = submodule<nn::Linear>("gate_proj");
    nn::Linear& up_proj = submodule<nn::Linear>("up_proj");
    nn::Linear& down_proj = submodule<nn::Linear>("down_proj");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input) {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* gate = ggml_silu(ctx, gate_proj.forward(context, input));
        ggml_tensor* up = up_proj.forward(context, input);
        return down_proj.forward(context, ggml_mul(ctx, gate, up));
    }
};

// SnakeBeta activation: x + sin^2(alpha * x) / beta.
// Upstream weights store log(alpha) & log(beta); conversion script pre-exponentiates
// alpha = exp(alpha_raw) and beta = exp(beta_raw) + 1e-9 into F32 parameters so we can
// invoke ggml_ops_snake_beta directly on CUDA/SYCL/CPU.
struct Qwen3SnakeBeta : public nn::Module<Qwen3SnakeBeta> {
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

// LayerScale: x * scale (broadcast over sequence/time dims)
struct Qwen3LayerScale : public nn::Module<Qwen3LayerScale> {
    nn::Parameter& scale = parameter("scale", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input) {
        ggml_tensor* w = scale.tensor();
        ggml_tensor* s = w;
        if (input->ne[0] != w->ne[0] && input->ne[1] == w->ne[0]) {
            s = ggml_reshape_2d(context.native_handle(), w, 1, w->ne[0]);
        }
        return ggml_mul(context.native_handle(), input, s);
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

// Causal Conv1d matching Qwen3TTSTokenizerV2CausalConvNet & MimiConv1d:
//   eff_k = (kernel - 1) * dilation + 1
//   left_pad = eff_k - stride
//   n_frames = ceil((L - eff_k + left_pad) / stride + 1)
//   ideal_len = (n_frames - 1) * stride + eff_k - left_pad
//   extra_pad = ideal_len - L
struct Qwen3CausalConv1d : public nn::Module<Qwen3CausalConv1d> {
    nn::Conv1d& conv = submodule<nn::Conv1d>("conv");
    int kernel_size = 1;
    int stride = 1;
    int dilation = 1;
    int groups = 1;
    ggml_ops_ext::ops_pad_mode pad_mode = ggml_ops_ext::ops_pad_mode::constant;

    Qwen3CausalConv1d() = default;
    Qwen3CausalConv1d(
        int k,
        int s = 1,
        int d = 1,
        int g = 1,
        ggml_ops_ext::ops_pad_mode mode = ggml_ops_ext::ops_pad_mode::constant
    ) : kernel_size(k), stride(s), dilation(d), groups(g), pad_mode(mode) {
        conv.stride = s;
        conv.padding = 0;
        conv.dilation = d;
        conv.groups = g;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr) {
        ggml_backend_t target = selected_backend ? selected_backend : backend;
        const int eff_k = (kernel_size - 1) * dilation + 1;
        const int left_pad = eff_k - stride;
        const int64_t length = input->ne[0];
        const double n_frames = std::ceil(
            static_cast<double>(length - eff_k + left_pad) / static_cast<double>(stride) + 1.0);
        const int64_t ideal_len =
            static_cast<int64_t>(n_frames - 1.0) * stride + (eff_k - left_pad);
        const int extra_pad = static_cast<int>(std::max<int64_t>(0, ideal_len - length));

        ggml_tensor* x = input;
        if (left_pad > 0 || extra_pad > 0) {
            ggml_ops_ext::ops_pad_nd_config pad_cfg;
            pad_cfg.spatial_dims = 1;
            pad_cfg.input_size[0] = static_cast<int32_t>(length);
            pad_cfg.padding_before[0] = left_pad;
            pad_cfg.padding_after[0] = extra_pad;
            pad_cfg.mode = pad_mode;
            pad_cfg.value = 0.0f;
            x = nn::functional::pad1d(context.native_handle(), x, pad_cfg, target);
        }
        return conv1d_lcn_forward(context, conv, x, target);
    }
};

// Causal ConvTranspose1d matching Qwen3TTSTokenizerV2CausalTransConvNet & MimiConvTranspose1d:
// right_pad = kernel - stride (for trim_right_ratio = 1.0, left_pad = 0).
struct Qwen3CausalConvTranspose1d : public nn::Module<Qwen3CausalConvTranspose1d> {
    nn::ConvTranspose1d& conv = submodule<nn::ConvTranspose1d>("conv");
    int kernel_size = 1;
    int stride = 1;

    Qwen3CausalConvTranspose1d() = default;
    Qwen3CausalConvTranspose1d(int k, int s, int g = 1) : kernel_size(k), stride(s) {
        conv.stride = s;
        conv.padding = 0;
        conv.dilation = 1;
        conv.groups = g;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr) {
        ggml_backend_t target = selected_backend ? selected_backend : backend;
        ggml_tensor* out = conv_transpose1d_lcn_forward(context, conv, input, target);
        const int right_pad = kernel_size - stride;
        if (right_pad > 0 && out->ne[0] > right_pad) {
            ggml_context* ctx = context.native_handle();
            const int64_t trimmed_len = out->ne[0] - right_pad;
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

// Build an explicit [T, T, n_heads] causal (and optional sliding window) additive F32 mask.
inline std::vector<float> build_causal_sliding_mask(int seq_len, int n_heads, int sliding_window = -1) {
    std::vector<float> mask(static_cast<size_t>(seq_len) * seq_len * n_heads, 0.0f);
    for (int r = 0; r < seq_len; ++r) {
        for (int c = 0; c < seq_len; ++c) {
            bool masked = (c > r);
            if (!masked && sliding_window > 0 && (r - c) >= sliding_window) {
                masked = true;
            }
            if (masked) {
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

// Grouped-Query Attention with NeoX RoPE and optional per-head QK-RMSNorm.
struct Qwen3Attention : public nn::Module<Qwen3Attention> {
    nn::Linear& q_proj = submodule<nn::Linear>("q_proj");
    nn::Linear& k_proj = submodule<nn::Linear>("k_proj");
    nn::Linear& v_proj = submodule<nn::Linear>("v_proj");
    nn::Linear& o_proj = submodule<nn::Linear>("o_proj");
    Qwen3RMSNorm* q_norm = nullptr;
    Qwen3RMSNorm* k_norm = nullptr;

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
            q_norm = &submodule<Qwen3RMSNorm>("q_norm", rms_norm_eps);
            k_norm = &submodule<Qwen3RMSNorm>("k_norm", rms_norm_eps);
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
        ggml_backend_t target = selected_backend ? selected_backend : backend;
        ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
        project_qkv(context, x, pos_tensor, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        ggml_tensor* attn_out = kv_cache.prefill_attention(context, layer, q, k, v, scale, target, mask);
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
        ggml_backend_t target = selected_backend ? selected_backend : backend;
        ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
        project_qkv(context, x, position_tensor, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        ggml_tensor* attn_out = kv_cache.decode_attention(
            context, layer, q, k, v,
            kv_position_tensor ? kv_position_tensor : position_tensor,
            valid_length_tensor, scale, target, mask);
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
    Qwen3RMSNorm& input_layernorm = submodule<Qwen3RMSNorm>("in_norm");
    Qwen3Attention& self_attn = submodule<Qwen3Attention>("self_attn");
    Qwen3RMSNorm& post_attention_layernorm = submodule<Qwen3RMSNorm>("post_norm");
    Qwen3SwiGLU& mlp = submodule<Qwen3SwiGLU>("mlp");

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
