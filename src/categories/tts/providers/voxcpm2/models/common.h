#pragma once

#include "nn/nn.h"
#include "ops/ops.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace voxcpm2 {

struct VoxCPMRMSNorm : public nn::Module<VoxCPMRMSNorm> {
    nn::Parameter& weight = parameter("weight", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));
    float eps = 1e-5f;

    VoxCPMRMSNorm() = default;
    explicit VoxCPMRMSNorm(float eps_value) : eps(eps_value) {}

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input) {
        return nn::functional::rms_norm(context.native_handle(), input, weight.tensor(), eps);
    }
};

inline ggml_tensor* voxcpm_linear_forward(nn::Context& context, nn::Linear& layer, ggml_tensor* x) {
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

struct VoxCPMSwiGLU : public nn::Module<VoxCPMSwiGLU> {
    nn::Linear& gate_proj = submodule<nn::Linear>("gate_proj");
    nn::Linear& up_proj = submodule<nn::Linear>("up_proj");
    nn::Linear& down_proj = submodule<nn::Linear>("down_proj");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input) {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* gate = ggml_silu(ctx, voxcpm_linear_forward(context, gate_proj, input));
        ggml_tensor* up = voxcpm_linear_forward(context, up_proj, input);
        return voxcpm_linear_forward(context, down_proj, ggml_mul(ctx, gate, up));
    }
};

// Snake1d: x + sin^2(alpha * x) / (alpha + 1e-9).
// Uses ggml_ops_snake_beta with beta = alpha + 1e-9f precomputed at export.
struct VoxCPMSnake1d : public nn::Module<VoxCPMSnake1d> {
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

// Causal Conv1d matching AudioVAEV2 CausalConv1d: pads (left_pad, 0) then runs padding=0 conv1d.
struct VoxCPMCausalConv1d : public nn::Module<VoxCPMCausalConv1d> {
    nn::Conv1d& conv = submodule<nn::Conv1d>("conv");
    int left_pad = 0;

    VoxCPMCausalConv1d() = default;
    VoxCPMCausalConv1d(int stride, int dilation, int groups, int lpad)
        : left_pad(lpad) {
        conv.stride = stride;
        conv.padding = 0;
        conv.dilation = dilation;
        conv.groups = groups;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr) {
        ggml_backend_t target = selected_backend ? selected_backend : backend;
        ggml_tensor* x = input;
        if (left_pad > 0) {
            ggml_ops_ext::ops_pad_nd_config pad_cfg;
            pad_cfg.spatial_dims = 1;
            pad_cfg.input_size[0] = static_cast<int32_t>(input->ne[0]);
            pad_cfg.padding_before[0] = left_pad;
            pad_cfg.padding_after[0] = 0;
            pad_cfg.mode = ggml_ops_ext::ops_pad_mode::constant;
            pad_cfg.value = 0.0f;
            x = nn::functional::pad1d(context.native_handle(), x, pad_cfg, target);
        }
        return conv1d_lcn_forward(context, conv, x, target);
    }
};

// Causal ConvTranspose1d matching AudioVAEV2 CausalTransposeConv1d:
// runs padding=0 ConvTranspose1d then slices [0, out_len - right_trim) on spatial dim 0.
struct VoxCPMCausalConvTranspose1d : public nn::Module<VoxCPMCausalConvTranspose1d> {
    nn::ConvTranspose1d& conv = submodule<nn::ConvTranspose1d>("conv");
    int right_trim = 0;

    VoxCPMCausalConvTranspose1d() = default;
    VoxCPMCausalConvTranspose1d(int stride, int groups, int rtrim)
        : right_trim(rtrim) {
        conv.stride = stride;
        conv.padding = 0;
        conv.dilation = 1;
        conv.groups = groups;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr) {
        ggml_backend_t target = selected_backend ? selected_backend : backend;
        ggml_tensor* out = conv_transpose1d_lcn_forward(context, conv, input, target);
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

// Build an explicit [T, T, n_heads] causal additive F32 mask (0 on c <= r, -1e9 on c > r).
inline std::vector<float> build_causal_mask(int seq_len, int n_heads) {
    std::vector<float> mask(static_cast<size_t>(seq_len) * seq_len * n_heads, 0.0f);
    for (int r = 0; r < seq_len; ++r) {
        for (int c = r + 1; c < seq_len; ++c) {
            mask[static_cast<size_t>(r) * seq_len + c] = -1e9f;
        }
    }
    const size_t plane = static_cast<size_t>(seq_len) * seq_len;
    for (int h = 1; h < n_heads; ++h) {
        std::memcpy(mask.data() + static_cast<size_t>(h) * plane, mask.data(), plane * sizeof(float));
    }
    return mask;
}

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

        ggml_tensor* q = voxcpm_linear_forward(context, q_proj, x);
        ggml_tensor* k = voxcpm_linear_forward(context, k_proj, x);
        ggml_tensor* v = voxcpm_linear_forward(context, v_proj, x);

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
        return voxcpm_linear_forward(context, o_proj, attn_out);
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
        ggml_tensor* freq_factors,
        ggml_backend_t selected_backend = nullptr,
        ggml_tensor* mask = nullptr
    ) {
        ggml_backend_t target = selected_backend ? selected_backend : backend;
        const int64_t S = x->ne[1];
        const int64_t B = x->ne[2];
        const bool is_2d = (ggml_n_dims(x) <= 2);
        ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
        project_qkv(context, x, position_tensor, freq_factors, q, k, v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        ggml_tensor* attn_out = kv_cache.decode_attention(
            context, layer_idx, q, k, v, position_tensor, valid_length_tensor, scale, target, mask);
        return finish_output(context, attn_out, S, B, is_2d);
    }
};

struct VoxCPMDecoderLayer : public nn::Module<VoxCPMDecoderLayer> {
    VoxCPMRMSNorm& input_layernorm = submodule<VoxCPMRMSNorm>("in_norm");
    VoxCPMAttention& self_attn = submodule<VoxCPMAttention>("self_attn");
    VoxCPMRMSNorm& post_attention_layernorm = submodule<VoxCPMRMSNorm>("post_norm");
    VoxCPMSwiGLU& mlp = submodule<VoxCPMSwiGLU>("mlp");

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
    VoxCPMRMSNorm* norm = nullptr;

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
        norm = &submodule<VoxCPMRMSNorm>("norm", rms_eps);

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
