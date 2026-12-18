#include "nn/layers/transformer.h"

#include "nn/core/context.h"
#include "ops/ops.h"

#include <stdexcept>

namespace nn {

struct ggml_tensor* TransformerEncoderLayer::forward(
    Context& context,
    struct ggml_tensor* x,
    struct ggml_tensor* mask
) {
    ggml_context* ctx = context.native_handle();
    if (pre_ln) {
        // Pre-LN: x = x + Attention(LN1(x))
        struct ggml_tensor* norm_x = norm1.forward(context, x);
        struct ggml_tensor* attn_out = self_attn.forward(context, norm_x, mask);
        x = ggml_add(ctx, x, attn_out);

        // x = x + FFN(LN2(x))
        struct ggml_tensor* norm_x2 = norm2.forward(context, x);
        struct ggml_tensor* ffn_out = ffn.forward(context, norm_x2);
        x = ggml_add(ctx, x, ffn_out);
    } else {
        // Post-LN: x = LN1(x + Attention(x)), residual add fused into the norm
        struct ggml_tensor* attn_out = self_attn.forward(context, x, mask);
        x = norm1.forward_residual(context, x, attn_out);

        // x = LN2(x + FFN(x))
        struct ggml_tensor* ffn_out = ffn.forward(context, x);
        x = norm2.forward_residual(context, x, ffn_out);
    }
    return x;
}

// DiTBlock

void DiTBlock::enable_cross_attn(int heads, int dim, int kv_heads, float norm_eps) {
    if (!cross_norm) {
        cross_norm = &submodule<LayerNorm>("cross_norm");
    }
    if (!cross_attn) {
        cross_attn = &submodule<MultiHeadAttention>("cross_attn");
    }
    cross_norm->eps = norm_eps;
    cross_attn->n_heads = heads;
    cross_attn->n_kv_heads = kv_heads;
    cross_attn->head_dim = dim;
}

void DiTBlock::enable_swiglu() {
    if (!ff_swiglu) {
        ff_swiglu = &submodule<SwiGLU>("ff_swiglu");
    }
}

struct ggml_tensor* DiTBlock::forward(
    Context& context,
    struct ggml_tensor* x,
    struct ggml_tensor* t,
    struct ggml_tensor* mask,
    struct ggml_tensor* pos_tensor,
    struct ggml_tensor* kv_context,
    struct ggml_tensor* cross_mask
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);
    // 1. Attention Norm & Modulation
    AdaLayerNormZero::Output norm_out = attn_norm.forward(context, x, t);

    // 2. Self-Attention
    struct ggml_tensor* attn_out = attn.forward(context, norm_out.x_modulated, mask, pos_tensor);

    // 3. Process attention output for input x: x = x + gate_msa.unsqueeze(1) * attn_output
    const int64_t C = attn_out->ne[0];
    const int64_t B = attn_out->ne[2];
    struct ggml_tensor* gate_msa_reshaped = ggml_reshape_3d(ctx, norm_out.gate_msa, C, 1, B);
    struct ggml_tensor* scaled_attn = ggml_mul(ctx, attn_out, gate_msa_reshaped);
    x = ggml_add(ctx, x, scaled_attn);

    // 4. Optional Cross-Attention
    if (cross_attn && kv_context) {
        ggml_tensor* q_normed = cross_norm ? cross_norm->forward(context, x) : x;
        ggml_tensor* ca_out = cross_attn->forward_cross(context, q_normed, kv_context, cross_mask);
        x = ggml_add(ctx, x, ca_out);
    }

    // 5. MLP Norm & Modulation: norm = LayerNorm(x) * (1 + scale_mlp) + shift_mlp
    struct ggml_tensor* norm_x = ggml_ops_ada_ln(
        ctx, x, norm_out.scale_mlp, norm_out.shift_mlp, ff_norm_eps, b);
    if (!norm_x) {
        throw std::runtime_error("nn::DiTBlock::forward: ggml_ops_ada_ln returned nullptr");
    }

    // 6. FeedForward (standard 2-layer FFN or SwiGLU)
    struct ggml_tensor* ff_out = ff_swiglu
        ? ff_swiglu->forward(context, norm_x)
        : ff.forward(context, norm_x);

    // 7. Process FeedForward output: x = x + gate_mlp.unsqueeze(1) * ff_output
    struct ggml_tensor* gate_mlp_reshaped = ggml_reshape_3d(ctx, norm_out.gate_mlp, C, 1, B);
    struct ggml_tensor* scaled_ff = ggml_mul(ctx, ff_out, gate_mlp_reshaped);
    x = ggml_add(ctx, x, scaled_ff);

    return x;
}

struct ggml_tensor* TransformerEncoder::forward(
    Context& context,
    struct ggml_tensor* x,
    struct ggml_tensor* mask
) {
    for (auto& layer : layers) {
        x = layer.forward(context, x, mask);
    }
    return x;
}

struct ggml_tensor* TransformerDecoderLayer::prefill(
    Context& context,
    struct ggml_tensor* x,
    KVCache& cache,
    struct ggml_tensor* mask
) {
    struct ggml_tensor* attn_out = self_attn.prefill(context, x, cache, mask);
    x = ln1.forward_residual(context, x, attn_out);

    struct ggml_tensor* mlp_out = ffn(context, x);
    x = ln2.forward_residual(context, x, mlp_out);

    return x;
}

struct ggml_tensor* TransformerDecoder::prefill(
    Context& context,
    struct ggml_tensor* x,
    KVCache& cache,
    struct ggml_tensor* mask
) {
    for (auto& layer : layers) {
        x = layer.prefill(context, x, cache, mask);
    }
    return x;
}

struct ggml_tensor* TransformerDecoderLayer::decode(
    Context& context,
    ggml_tensor* x,
    KVCache& cache,
    ggml_tensor* position,
    ggml_tensor* valid_length
) {
    ggml_tensor* attn_out = self_attn.decode(context, x, cache, position, valid_length);
    x = ln1.forward_residual(context, x, attn_out);
    x = ln2.forward_residual(context, x, ffn(context, x));
    return x;
}

struct ggml_tensor* TransformerDecoder::decode(
    Context& context,
    ggml_tensor* x,
    KVCache& cache,
    ggml_tensor* position,
    ggml_tensor* valid_length
) {
    for (auto& layer : layers) {
        x = layer.decode(context, x, cache, position, valid_length);
    }
    return x;
}

} // namespace nn
