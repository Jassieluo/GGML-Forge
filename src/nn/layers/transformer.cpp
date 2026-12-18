#include "nn/layers/transformer.h"

#include "ops/builders.h"

#include <stdexcept>

namespace nn {

tensor::Tensor TransformerEncoderLayer::forward(
    const tensor::Tensor& input, const tensor::Tensor& mask) {
    if (!input.defined()) {
        throw std::invalid_argument("nn::TransformerEncoderLayer::forward: input tensor is empty");
    }
    tensor::Context& context = tensor::require_same_context(input, mask);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor x = input;
    if (pre_ln) {
        tensor::Tensor norm_x = norm1.forward(x);
        tensor::Tensor attn_out = self_attn.forward(norm_x, mask);
        x = x + attn_out;

        tensor::Tensor norm_x2 = norm2.forward(x);
        tensor::Tensor ffn_out = ffn.forward(norm_x2);
        x = x + ffn_out;
    } else {
        tensor::Tensor attn_out = self_attn.forward(x, mask);
        x = norm1.forward_residual(x, attn_out);

        tensor::Tensor ffn_out = ffn.forward(x);
        x = norm2.forward_residual(x, ffn_out);
    }
    if (backend()) x = x.pin(backend());
    return x;
}

// DiTBlock

void DiTBlock::enable_cross_attn(int heads, int dim, int kv_heads, float norm_eps) {
    if (!cross_norm.has_value()) {
        cross_norm.emplace(norm_eps);
    } else {
        cross_norm->eps = norm_eps;
    }
    if (!cross_attn.has_value()) {
        cross_attn.emplace(heads, dim, kv_heads);
    } else {
        cross_attn->n_heads = heads;
        cross_attn->n_kv_heads = kv_heads;
        cross_attn->head_dim = dim;
    }
}

void DiTBlock::enable_swiglu() {
    if (!ff_swiglu.has_value()) {
        ff_swiglu.emplace();
    }
}

tensor::Tensor DiTBlock::forward(
    const tensor::Tensor& input,
    const tensor::Tensor& timestep,
    const tensor::Tensor& mask,
    const tensor::Tensor& position,
    const tensor::Tensor& kv_context,
    const tensor::Tensor& cross_mask) {
    if (!input.defined() || !timestep.defined()) {
        throw std::invalid_argument("nn::DiTBlock::forward: input and timestep must not be empty");
    }
    tensor::Context& context = tensor::require_same_context(
        input, timestep, mask, position, kv_context, cross_mask);
    tensor::Context::BackendGuard guard = enter_backend(context);
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);

    AdaLayerNormZero::Output norm_out = attn_norm.forward(input, timestep);
    tensor::Tensor attn_out = attn.forward(norm_out.x_modulated, mask, position);

    const int gate_axis = (input.ndim() == 3) ? 1 : 0;
    tensor::Tensor x = input + attn_out * norm_out.gate_msa.unsqueeze(gate_axis);

    if (cross_attn.has_value() && kv_context.defined()) {
        tensor::Tensor q_normed = cross_norm.has_value() ? cross_norm->forward(x) : x;
        tensor::Tensor ca_out = cross_attn->forward_cross(q_normed, kv_context, cross_mask);
        x = x + ca_out;
    }

    ggml_tensor* norm_x_raw = ggml_ops_ada_ln(
        ctx, x.as_ggml_nd(),
        norm_out.scale_mlp.as_ggml_nd(),
        norm_out.shift_mlp.as_ggml_nd(),
        ff_norm_eps, b);
    if (!norm_x_raw) {
        throw std::runtime_error("nn::DiTBlock::forward: ggml_ops_ada_ln returned nullptr");
    }
    tensor::Tensor norm_x = tensor::Tensor::from_ggml(context, norm_x_raw, x.shape());

    tensor::Tensor ff_out = ff_swiglu.has_value()
        ? ff_swiglu->forward(norm_x)
        : ff.forward(norm_x);

    x = x + ff_out * norm_out.gate_mlp.unsqueeze(gate_axis);
    if (backend()) x = x.pin(backend());
    return x;
}

tensor::Tensor TransformerEncoder::forward(
    const tensor::Tensor& input, const tensor::Tensor& mask) {
    if (!input.defined()) {
        throw std::invalid_argument("nn::TransformerEncoder::forward: input tensor is empty");
    }
    tensor::Context& context = tensor::require_same_context(input, mask);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor x = input;
    for (TransformerEncoderLayer& layer : layers) {
        x = layer.forward(x, mask);
    }
    if (backend()) x = x.pin(backend());
    return x;
}

tensor::Tensor TransformerDecoderLayer::prefill(
    const tensor::Tensor& input, KVCache& cache, const tensor::Tensor& mask) {
    tensor::Context& context = tensor::require_same_context(input, mask);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor attn_out = self_attn.prefill(input, cache, mask);
    tensor::Tensor x = ln1.forward_residual(input, attn_out);
    tensor::Tensor mlp_out = ffn.forward(x);
    x = ln2.forward_residual(x, mlp_out);
    if (backend()) x = x.pin(backend());
    return x;
}

tensor::Tensor TransformerDecoderLayer::decode(
    const tensor::Tensor& input,
    KVCache& cache,
    const tensor::Tensor& position,
    const tensor::Tensor& valid_length) {
    tensor::Context& context = tensor::require_same_context(input, position, valid_length);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor attn_out = self_attn.decode(input, cache, position, valid_length);
    tensor::Tensor x = ln1.forward_residual(input, attn_out);
    x = ln2.forward_residual(x, ffn.forward(x));
    if (backend()) x = x.pin(backend());
    return x;
}

tensor::Tensor TransformerDecoder::prefill(
    const tensor::Tensor& input, KVCache& cache, const tensor::Tensor& mask) {
    tensor::Context& context = tensor::require_same_context(input, mask);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor x = input;
    for (TransformerDecoderLayer& layer : layers) {
        x = layer.prefill(x, cache, mask);
    }
    if (backend()) x = x.pin(backend());
    return x;
}

tensor::Tensor TransformerDecoder::decode(
    const tensor::Tensor& input,
    KVCache& cache,
    const tensor::Tensor& position,
    const tensor::Tensor& valid_length) {
    tensor::Context& context = tensor::require_same_context(input, position, valid_length);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor x = input;
    for (TransformerDecoderLayer& layer : layers) {
        x = layer.decode(x, cache, position, valid_length);
    }
    if (backend()) x = x.pin(backend());
    return x;
}

} // namespace nn
