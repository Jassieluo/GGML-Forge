#include "nn/layers/normalization.h"

#include "nn/core/context.h"
#include "nn/functional/normalization.h"
#include "ops/ops.h"

namespace nn {

ggml_tensor* LayerNorm::forward(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    return functional::layer_norm(
        ctx, input, gamma.local_tensor(), beta.local_tensor(), eps, target);
}

ggml_tensor* LayerNorm::forward_residual(
    Context& context, ggml_tensor* input, ggml_tensor* residual
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    ggml_tensor* gamma_t = gamma.local_tensor();
    ggml_tensor* beta_t = beta.local_tensor();
    // The fused builder requires both affine tensors; without them compose the
    // same graph the un-fused path always produced.
    if (gamma_t && beta_t) {
        ggml_tensor* fused = ggml_ops_fused_norm_act(
            ctx, input, gamma_t, beta_t, residual, eps,
            ggml_ops_gate_activation::identity, target);
        if (fused) return fused;
    }
    ggml_tensor* summed = residual ? ggml_add(ctx, input, residual) : input;
    return functional::layer_norm(ctx, summed, gamma_t, beta_t, eps, target);
}

ggml_tensor* InstanceNorm::forward(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    return ggml_ops_instance_norm(
        ctx, input, gamma.local_tensor(), beta.local_tensor(), eps, target);
}

ggml_tensor* AdaLN::forward(
    Context& context, ggml_tensor* input, ggml_tensor* scale, ggml_tensor* shift
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    return ggml_ops_ada_ln(ctx, input, scale, shift, eps, target);
}

AdaLayerNormZero::Output AdaLayerNormZero::forward(
    Context& context, ggml_tensor* input, ggml_tensor* embedding
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    ggml_tensor* projection = linear.forward(context, ggml_silu(ctx, embedding));
    const int64_t dimension = projection->ne[0] / 6;
    const int64_t batch = projection->ne[1];
    const size_t element_size = ggml_element_size(projection);
    const size_t row_stride = projection->nb[1];
    auto view = [&](int index) {
        return ggml_view_2d(
            ctx, projection, dimension, batch, row_stride,
            static_cast<size_t>(index) * dimension * element_size);
    };
    ggml_tensor* shift_msa = view(0);
    ggml_tensor* scale_msa = view(1);
    ggml_tensor* gate_msa = view(2);
    ggml_tensor* shift_mlp = view(3);
    ggml_tensor* scale_mlp = view(4);
    ggml_tensor* gate_mlp = view(5);
    ggml_tensor* modulated = ggml_ops_ada_ln(
        ctx, input, scale_msa, shift_msa, eps, target);
    return {modulated, gate_msa, shift_mlp, scale_mlp, gate_mlp};
}

ggml_tensor* RMSNorm::forward(Context& context, ggml_tensor* input) {
    return functional::rms_norm(context.native_handle(), input, weight.tensor(), eps);
}

ggml_tensor* LayerScale::forward(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* w = gamma.tensor();
    ggml_tensor* s = w;
    if (input->ne[0] != w->ne[0] && input->ne[1] == w->ne[0]) {
        s = ggml_reshape_2d(ctx, w, 1, w->ne[0]);
    }
    return ggml_mul(ctx, input, s);
}

} // namespace nn
