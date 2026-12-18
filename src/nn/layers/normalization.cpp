#include "nn/layers/normalization.h"

#include "nn/core/context.h"
#include "nn/functional/normalization.h"
#include "ops/ops.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace nn {

ggml_tensor* LayerNorm::forward(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    ggml_tensor* out = functional::layer_norm(
        ctx, input, gamma.local_tensor(), beta.local_tensor(), eps, target);
    if (!out) {
        throw std::runtime_error("nn::LayerNorm::forward returned nullptr");
    }
    return out;
}

ggml_tensor* LayerNorm::forward_residual(
    Context& context, ggml_tensor* input, ggml_tensor* residual
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    ggml_tensor* gamma_t = gamma.local_tensor();
    ggml_tensor* beta_t = beta.local_tensor();
    // The fused op requires both affine tensors; without them compose the
    // same graph the un-fused path always produced.
    if (gamma_t && beta_t) {
        ggml_tensor* fused = ggml_ops_fused_norm_act(
            ctx, input, gamma_t, beta_t, residual, eps,
            ggml_ops_gate_activation::identity, target);
        if (fused) return fused;
    }
    ggml_tensor* summed = residual ? ggml_add(ctx, input, residual) : input;
    ggml_tensor* out = functional::layer_norm(ctx, summed, gamma_t, beta_t, eps, target);
    if (!out) {
        throw std::runtime_error("nn::LayerNorm::forward_residual returned nullptr");
    }
    return out;
}

ggml_tensor* InstanceNorm::forward(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    ggml_tensor* out = ggml_ops_instance_norm(
        ctx, input, gamma.local_tensor(), beta.local_tensor(), eps, target);
    if (!out) {
        throw std::runtime_error("nn::InstanceNorm::forward returned nullptr");
    }
    return out;
}

ggml_tensor* AdaLN::forward(
    Context& context, ggml_tensor* input, ggml_tensor* scale, ggml_tensor* shift
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    ggml_tensor* out = ggml_ops_ada_ln(ctx, input, scale, shift, eps, target);
    if (!out) {
        throw std::runtime_error("nn::AdaLN::forward returned nullptr");
    }
    return out;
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
        ggml_tensor* slice = ggml_view_2d(
            ctx, projection, dimension, batch, row_stride,
            static_cast<size_t>(index) * dimension * element_size);
        // ops_validate_affine_norm requires contiguous scale/shift tensors; when batch > 1,
        // row_stride skips across the 5 sibling slices so make each slice contiguous.
        return (batch > 1 || !ggml_is_contiguous(slice)) ? ggml_cont(ctx, slice) : slice;
    };
    ggml_tensor* shift_msa = view(0);
    ggml_tensor* scale_msa = view(1);
    ggml_tensor* gate_msa = view(2);
    ggml_tensor* shift_mlp = view(3);
    ggml_tensor* scale_mlp = view(4);
    ggml_tensor* gate_mlp = view(5);
    ggml_tensor* modulated = ggml_ops_ada_ln(
        ctx, input, scale_msa, shift_msa, eps, target);
    if (!modulated) {
        throw std::runtime_error("nn::AdaLayerNormZero::forward: ggml_ops_ada_ln returned nullptr");
    }
    return {modulated, gate_msa, shift_mlp, scale_mlp, gate_mlp};
}

ggml_tensor* RMSNorm::forward(Context& context, ggml_tensor* input) {
    ggml_tensor* out = functional::rms_norm(context.native_handle(), input, weight.tensor(), eps);
    if (!out) {
        throw std::runtime_error("nn::RMSNorm::forward returned nullptr");
    }
    return out;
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

ggml_tensor* GroupNorm::forward_2d(Context& context, ggml_tensor* input_whcn) {
    if (!input_whcn) {
        throw std::invalid_argument("nn::GroupNorm::forward_2d: input must not be null");
    }
    ggml_context* ctx = context.native_handle();
    ggml_tensor* out = functional::group_norm(
        ctx, input_whcn, num_groups, weight.local_tensor(), bias.local_tensor(), eps);
    if (!out) {
        throw std::runtime_error(
            "nn::GroupNorm::forward_2d returned nullptr (C=" +
            std::to_string(input_whcn->ne[2]) + ", groups=" + std::to_string(num_groups) + ")");
    }
    return out;
}

ggml_tensor* GroupNorm::forward_1d(Context& context, ggml_tensor* input_lcn) {
    if (!input_lcn) {
        throw std::invalid_argument("nn::GroupNorm::forward_1d: input must not be null");
    }
    ggml_context* ctx = context.native_handle();
    const int n_dims = ggml_n_dims(input_lcn);
    const int64_t L = input_lcn->ne[0];
    const int64_t C = input_lcn->ne[1];
    const int64_t B = std::max<int64_t>(1, input_lcn->ne[2]);
    ggml_tensor* x4 = ggml_reshape_4d(ctx, ggml_is_contiguous(input_lcn) ? input_lcn : ggml_cont(ctx, input_lcn), L, 1, C, B);
    ggml_tensor* out = functional::group_norm(
        ctx, x4, num_groups, weight.local_tensor(), bias.local_tensor(), eps);
    if (!out) {
        throw std::runtime_error(
            "nn::GroupNorm::forward_1d returned nullptr (C=" +
            std::to_string(C) + ", groups=" + std::to_string(num_groups) + ")");
    }
    return (n_dims <= 2 && B == 1)
        ? ggml_reshape_2d(ctx, out, L, C)
        : ggml_reshape_3d(ctx, out, L, C, B);
}

ggml_tensor* GroupNorm::forward(Context& context, ggml_tensor* input) {
    if (!input) {
        throw std::invalid_argument("nn::GroupNorm::forward: input must not be null");
    }
    const int n_dims = ggml_n_dims(input);
    if (n_dims == 4) {
        return forward_2d(context, input);
    }
    if (n_dims == 2) {
        return forward_1d(context, input);
    }
    // 3D: if channels fit in ne[1] cleanly with groups while ne[2] does not, treat as [L, C, B]; else [W, H, C].
    const bool looks_1d_batched = (input->ne[1] % num_groups == 0) && (input->ne[2] % num_groups != 0);
    return looks_1d_batched ? forward_1d(context, input) : forward_2d(context, input);
}

ggml_tensor* AdaIN1d::forward(Context& context, ggml_tensor* x_lcn, ggml_tensor* style) {
    if (!x_lcn || !style) {
        throw std::invalid_argument("nn::AdaIN1d::forward: x_lcn and style must not be null");
    }
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    const int64_t C = x_lcn->ne[1];
    ggml_tensor* style_2d = (ggml_n_dims(style) <= 1) ? ggml_reshape_2d(ctx, style, style->ne[0], 1) : style;
    ggml_tensor* h = fc.forward(context, style_2d); // [2*C, B]
    const int64_t B = std::max<int64_t>(1, h->ne[1]);
    const size_t eb = ggml_element_size(h);

    ggml_tensor* gamma = (B == 1)
        ? ggml_reshape_1d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, h, C, 1, h->nb[1], 0)), C)
        : ggml_cont(ctx, ggml_view_2d(ctx, h, C, B, h->nb[1], 0));
    ggml_tensor* beta = (B == 1)
        ? ggml_reshape_1d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, h, C, 1, h->nb[1], static_cast<size_t>(C) * eb)), C)
        : ggml_cont(ctx, ggml_view_2d(ctx, h, C, B, h->nb[1], static_cast<size_t>(C) * eb));
    ggml_tensor* ones = (B == 1)
        ? context.constant<float>(
              "adain1d.ones", {C}, nn::data::copy(std::vector<float>(static_cast<size_t>(C), 1.0f)))
        : context.constant<float>(
              "adain1d.ones_b", {C, B}, nn::data::copy(std::vector<float>(static_cast<size_t>(C * B), 1.0f)));
    if (ones->type != gamma->type) {
        ones = ggml_cast(ctx, ones, gamma->type);
    }
    ggml_tensor* scale = ggml_add(ctx, gamma, ones);
    ggml_tensor* out = ggml_ops_instance_norm(ctx, x_lcn, scale, beta, eps, target);
    if (!out) {
        throw std::runtime_error("nn::AdaIN1d::forward: ggml_ops_instance_norm returned nullptr");
    }
    return out;
}

} // namespace nn
