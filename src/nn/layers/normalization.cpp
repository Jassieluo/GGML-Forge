#include "nn/layers/normalization.h"

#include "nn/functional/normalization.h"
#include "ops/builders.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace nn {
namespace {

tensor::Tensor finish_norm_tensor(
    tensor::Context& context, ggml_tensor* out, tensor::Shape pt_shape, ggml_backend_t b) {
    tensor::Tensor result = tensor::Tensor::from_ggml(context, out, std::move(pt_shape));
    if (b) {
        result = result.pin(b);
    }
    return result;
}

ggml_tensor* as_trailing_dim_raw(const tensor::Tensor& input, const char* layer) {
    if (!input.defined()) {
        throw std::invalid_argument(std::string(layer) + ": input tensor is empty");
    }
    return (input.ndim() <= 1)
        ? input.as_ggml_1d()
        : input.flatten(0, -2).as_ggml_2d();
}

} // namespace

tensor::Tensor LayerNorm::forward(const tensor::Tensor& input) {
    ggml_tensor* x_raw = as_trailing_dim_raw(input, "nn::LayerNorm::forward");
    tensor::Context& context = tensor::require_context(input);
    ggml_tensor* out = functional::detail::layer_norm(
        context.native_handle(), x_raw,
        gamma.local_tensor(), beta.local_tensor(), eps, resolve_backend(context));
    if (!out) throw std::runtime_error("nn::LayerNorm::forward returned nullptr");
    return finish_norm_tensor(context, out, input.shape(), backend());
}

tensor::Tensor LayerNorm::forward_residual(
    const tensor::Tensor& input, const tensor::Tensor& residual) {
    if (!input.defined() || !residual.defined()) {
        throw std::invalid_argument("nn::LayerNorm::forward_residual: input and residual must not be empty");
    }
    tensor::Context& context = tensor::require_same_context(input, residual);
    if (input.shape() != residual.shape()) {
        throw std::invalid_argument("nn::LayerNorm::forward_residual: input and residual shapes must match");
    }
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    ggml_tensor* x_raw = as_trailing_dim_raw(input, "nn::LayerNorm::forward_residual");
    ggml_tensor* r_raw = as_trailing_dim_raw(residual, "nn::LayerNorm::forward_residual");
    ggml_tensor* gamma_t = gamma.local_tensor();
    ggml_tensor* beta_t = beta.local_tensor();
    ggml_tensor* out = nullptr;
    if (gamma_t && beta_t) {
        out = ggml_ops_fused_norm_act(
            ctx, x_raw, gamma_t, beta_t, r_raw, eps, ggml_ops_gate_activation::identity, target);
    }
    if (!out) {
        ggml_tensor* summed = r_raw ? ggml_add(ctx, x_raw, r_raw) : x_raw;
        out = functional::detail::layer_norm(ctx, summed, gamma_t, beta_t, eps, target);
    }
    if (!out) throw std::runtime_error("nn::LayerNorm::forward_residual returned nullptr");
    return finish_norm_tensor(context, out, input.shape(), backend());
}

tensor::Tensor InstanceNorm::forward(const tensor::Tensor& input) {
    if (!input.defined() || input.ndim() < 3) {
        throw std::invalid_argument("nn::InstanceNorm::forward: expected [B, C, *spatial] with rank >= 3");
    }
    tensor::Context& context = tensor::require_context(input);
    tensor::Tensor flat3d = input.flatten(2, -1);
    ggml_tensor* out = ggml_ops_instance_norm(
        context.native_handle(), flat3d.as_ggml_3d(),
        gamma.local_tensor(), beta.local_tensor(), eps, resolve_backend(context));
    if (!out) throw std::runtime_error("nn::InstanceNorm::forward returned nullptr");
    return finish_norm_tensor(context, out, input.shape(), backend());
}

tensor::Tensor AdaLN::forward(
    const tensor::Tensor& input,
    const tensor::Tensor& scale,
    const tensor::Tensor& shift) {
    if (!input.defined() || !scale.defined() || !shift.defined()) {
        throw std::invalid_argument("nn::AdaLN::forward: input, scale, and shift must not be empty");
    }
    tensor::Context& context = tensor::require_same_context(input, scale, shift);
    ggml_tensor* out = ggml_ops_ada_ln(
        context.native_handle(), input.as_ggml_nd(), scale.as_ggml_nd(),
        shift.as_ggml_nd(), eps, resolve_backend(context));
    if (!out) throw std::runtime_error("nn::AdaLN::forward returned nullptr");
    return finish_norm_tensor(context, out, input.shape(), backend());
}

AdaLayerNormZero::Output AdaLayerNormZero::forward(
    const tensor::Tensor& input, const tensor::Tensor& embedding) {
    if (!input.defined() || !embedding.defined()) {
        throw std::invalid_argument("nn::AdaLayerNormZero::forward: input and embedding must not be empty");
    }
    tensor::Context& context = tensor::require_same_context(input, embedding);
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    const tensor::Tensor activated = embedding.silu();
    tensor::Tensor proj_t;
    {
        tensor::Context::BackendGuard guard = enter_backend(context);
        proj_t = linear.forward(activated);
    }
    ggml_tensor* projection = proj_t.as_ggml_2d();
    const int64_t dimension = projection->ne[0] / 6;
    const int64_t batch = projection->ne[1];
    const size_t element_size = ggml_element_size(projection);
    const size_t row_stride = projection->nb[1];
    auto view = [&](int index) -> ggml_tensor* {
        ggml_tensor* slice = ggml_view_2d(
            ctx, projection, dimension, batch, row_stride,
            static_cast<size_t>(index) * dimension * element_size);
        return (batch > 1 || !ggml_is_contiguous(slice)) ? ggml_cont(ctx, slice) : slice;
    };
    ggml_tensor* shift_msa = view(0);
    ggml_tensor* scale_msa = view(1);
    ggml_tensor* gate_msa = view(2);
    ggml_tensor* shift_mlp = view(3);
    ggml_tensor* scale_mlp = view(4);
    ggml_tensor* gate_mlp = view(5);
    ggml_tensor* modulated = ggml_ops_ada_ln(
        ctx, input.as_ggml_nd(), scale_msa, shift_msa, eps, target);
    if (!modulated) {
        throw std::runtime_error("nn::AdaLayerNormZero::forward: ggml_ops_ada_ln returned nullptr");
    }

    tensor::Shape mod_shape = embedding.shape();
    mod_shape.back() = dimension;
    Output result{
        finish_norm_tensor(context, modulated, input.shape(), backend()),
        finish_norm_tensor(context, gate_msa, mod_shape, backend()),
        finish_norm_tensor(context, shift_mlp, mod_shape, backend()),
        finish_norm_tensor(context, scale_mlp, mod_shape, backend()),
        finish_norm_tensor(context, gate_mlp, mod_shape, backend()),
    };
    return result;
}

tensor::Tensor RMSNorm::forward(const tensor::Tensor& input) {
    ggml_tensor* x_raw = as_trailing_dim_raw(input, "nn::RMSNorm::forward");
    tensor::Context& context = tensor::require_context(input);
    ggml_tensor* out = functional::detail::rms_norm(
        context.native_handle(), x_raw,
        weight.tensor(), eps);
    if (!out) throw std::runtime_error("nn::RMSNorm::forward returned nullptr");
    return finish_norm_tensor(context, out, input.shape(), backend());
}

tensor::Tensor LayerScale::forward(const tensor::Tensor& input) {
    if (!input.defined()) {
        throw std::invalid_argument("nn::LayerScale::forward: input tensor is empty");
    }
    tensor::Context& context = tensor::require_context(input);
    ggml_tensor* w = gamma.tensor();
    const int64_t dim = w->ne[0];
    if (input.size(-1) != dim && input.ndim() >= 2 && input.size(1) == dim) {
        tensor::Shape s_shape(static_cast<size_t>(input.ndim()), 1);
        s_shape[1] = dim;
        tensor::Tensor scale = tensor::Tensor::from_ggml(context, w, {dim}).reshape(std::move(s_shape));
        tensor::Tensor res = input * scale;
        if (backend()) res = res.pin(backend());
        return res;
    }
    ggml_context* ctx = context.native_handle();
    ggml_tensor* raw = as_trailing_dim_raw(input, "nn::LayerScale::forward");
    ggml_tensor* s = w;
    if (raw->ne[0] != dim && raw->ne[1] == dim) {
        s = ggml_reshape_2d(ctx, w, 1, dim);
    }
    ggml_tensor* out = ggml_mul(ctx, raw, s);
    return finish_norm_tensor(context, out, input.shape(), backend());
}

tensor::Tensor GroupNorm::forward(const tensor::Tensor& input) {
    if (!input.defined() || input.ndim() < 2) {
        throw std::invalid_argument("nn::GroupNorm::forward: expected [B, C, *spatial] with rank >= 2");
    }
    tensor::Context& context = tensor::require_context(input);
    tensor::Tensor bcl = (input.ndim() == 2) ? input.unsqueeze(-1) : input.flatten(2, -1);
    ggml_tensor* raw = bcl.as_ggml_3d();
    const int64_t L = raw->ne[0];
    const int64_t C = raw->ne[1];
    const int64_t B = std::max<int64_t>(1, raw->ne[2]);
    ggml_context* ctx = context.native_handle();
    ggml_tensor* x4 = ggml_reshape_4d(ctx, raw, L, 1, C, B);
    ggml_tensor* out = functional::detail::group_norm(
        ctx, x4, num_groups, weight.local_tensor(), bias.local_tensor(), eps);
    if (!out) throw std::runtime_error("nn::GroupNorm::forward returned nullptr");
    return finish_norm_tensor(context, out, input.shape(), backend());
}

tensor::Tensor AdaIN1d::forward(
    const tensor::Tensor& x_bcl, const tensor::Tensor& style) {
    if (!x_bcl.defined() || !style.defined()) {
        throw std::invalid_argument("nn::AdaIN1d::forward: x_bcl and style must not be empty");
    }
    if (x_bcl.ndim() != 2 && x_bcl.ndim() != 3) {
        throw std::invalid_argument("nn::AdaIN1d::forward: expected [C, L] or [B, C, L]");
    }
    tensor::Context& context = tensor::require_same_context(x_bcl, style);
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    ggml_tensor* x_raw = (x_bcl.ndim() == 3) ? x_bcl.as_ggml_3d() : x_bcl.as_ggml_2d();
    const int64_t C = x_raw->ne[1];
    tensor::Tensor style_2d = (style.ndim() == 1) ? style.unsqueeze(0) : style;
    tensor::Tensor h_t;
    {
        tensor::Context::BackendGuard guard = enter_backend(context);
        h_t = fc.forward(style_2d);
    }
    ggml_tensor* h = h_t.as_ggml_2d();
    const int64_t B = std::max<int64_t>(1, h->ne[1]);
    const size_t eb = ggml_element_size(h);

    ggml_tensor* g = (B == 1)
        ? ggml_reshape_1d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, h, C, 1, h->nb[1], 0)), C)
        : ggml_cont(ctx, ggml_view_2d(ctx, h, C, B, h->nb[1], 0));
    ggml_tensor* b = (B == 1)
        ? ggml_reshape_1d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, h, C, 1, h->nb[1], static_cast<size_t>(C) * eb)), C)
        : ggml_cont(ctx, ggml_view_2d(ctx, h, C, B, h->nb[1], static_cast<size_t>(C) * eb));
    ggml_tensor* ones = (B == 1)
        ? context.constant<float>("adain1d.ones", {C}, std::vector<float>(static_cast<size_t>(C), 1.0f)).raw()
        : context.constant<float>("adain1d.ones_b", {B, C}, std::vector<float>(static_cast<size_t>(B * C), 1.0f)).raw();
    if (ones->type != g->type) {
        ones = ggml_cast(ctx, ones, g->type);
    }
    ggml_tensor* scale = ggml_add(ctx, g, ones);
    ggml_tensor* out = ggml_ops_instance_norm(ctx, x_raw, scale, b, eps, target);
    if (!out) {
        throw std::runtime_error("nn::AdaIN1d::forward: ggml_ops_instance_norm returned nullptr");
    }
    return finish_norm_tensor(context, out, x_bcl.shape(), backend());
}

} // namespace nn
