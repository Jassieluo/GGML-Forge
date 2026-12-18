#include "nn/functional/activation.h"

#include "ops/builders.h"

#include <stdexcept>

namespace nn::functional {
namespace detail {

ggml_tensor* mish(ggml_context* ctx, ggml_tensor* x, ggml_backend_t backend) {
    return ggml_ops_mish(ctx, x, backend);
}

ggml_tensor* swiglu(ggml_context* ctx, ggml_tensor* input, int axis) {
    return ggml_ops_gated_activation(ctx, input, ggml_ops_gate_activation::silu, axis);
}

ggml_tensor* geglu(ggml_context* ctx, ggml_tensor* input, int axis) {
    return ggml_ops_gated_activation(ctx, input, ggml_ops_gate_activation::gelu, axis);
}

ggml_tensor* reglu(ggml_context* ctx, ggml_tensor* input, int axis) {
    return ggml_ops_gated_activation(ctx, input, ggml_ops_gate_activation::relu, axis);
}

ggml_tensor* gated_tanh_sigmoid(
    ggml_context* ctx, ggml_tensor* x, int channels, ggml_backend_t backend) {
    return ggml_ops_gated_tanh_sigmoid(ctx, x, channels, backend);
}

} // namespace detail

namespace {

int normalize_pt_dim(int ndim, int dim) {
    int normalized = dim < 0 ? ndim + dim : dim;
    if (normalized < 0 || normalized >= ndim) {
        throw std::out_of_range("nn::F gated activation dim out of range");
    }
    return normalized;
}

tensor::Tensor apply_gated(
    const tensor::Tensor& x,
    int dim,
    ggml_tensor* (*op)(ggml_context*, ggml_tensor*, int)) {
    if (!x.defined() || x.ndim() < 1) {
        throw std::invalid_argument("nn::F gated activation input tensor is empty");
    }
    tensor::Context& ctx = tensor::require_context(x);
    const int d = normalize_pt_dim(x.ndim(), dim);
    const int ggml_axis = (x.ndim() <= 4) ? (x.ndim() - 1 - d) : -1;
    tensor::Tensor work = x;
    if (x.ndim() > 4 && d != x.ndim() - 1) {
        work = x.transpose(d, x.ndim() - 1).contiguous();
    }
    ggml_tensor* raw = (work.ndim() > 4) ? work.flatten(0, -2).as_ggml_2d() : work.as_ggml_nd();
    const int resolved_axis = (ggml_axis >= 0) ? ggml_axis : 0;
    ggml_tensor* out = op(ctx.native_handle(), raw, resolved_axis);
    if (!out) throw std::runtime_error("nn::F gated activation op returned nullptr");

    tensor::Shape out_shape = work.shape();
    const int target_d = (work.ndim() > 4) ? (work.ndim() - 1) : d;
    out_shape[static_cast<size_t>(target_d)] /= 2;
    tensor::Tensor res = tensor::Tensor::from_ggml(ctx, out, std::move(out_shape));
    if (x.ndim() > 4 && d != x.ndim() - 1) {
        res = res.transpose(d, x.ndim() - 1).contiguous();
    }
    return res;
}

} // namespace

tensor::Tensor mish(const tensor::Tensor& x) {
    if (!x.defined()) throw std::invalid_argument("nn::F::mish: input tensor is empty");
    tensor::Context& ctx = tensor::require_context(x);
    ggml_tensor* raw = x.as_ggml_1d();
    ggml_tensor* out = detail::mish(ctx.native_handle(), raw, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::mish returned nullptr");
    return tensor::Tensor::from_ggml(ctx, out, x.shape());
}

tensor::Tensor gated_tanh_sigmoid(const tensor::Tensor& x, int channels) {
    if (!x.defined() || x.ndim() < 1 || x.size(-1) != 2 * channels) {
        throw std::invalid_argument("nn::F::gated_tanh_sigmoid: expected last dim == 2 * channels");
    }
    tensor::Context& ctx = tensor::require_context(x);
    ggml_tensor* raw = (x.ndim() > 4) ? x.flatten(0, -2).as_ggml_2d() : x.as_ggml_nd();
    ggml_tensor* out = detail::gated_tanh_sigmoid(ctx.native_handle(), raw, channels, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::gated_tanh_sigmoid returned nullptr");
    tensor::Shape out_shape = x.shape();
    out_shape.back() = channels;
    return tensor::Tensor::from_ggml(ctx, out, std::move(out_shape));
}

tensor::Tensor alias_free_activation1d(
    const tensor::Tensor& x,
    ggml_tensor* up_filter,
    ggml_tensor* down_filter,
    ggml_tensor* alpha,
    ggml_tensor* beta) {
    if (!x.defined() || (x.ndim() != 2 && x.ndim() != 3)) {
        throw std::invalid_argument("nn::F::alias_free_activation1d: expected [C, L] or [B, C, L]");
    }
    tensor::Context& ctx = tensor::require_context(x);
    ggml_tensor* raw = (x.ndim() == 3) ? x.as_ggml_3d() : x.as_ggml_2d();
    ggml_tensor* out = detail::alias_free_activation1d(
        ctx.native_handle(), raw, up_filter, down_filter, alpha, beta, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::alias_free_activation1d returned nullptr");
    return tensor::Tensor::from_ggml(ctx, out, x.shape());
}

tensor::Tensor swiglu(const tensor::Tensor& x, int dim) {
    return apply_gated(x, dim, detail::swiglu);
}

tensor::Tensor geglu(const tensor::Tensor& x, int dim) {
    return apply_gated(x, dim, detail::geglu);
}

tensor::Tensor reglu(const tensor::Tensor& x, int dim) {
    return apply_gated(x, dim, detail::reglu);
}

} // namespace nn::functional
