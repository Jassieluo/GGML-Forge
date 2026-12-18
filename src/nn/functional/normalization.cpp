#include "nn/functional/normalization.h"

#include "ops/builders.h"

#include <stdexcept>

namespace nn::functional {
namespace detail {

ggml_tensor* layer_norm(
    ggml_context* ctx, ggml_tensor* input, ggml_tensor* gamma,
    ggml_tensor* beta, float epsilon, ggml_backend_t backend) {
    if (gamma && beta) {
        return ggml_ops_layer_norm(ctx, input, gamma, beta, epsilon, backend);
    }
    ggml_tensor* normed = ggml_norm(ctx, input, epsilon);
    if (gamma) normed = ggml_mul(ctx, normed, gamma);
    if (beta) normed = ggml_add(ctx, normed, beta);
    return normed;
}

ggml_tensor* rms_norm(ggml_context* ctx, ggml_tensor* input, ggml_tensor* weight, float epsilon) {
    return ggml_ops_rms_norm(ctx, input, weight, epsilon);
}

ggml_tensor* group_norm(
    ggml_context* ctx, ggml_tensor* input, int groups,
    ggml_tensor* weight, ggml_tensor* bias, float epsilon) {
    return ggml_ops_group_norm(ctx, input, groups, weight, bias, epsilon);
}

ggml_tensor* l2_normalize(ggml_context* ctx, ggml_tensor* input, int axis, float epsilon) {
    return ggml_ops_l2_normalize(ctx, input, axis, epsilon);
}

} // namespace detail

tensor::Tensor layer_norm(
    const tensor::Tensor& x,
    const tensor::Tensor& gamma,
    const tensor::Tensor& beta,
    float eps) {
    if (!x.defined()) throw std::invalid_argument("nn::F::layer_norm: input tensor is empty");
    tensor::Context& ctx = tensor::require_same_context(x, gamma, beta);
    ggml_tensor* raw = (x.ndim() <= 1) ? x.as_ggml_1d() : x.flatten(0, -2).as_ggml_2d();
    ggml_tensor* out = detail::layer_norm(
        ctx.native_handle(), raw,
        gamma.defined() ? gamma.as_ggml_1d() : nullptr,
        beta.defined() ? beta.as_ggml_1d() : nullptr,
        eps, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::layer_norm returned nullptr");
    return tensor::Tensor::from_ggml(ctx, out, x.shape());
}

tensor::Tensor rms_norm(
    const tensor::Tensor& x,
    const tensor::Tensor& weight,
    float eps) {
    if (!x.defined()) throw std::invalid_argument("nn::F::rms_norm: input tensor is empty");
    tensor::Context& ctx = tensor::require_same_context(x, weight);
    ggml_tensor* raw = (x.ndim() <= 1) ? x.as_ggml_1d() : x.flatten(0, -2).as_ggml_2d();
    ggml_tensor* out = detail::rms_norm(
        ctx.native_handle(), raw, weight.defined() ? weight.as_ggml_1d() : nullptr, eps);
    if (!out) throw std::runtime_error("nn::F::rms_norm returned nullptr");
    return tensor::Tensor::from_ggml(ctx, out, x.shape());
}

tensor::Tensor group_norm(
    const tensor::Tensor& x,
    int groups,
    const tensor::Tensor& weight,
    const tensor::Tensor& bias,
    float eps) {
    if (!x.defined() || x.ndim() < 2) {
        throw std::invalid_argument("nn::F::group_norm: expected [B, C, *spatial] with rank >= 2");
    }
    tensor::Context& ctx = tensor::require_same_context(x, weight, bias);
    const tensor::Tensor bcl = (x.ndim() == 2) ? x.unsqueeze(-1) : x.flatten(2, -1);
    const int64_t L = bcl.size(2);
    const int64_t C = bcl.size(1);
    const int64_t B = bcl.size(0);
    ggml_tensor* x4 = ggml_reshape_4d(ctx.native_handle(), bcl.as_ggml_3d(), L, 1, C, B);
    ggml_tensor* out = detail::group_norm(
        ctx.native_handle(), x4, groups,
        weight.defined() ? weight.as_ggml_1d() : nullptr,
        bias.defined() ? bias.as_ggml_1d() : nullptr,
        eps);
    if (!out) throw std::runtime_error("nn::F::group_norm returned nullptr");
    return tensor::Tensor::from_ggml(ctx, out, x.shape());
}

tensor::Tensor l2_normalize(
    const tensor::Tensor& x, int dim, float eps) {
    if (!x.defined() || x.ndim() < 1) {
        throw std::invalid_argument("nn::F::l2_normalize: input tensor is empty");
    }
    tensor::Context& ctx = tensor::require_context(x);
    const int d = dim < 0 ? x.ndim() + dim : dim;
    if (d < 0 || d >= x.ndim()) throw std::out_of_range("nn::F::l2_normalize: dim out of range");
    if (x.ndim() <= 4) {
        const int ggml_axis = x.ndim() - 1 - d;
        ggml_tensor* out = detail::l2_normalize(
            ctx.native_handle(), x.as_ggml_nd(), ggml_axis, eps);
        if (!out) throw std::runtime_error("nn::F::l2_normalize returned nullptr");
        return tensor::Tensor::from_ggml(ctx, out, x.shape());
    }
    const bool need_transpose = (d != x.ndim() - 1);
    tensor::Tensor work = need_transpose ? x.transpose(d, x.ndim() - 1).contiguous() : x;
    ggml_tensor* out = detail::l2_normalize(
        ctx.native_handle(), work.flatten(0, -2).as_ggml_2d(), 0, eps);
    if (!out) throw std::runtime_error("nn::F::l2_normalize returned nullptr");
    tensor::Tensor res = tensor::Tensor::from_ggml(ctx, out, work.shape());
    if (need_transpose) {
        res = res.transpose(d, x.ndim() - 1).contiguous();
    }
    return res;
}

} // namespace nn::functional
