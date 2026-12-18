#include "nn/functional/padding.h"
#include "ops/builders.h"

#include <stdexcept>

namespace nn::functional {
namespace detail {

ggml_tensor* pad1d(
    ggml_context* context, ggml_tensor* input,
    const ggml_ops_ext::ops_pad_nd_config& source_config, ggml_backend_t backend) {
    ggml_ops_ext::ops_pad_nd_config config = source_config;
    config.spatial_dims = 1;
    return ggml_ops_pad_1d(context, input, config, backend);
}

ggml_tensor* pad2d(
    ggml_context* context, ggml_tensor* input,
    const ggml_ops_ext::ops_pad_nd_config& source_config, ggml_backend_t backend) {
    ggml_ops_ext::ops_pad_nd_config config = source_config;
    config.spatial_dims = 2;
    return ggml_ops_pad_2d(context, input, config, backend);
}

ggml_tensor* pad3d(
    ggml_context* context, ggml_tensor* input,
    const ggml_ops_ext::ops_pad_nd_config& source_config, ggml_backend_t backend) {
    ggml_ops_ext::ops_pad_nd_config config = source_config;
    config.spatial_dims = 3;
    return ggml_ops_pad_3d(context, input, config, backend);
}

} // namespace detail

tensor::Tensor pad1d(
    const tensor::Tensor& input,
    const ggml_ops_ext::ops_pad_nd_config& config) {
    if (!input.defined() || (input.ndim() != 2 && input.ndim() != 3)) {
        throw std::invalid_argument("nn::F::pad1d: expected [C, L] or [B, C, L]");
    }
    tensor::Context& ctx = tensor::require_context(input);
    ggml_tensor* raw = (input.ndim() == 3) ? input.as_ggml_3d() : input.as_ggml_2d();
    ggml_tensor* out = detail::pad1d(ctx.native_handle(), raw, config, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::pad1d returned nullptr");
    tensor::Shape out_shape = input.shape();
    out_shape.back() = out->ne[0];
    return tensor::Tensor::from_ggml(ctx, out, std::move(out_shape));
}

tensor::Tensor pad2d(
    const tensor::Tensor& input,
    const ggml_ops_ext::ops_pad_nd_config& config) {
    if (!input.defined() || (input.ndim() != 3 && input.ndim() != 4)) {
        throw std::invalid_argument("nn::F::pad2d: expected [C, H, W] or [B, C, H, W]");
    }
    tensor::Context& ctx = tensor::require_context(input);
    ggml_tensor* raw = (input.ndim() == 4) ? input.as_ggml_4d() : input.as_ggml_3d();
    ggml_tensor* out = detail::pad2d(ctx.native_handle(), raw, config, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::pad2d returned nullptr");
    tensor::Shape out_shape = input.shape();
    out_shape[out_shape.size() - 2] = out->ne[1];
    out_shape.back() = out->ne[0];
    return tensor::Tensor::from_ggml(ctx, out, std::move(out_shape));
}

tensor::Tensor pad3d(
    const tensor::Tensor& input,
    const ggml_ops_ext::ops_pad_nd_config& config) {
    if (!input.defined() || (input.ndim() != 4 && input.ndim() != 5)) {
        throw std::invalid_argument("nn::F::pad3d: expected [C, D, H, W] or [B, C, D, H, W]");
    }
    tensor::Context& ctx = tensor::require_context(input);
    const bool has_batch = (input.ndim() == 5);
    const int64_t B = has_batch ? input.size(0) : 1;
    const int64_t C = input.size(has_batch ? 1 : 0);
    const int64_t D = input.size(-3);
    const int64_t H = input.size(-2);
    const int64_t W = input.size(-1);
    const tensor::Tensor packed = input.reshape({B, C, D * H * W});
    ggml_tensor* out = detail::pad3d(ctx.native_handle(), packed.as_ggml_3d(), config, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::pad3d returned nullptr");
    const int64_t W_out = W + config.padding_before[0] + config.padding_after[0];
    const int64_t H_out = H + config.padding_before[1] + config.padding_after[1];
    const int64_t D_out = D + config.padding_before[2] + config.padding_after[2];
    tensor::Shape out_shape = has_batch
        ? tensor::Shape{B, C, D_out, H_out, W_out}
        : tensor::Shape{C, D_out, H_out, W_out};
    return tensor::Tensor::from_ggml(ctx, out, std::move(out_shape));
}

} // namespace nn::functional
