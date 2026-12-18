#include "nn/functional/interpolation.h"
#include "ops/builders.h"

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

namespace nn::functional {
namespace detail {

ggml_tensor* interpolate_nearest_2x(ggml_context* ctx, ggml_tensor* input) {
    const int64_t channels = input->ne[0];
    const int64_t length = input->ne[1];
    ggml_tensor* reshaped = ggml_reshape_3d(ctx, input, channels, 1, length);
    ggml_tensor* target = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, channels, 2, length);
    ggml_tensor* repeated = ggml_repeat(ctx, reshaped, target);
    return ggml_cont(ctx, ggml_reshape_2d(ctx, repeated, channels, length * 2));
}

ggml_tensor* interpolate_nearest(
    tensor::Context& context, ggml_tensor* input, int64_t target_length, double scale_factor) {
    if (!input || target_length <= 0 || input->ne[1] <= 0) {
        return nullptr;
    }
    const int64_t source_length = input->ne[1];
    const double scale =
        scale_factor > 0.0 ? scale_factor : static_cast<double>(target_length) / source_length;
    std::vector<int32_t> indices(static_cast<size_t>(target_length));
    for (int64_t index = 0; index < target_length; ++index) {
        const int64_t source =
            std::min<int64_t>(source_length - 1, static_cast<int64_t>(index / scale));
        indices[static_cast<size_t>(index)] = static_cast<int32_t>(source);
    }
    tensor::Tensor index_tensor = context.constant<int32_t>(
        "nn.interpolate.nearest.index", {target_length}, indices);
    return ggml_get_rows(context.native_handle(), input, index_tensor.raw());
}

ggml_tensor* interpolate_linear(
    tensor::Context& context, ggml_tensor* input, int64_t target_length) {
    if (!input || target_length <= 0 || input->ne[1] <= 0) {
        return nullptr;
    }
    const int64_t source_length = input->ne[1];
    if (target_length == source_length) {
        return input;
    }

    std::vector<int32_t> left_indices(static_cast<size_t>(target_length));
    std::vector<int32_t> right_indices(static_cast<size_t>(target_length));
    std::vector<float> left_weights(static_cast<size_t>(target_length));
    std::vector<float> right_weights(static_cast<size_t>(target_length));
    const double scale = static_cast<double>(source_length) / target_length;
    for (int64_t index = 0; index < target_length; ++index) {
        const double position = std::max(0.0, (index + 0.5) * scale - 0.5);
        const int64_t left =
            std::min<int64_t>(source_length - 1, static_cast<int64_t>(std::floor(position)));
        const int64_t right = std::min<int64_t>(source_length - 1, left + 1);
        const float right_weight =
            static_cast<float>(std::max(0.0, position - std::floor(position)));
        left_indices[static_cast<size_t>(index)] = static_cast<int32_t>(left);
        right_indices[static_cast<size_t>(index)] = static_cast<int32_t>(right);
        left_weights[static_cast<size_t>(index)] = 1.0f - right_weight;
        right_weights[static_cast<size_t>(index)] = right_weight;
    }

    ggml_context* ctx = context.native_handle();
    tensor::Tensor left_index = context.constant<int32_t>(
        "nn.interpolate.linear.left_index", {target_length}, left_indices);
    tensor::Tensor right_index = context.constant<int32_t>(
        "nn.interpolate.linear.right_index", {target_length}, right_indices);
    tensor::Tensor left_weight = context.constant<float>(
        "nn.interpolate.linear.left_weight", {target_length, 1}, left_weights);
    tensor::Tensor right_weight = context.constant<float>(
        "nn.interpolate.linear.right_weight", {target_length, 1}, right_weights);
    ggml_tensor* left = ggml_get_rows(ctx, input, left_index.raw());
    ggml_tensor* right = ggml_get_rows(ctx, input, right_index.raw());
    left = ggml_mul(ctx, left, ggml_repeat(ctx, left_weight.raw(), left));
    right = ggml_mul(ctx, right, ggml_repeat(ctx, right_weight.raw(), right));
    return ggml_add(ctx, left, right);
}

ggml_tensor* resize1d(ggml_context* context, ggml_tensor* input,
                      const ggml_ops_ext::ops_resize_nd_config& source_config, ggml_backend_t backend) {
    ggml_ops_ext::ops_resize_nd_config config = source_config;
    config.spatial_dims = 1;
    return ggml_ops_resize_1d(context, input, config, backend);
}

ggml_tensor* resize2d(ggml_context* context, ggml_tensor* input,
                      const ggml_ops_ext::ops_resize_nd_config& source_config, ggml_backend_t backend) {
    ggml_ops_ext::ops_resize_nd_config config = source_config;
    config.spatial_dims = 2;
    return ggml_ops_resize_2d(context, input, config, backend);
}

ggml_tensor* resize3d(ggml_context* context, ggml_tensor* input,
                      const ggml_ops_ext::ops_resize_nd_config& source_config, ggml_backend_t backend) {
    ggml_ops_ext::ops_resize_nd_config config = source_config;
    config.spatial_dims = 3;
    return ggml_ops_resize_3d(context, input, config, backend);
}

} // namespace detail

tensor::Tensor interpolate_nearest_2x(const tensor::Tensor& input) {
    if (!input.defined() || input.ndim() != 2) {
        throw std::invalid_argument("nn::F::interpolate_nearest_2x: expected [L, C]");
    }
    tensor::Context& ctx = tensor::require_context(input);
    ggml_tensor* out = detail::interpolate_nearest_2x(ctx.native_handle(), input.as_ggml_2d());
    return tensor::Tensor::from_ggml(ctx, out, {input.size(0) * 2, input.size(1)});
}

tensor::Tensor interpolate_nearest(
    const tensor::Tensor& input, int64_t target_length, double scale_factor) {
    if (!input.defined() || input.ndim() != 2) {
        throw std::invalid_argument("nn::F::interpolate_nearest: expected [L, C]");
    }
    tensor::Context& ctx = tensor::require_context(input);
    ggml_tensor* out = detail::interpolate_nearest(ctx, input.as_ggml_2d(), target_length, scale_factor);
    if (!out) throw std::runtime_error("nn::F::interpolate_nearest returned nullptr");
    return tensor::Tensor::from_ggml(ctx, out, {target_length, input.size(1)});
}

tensor::Tensor interpolate_linear(
    const tensor::Tensor& input, int64_t target_length) {
    if (!input.defined() || input.ndim() != 2) {
        throw std::invalid_argument("nn::F::interpolate_linear: expected [L, C]");
    }
    tensor::Context& ctx = tensor::require_context(input);
    ggml_tensor* out = detail::interpolate_linear(ctx, input.as_ggml_2d(), target_length);
    if (!out) throw std::runtime_error("nn::F::interpolate_linear returned nullptr");
    return tensor::Tensor::from_ggml(ctx, out, {target_length, input.size(1)});
}

tensor::Tensor resize1d(
    const tensor::Tensor& input,
    const ggml_ops_ext::ops_resize_nd_config& config) {
    if (!input.defined() || (input.ndim() != 2 && input.ndim() != 3)) {
        throw std::invalid_argument("nn::F::resize1d: expected [C, L] or [B, C, L]");
    }
    tensor::Context& ctx = tensor::require_context(input);
    ggml_tensor* raw = (input.ndim() == 3) ? input.as_ggml_3d() : input.as_ggml_2d();
    ggml_tensor* out = detail::resize1d(ctx.native_handle(), raw, config, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::resize1d returned nullptr");
    tensor::Shape out_shape = input.shape();
    out_shape.back() = out->ne[0];
    return tensor::Tensor::from_ggml(ctx, out, std::move(out_shape));
}

tensor::Tensor resize2d(
    const tensor::Tensor& input,
    const ggml_ops_ext::ops_resize_nd_config& config) {
    if (!input.defined() || (input.ndim() != 3 && input.ndim() != 4)) {
        throw std::invalid_argument("nn::F::resize2d: expected [C, H, W] or [B, C, H, W]");
    }
    tensor::Context& ctx = tensor::require_context(input);
    ggml_tensor* raw = (input.ndim() == 4) ? input.as_ggml_4d() : input.as_ggml_3d();
    ggml_tensor* out = detail::resize2d(ctx.native_handle(), raw, config, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::resize2d returned nullptr");
    tensor::Shape out_shape = input.shape();
    out_shape[out_shape.size() - 2] = out->ne[1];
    out_shape.back() = out->ne[0];
    return tensor::Tensor::from_ggml(ctx, out, std::move(out_shape));
}

tensor::Tensor resize3d(
    const tensor::Tensor& input,
    const ggml_ops_ext::ops_resize_nd_config& config) {
    if (!input.defined() || (input.ndim() != 4 && input.ndim() != 5)) {
        throw std::invalid_argument("nn::F::resize3d: expected [C, D, H, W] or [B, C, D, H, W]");
    }
    tensor::Context& ctx = tensor::require_context(input);
    const bool has_batch = (input.ndim() == 5);
    const int64_t B = has_batch ? input.size(0) : 1;
    const int64_t C = input.size(has_batch ? 1 : 0);
    const tensor::Tensor packed = input.reshape({B, C, input.size(-3) * input.size(-2) * input.size(-1)});
    ggml_tensor* out = detail::resize3d(ctx.native_handle(), packed.as_ggml_3d(), config, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::resize3d returned nullptr");
    const int64_t W_out = config.output_size[0];
    const int64_t H_out = config.output_size[1];
    const int64_t D_out = config.output_size[2];
    tensor::Shape out_shape = has_batch
        ? tensor::Shape{B, C, D_out, H_out, W_out}
        : tensor::Shape{C, D_out, H_out, W_out};
    return tensor::Tensor::from_ggml(ctx, out, std::move(out_shape));
}

} // namespace nn::functional
