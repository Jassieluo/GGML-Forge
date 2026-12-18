#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ops/contracts/resize_nd.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <cstdint>

namespace nn::functional {

namespace detail {

ggml_tensor* interpolate_nearest_2x(ggml_context* ctx, ggml_tensor* input);
ggml_tensor* interpolate_nearest(
    tensor::Context& context, ggml_tensor* input, int64_t target_length, double scale_factor = 0.0);
ggml_tensor* interpolate_linear(
    tensor::Context& context, ggml_tensor* input, int64_t target_length);

ggml_tensor* resize1d(
    ggml_context* ctx, ggml_tensor* input,
    const ggml_ops_ext::ops_resize_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* resize2d(
    ggml_context* ctx, ggml_tensor* input,
    const ggml_ops_ext::ops_resize_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* resize3d(
    ggml_context* ctx, ggml_tensor* input,
    const ggml_ops_ext::ops_resize_nd_config& config, ggml_backend_t backend = nullptr);

} // namespace detail

tensor::Tensor interpolate_nearest_2x(tensor::Context& ctx, const tensor::Tensor& input);
tensor::Tensor interpolate_nearest(
    tensor::Context& ctx, const tensor::Tensor& input, int64_t target_length,
    double scale_factor = 0.0);
tensor::Tensor interpolate_linear(
    tensor::Context& ctx, const tensor::Tensor& input, int64_t target_length);

tensor::Tensor resize1d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_resize_nd_config& config);
tensor::Tensor resize2d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_resize_nd_config& config);
tensor::Tensor resize3d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_resize_nd_config& config);

} // namespace nn::functional
