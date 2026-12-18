#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ops/contracts/conv_nd.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

namespace nn::functional {

namespace detail {

ggml_tensor* conv1d(
    ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* bias = nullptr,
    int stride = 1, int padding = 0, int dilation = 1, int groups = 1,
    ggml_backend_t backend = nullptr);

ggml_tensor* conv1d_no_transpose(
    ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* bias = nullptr,
    int stride = 1, int padding = 0, int dilation = 1, int groups = 1,
    ggml_backend_t backend = nullptr);

ggml_tensor* conv_transpose1d(
    ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* bias = nullptr,
    int stride = 1, int padding = 0, int groups = 1,
    ggml_backend_t backend = nullptr);

ggml_tensor* conv_transpose1d_no_transpose(
    ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* bias = nullptr,
    int stride = 1, int padding = 0,
    ggml_backend_t backend = nullptr);

ggml_tensor* conv2d(
    ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* bias = nullptr,
    int stride_width = 1, int stride_height = 1,
    int padding_width = 0, int padding_height = 0,
    int dilation_width = 1, int dilation_height = 1,
    int64_t kernel_width = 0, int64_t kernel_height = 0,
    int64_t input_channels = 0, int64_t output_channels = 0,
    int groups = 1, ggml_backend_t backend = nullptr);

ggml_tensor* conv_transpose2d(
    ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight,
    const ggml_ops_ext::ops_conv_nd_config& config,
    ggml_tensor* bias = nullptr, ggml_backend_t backend = nullptr);

ggml_tensor* conv3d(
    ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight,
    const ggml_ops_ext::ops_conv_nd_config& config,
    ggml_tensor* bias = nullptr, ggml_backend_t backend = nullptr);

ggml_tensor* conv_transpose3d(
    ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight,
    const ggml_ops_ext::ops_conv_nd_config& config,
    ggml_tensor* bias = nullptr, ggml_backend_t backend = nullptr);

} // namespace detail

tensor::Tensor conv1d(
    tensor::Context& ctx,
    const tensor::Tensor& x,
    const tensor::Tensor& weight,
    const tensor::Tensor& bias = {},
    int stride = 1,
    int padding = 0,
    int dilation = 1,
    int groups = 1);

tensor::Tensor conv_transpose1d(
    tensor::Context& ctx,
    const tensor::Tensor& x,
    const tensor::Tensor& weight,
    const tensor::Tensor& bias = {},
    int stride = 1,
    int padding = 0,
    int groups = 1);

tensor::Tensor conv2d(
    tensor::Context& ctx,
    const tensor::Tensor& x,
    const tensor::Tensor& weight,
    const tensor::Tensor& bias = {},
    int stride_height = 1,
    int stride_width = 1,
    int padding_height = 0,
    int padding_width = 0,
    int dilation_height = 1,
    int dilation_width = 1,
    int groups = 1);

} // namespace nn::functional
