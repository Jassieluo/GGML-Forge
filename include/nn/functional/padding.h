#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ops/contracts/pad_nd.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

namespace nn::functional {

namespace detail {

ggml_tensor* pad1d(
    ggml_context* ctx, ggml_tensor* input,
    const ggml_ops_ext::ops_pad_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* pad2d(
    ggml_context* ctx, ggml_tensor* input,
    const ggml_ops_ext::ops_pad_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* pad3d(
    ggml_context* ctx, ggml_tensor* input,
    const ggml_ops_ext::ops_pad_nd_config& config, ggml_backend_t backend = nullptr);

} // namespace detail

tensor::Tensor pad1d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_pad_nd_config& config);
tensor::Tensor pad2d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_pad_nd_config& config);
tensor::Tensor pad3d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_pad_nd_config& config);

} // namespace nn::functional
