#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

namespace nn::functional {

namespace detail {

ggml_tensor* layer_norm(
    ggml_context* ctx,
    ggml_tensor* x,
    ggml_tensor* gamma,
    ggml_tensor* beta,
    float eps = 1e-5f,
    ggml_backend_t backend = nullptr);

ggml_tensor* rms_norm(
    ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight = nullptr, float eps = 1e-5f);

ggml_tensor* group_norm(
    ggml_context* ctx, ggml_tensor* x, int groups,
    ggml_tensor* weight = nullptr, ggml_tensor* bias = nullptr, float eps = 1e-5f);

ggml_tensor* l2_normalize(
    ggml_context* ctx, ggml_tensor* x, int axis = 0, float eps = 1e-12f);

} // namespace detail

tensor::Tensor layer_norm(
    tensor::Context& ctx,
    const tensor::Tensor& x,
    const tensor::Tensor& gamma = {},
    const tensor::Tensor& beta = {},
    float eps = 1e-5f);

tensor::Tensor rms_norm(
    tensor::Context& ctx,
    const tensor::Tensor& x,
    const tensor::Tensor& weight = {},
    float eps = 1e-5f);

tensor::Tensor group_norm(
    tensor::Context& ctx,
    const tensor::Tensor& x,
    int groups,
    const tensor::Tensor& weight = {},
    const tensor::Tensor& bias = {},
    float eps = 1e-5f);

tensor::Tensor l2_normalize(
    tensor::Context& ctx,
    const tensor::Tensor& x,
    int dim = -1,
    float eps = 1e-12f);

} // namespace nn::functional
