#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

namespace nn::functional {

namespace detail {

ggml_tensor* mish(ggml_context* ctx, ggml_tensor* x, ggml_backend_t backend = nullptr);
ggml_tensor* gated_tanh_sigmoid(
    ggml_context* ctx, ggml_tensor* x, int channels, ggml_backend_t backend = nullptr);
ggml_tensor* alias_free_activation1d(
    ggml_context* ctx, ggml_tensor* x, ggml_tensor* up_filter, ggml_tensor* down_filter,
    ggml_tensor* alpha, ggml_tensor* beta, ggml_backend_t backend = nullptr);
ggml_tensor* swiglu(ggml_context* ctx, ggml_tensor* x, int axis = 0);
ggml_tensor* geglu(ggml_context* ctx, ggml_tensor* x, int axis = 0);
ggml_tensor* reglu(ggml_context* ctx, ggml_tensor* x, int axis = 0);

} // namespace detail

tensor::Tensor mish(tensor::Context& ctx, const tensor::Tensor& x);
tensor::Tensor gated_tanh_sigmoid(tensor::Context& ctx, const tensor::Tensor& x, int channels);
tensor::Tensor alias_free_activation1d(
    tensor::Context& ctx,
    const tensor::Tensor& x,
    ggml_tensor* up_filter,
    ggml_tensor* down_filter,
    ggml_tensor* alpha,
    ggml_tensor* beta);
tensor::Tensor swiglu(tensor::Context& ctx, const tensor::Tensor& x, int dim = -1);
tensor::Tensor geglu(tensor::Context& ctx, const tensor::Tensor& x, int dim = -1);
tensor::Tensor reglu(tensor::Context& ctx, const tensor::Tensor& x, int dim = -1);

} // namespace nn::functional
