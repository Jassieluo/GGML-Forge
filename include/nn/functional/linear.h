#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "runtime/policy.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

namespace nn::functional {

namespace detail {

ggml_tensor* linear(
    ggml_context* ctx,
    ggml_tensor* x,
    ggml_tensor* weight,
    ggml_tensor* bias = nullptr,
    ggml_backend_t backend = nullptr,
    const runtime::ComputePolicy& policy = runtime::ComputePolicy::default_policy());

} // namespace detail

tensor::Tensor linear(
    tensor::Context& ctx,
    const tensor::Tensor& x,
    const tensor::Tensor& weight,
    const tensor::Tensor& bias = {});

} // namespace nn::functional
