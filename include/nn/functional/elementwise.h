#pragma once

#include "ggml.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

namespace nn::functional {

namespace detail {
ggml_tensor* add_scalar(ggml_context* ctx, ggml_tensor* input, float value);
} // namespace detail

inline tensor::Tensor add_scalar(tensor::Context&, const tensor::Tensor& input, float value) {
    return input + value;
}

} // namespace nn::functional
