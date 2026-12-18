#pragma once

#include "nn/core/module.h"
#include "tensor/tensor.h"

#include <cstdint>

namespace nn {

class Linear : public Module {
public:
    Parameter weight = Parameter::required(std::nullopt, Parameter::Usage::linear_weight);
    Parameter bias = Parameter::optional(std::nullopt, Parameter::Usage::bias);

    Linear() = default;
    Linear(int64_t in_features, int64_t out_features, bool has_bias = true) {
        weight.set_logical_shape(tensor::Shape{in_features, out_features});
        bias.set_presence(has_bias ? Parameter::Presence::required : Parameter::Presence::optional);
        if (has_bias) {
            bias.set_logical_shape(tensor::Shape{out_features});
        }
    }
    Linear(ggml_tensor* weight_value, ggml_tensor* bias_value = nullptr) {
        if (weight_value) weight.bind(weight_value);
        if (bias_value) bias.bind(bias_value);
    }
    Linear(const tensor::Tensor& weight_value, const tensor::Tensor& bias_value = {}) {
        if (weight_value.defined()) weight.bind(weight_value);
        if (bias_value.defined()) bias.bind(bias_value);
    }

    NN_MODULE(weight, bias)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

} // namespace nn
