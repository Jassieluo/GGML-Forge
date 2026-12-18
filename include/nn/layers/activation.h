#pragma once

#include "nn/core/module.h"
#include "tensor/tensor.h"

namespace nn {

class SiLU : public Module {
public:
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class GELU : public Module {
public:
    bool approximate = true;

    GELU() = default;
    explicit GELU(bool approx) : approximate(approx) {}

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class ReLU : public Module {
public:
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class Mish : public Module {
public:
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class Snake : public Module {
public:
    float alpha = 1.0f;

    Snake() = default;
    explicit Snake(float value) : alpha(value) {}

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class SnakeBeta : public Module {
public:
    Parameter alpha = Parameter::required(std::nullopt, Parameter::Usage::norm_affine);
    Parameter beta = Parameter::required(std::nullopt, Parameter::Usage::norm_affine);

    NN_MODULE(alpha, beta)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class PReLU : public Module {
public:
    Parameter weight = Parameter::optional(std::nullopt, Parameter::Usage::scalar);

    PReLU() = default;
    explicit PReLU(ggml_tensor* value) {
        if (value) weight.bind(value);
    }

    NN_MODULE(weight)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class GLU : public Module {
public:
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

enum class ActivationType {
    GELU,
    GELU_ERF,
    RELU,
    LEAKY_RELU,
    MISH,
    DOUBLE_SWISH,
    SILU,
};

} // namespace nn
