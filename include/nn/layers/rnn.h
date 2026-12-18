#pragma once

#include "nn/core/module.h"
#include "nn/layers/linear.h"
#include "tensor/tensor.h"

namespace nn {

class GRUCell : public Module {
public:
    Linear ih;
    Linear hh;

    GRUCell() = default;

    NN_MODULE(ih, hh)

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& input,
        const tensor::Tensor& hidden);
};

class LSTM : public Module {
public:
    Parameter w_ih = Parameter::required(std::nullopt, Parameter::Usage::generic, Parameter::Sensitivity::high);
    Parameter w_hh = Parameter::required(std::nullopt, Parameter::Usage::generic, Parameter::Sensitivity::high);
    Parameter b_ih = Parameter::optional(std::nullopt, Parameter::Usage::bias);
    Parameter b_hh = Parameter::optional(std::nullopt, Parameter::Usage::bias);
    bool reverse = false;

    NN_MODULE(w_ih, w_hh, b_ih, b_hh)

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& input,
        const tensor::Tensor& h0 = {},
        const tensor::Tensor& c0 = {});
};

class BiLSTM : public Module {
public:
    Parameter w_ih_f = Parameter::required(std::nullopt, Parameter::Usage::generic, Parameter::Sensitivity::high);
    Parameter w_hh_f = Parameter::required(std::nullopt, Parameter::Usage::generic, Parameter::Sensitivity::high);
    Parameter b_ih_f = Parameter::optional(std::nullopt, Parameter::Usage::bias);
    Parameter b_hh_f = Parameter::optional(std::nullopt, Parameter::Usage::bias);
    Parameter w_ih_r = Parameter::required(std::nullopt, Parameter::Usage::generic, Parameter::Sensitivity::high);
    Parameter w_hh_r = Parameter::required(std::nullopt, Parameter::Usage::generic, Parameter::Sensitivity::high);
    Parameter b_ih_r = Parameter::optional(std::nullopt, Parameter::Usage::bias);
    Parameter b_hh_r = Parameter::optional(std::nullopt, Parameter::Usage::bias);

    NN_MODULE(w_ih_f, w_hh_f, b_ih_f, b_hh_f, w_ih_r, w_hh_r, b_ih_r, b_hh_r)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class GRU : public Module {
public:
    Parameter w_ih = Parameter::required(std::nullopt, Parameter::Usage::generic, Parameter::Sensitivity::high);
    Parameter w_hh = Parameter::required(std::nullopt, Parameter::Usage::generic, Parameter::Sensitivity::high);
    Parameter b_ih = Parameter::optional(std::nullopt, Parameter::Usage::bias);
    Parameter b_hh = Parameter::optional(std::nullopt, Parameter::Usage::bias);
    bool reverse = false;

    NN_MODULE(w_ih, w_hh, b_ih, b_hh)

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& input,
        const tensor::Tensor& h0 = {});
};

} // namespace nn
