#pragma once

#include "nn/core/module.h"
#include "nn/layers/linear.h"

namespace nn {

class GRUCell : public Module<GRUCell> {
public:
    Linear& ih = submodule<Linear>("ih");
    Linear& hh = submodule<Linear>("hh");

    GRUCell() = default;

    ggml_tensor* forward(Context& context, ggml_tensor* input, ggml_tensor* hidden);
};

class LSTM : public Module<LSTM> {
public:
    Parameter& w_ih = parameter("w_ih", Parameter::required(std::nullopt, Parameter::Usage::generic));
    Parameter& w_hh = parameter("w_hh", Parameter::required(std::nullopt, Parameter::Usage::generic));
    Parameter& b_ih = parameter("b_ih", Parameter::optional(std::nullopt, Parameter::Usage::bias));
    Parameter& b_hh = parameter("b_hh", Parameter::optional(std::nullopt, Parameter::Usage::bias));
    bool reverse = false;

    LSTM() {
        w_ih.set_sensitivity(Parameter::Sensitivity::high);
        w_hh.set_sensitivity(Parameter::Sensitivity::high);
    }

    ggml_tensor* forward(
        Context& context,
        ggml_tensor* input,
        ggml_tensor* h0 = nullptr,
        ggml_tensor* c0 = nullptr);
};

class BiLSTM : public Module<BiLSTM> {
public:
    Parameter& w_ih_f = parameter("w_ih_f", Parameter::required(std::nullopt, Parameter::Usage::generic));
    Parameter& w_hh_f = parameter("w_hh_f", Parameter::required(std::nullopt, Parameter::Usage::generic));
    Parameter& b_ih_f = parameter("b_ih_f", Parameter::optional(std::nullopt, Parameter::Usage::bias));
    Parameter& b_hh_f = parameter("b_hh_f", Parameter::optional(std::nullopt, Parameter::Usage::bias));
    Parameter& w_ih_r = parameter("w_ih_r", Parameter::required(std::nullopt, Parameter::Usage::generic));
    Parameter& w_hh_r = parameter("w_hh_r", Parameter::required(std::nullopt, Parameter::Usage::generic));
    Parameter& b_ih_r = parameter("b_ih_r", Parameter::optional(std::nullopt, Parameter::Usage::bias));
    Parameter& b_hh_r = parameter("b_hh_r", Parameter::optional(std::nullopt, Parameter::Usage::bias));

    BiLSTM() {
        w_ih_f.set_sensitivity(Parameter::Sensitivity::high);
        w_hh_f.set_sensitivity(Parameter::Sensitivity::high);
        w_ih_r.set_sensitivity(Parameter::Sensitivity::high);
        w_hh_r.set_sensitivity(Parameter::Sensitivity::high);
    }

    ggml_tensor* forward(Context& context, ggml_tensor* input);
};

class GRU : public Module<GRU> {
public:
    Parameter& w_ih = parameter("w_ih", Parameter::required(std::nullopt, Parameter::Usage::generic));
    Parameter& w_hh = parameter("w_hh", Parameter::required(std::nullopt, Parameter::Usage::generic));
    Parameter& b_ih = parameter("b_ih", Parameter::optional(std::nullopt, Parameter::Usage::bias));
    Parameter& b_hh = parameter("b_hh", Parameter::optional(std::nullopt, Parameter::Usage::bias));
    bool reverse = false;

    GRU() {
        w_ih.set_sensitivity(Parameter::Sensitivity::high);
        w_hh.set_sensitivity(Parameter::Sensitivity::high);
    }

    ggml_tensor* forward(
        Context& context,
        ggml_tensor* input,
        ggml_tensor* h0 = nullptr);
};

} // namespace nn
