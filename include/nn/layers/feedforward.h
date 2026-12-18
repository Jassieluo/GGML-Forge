#pragma once

#include "nn/core/module.h"
#include "nn/layers/activation.h"
#include "nn/layers/linear.h"
#include "tensor/tensor.h"

#include <string>
#include <utility>

namespace nn {

class FeedForward : public Module {
public:
    Linear w1;
    Linear w2;
    ActivationType act_type = ActivationType::GELU;

    FeedForward() = default;
    FeedForward(
        ggml_tensor* w1_weight, ggml_tensor* w1_bias,
        ggml_tensor* w2_weight, ggml_tensor* w2_bias,
        ActivationType activation = ActivationType::GELU)
        : act_type(activation) {
        if (w1_weight) w1.weight.bind(w1_weight);
        if (w1_bias) w1.bias.bind(w1_bias);
        if (w2_weight) w2.weight.bind(w2_weight);
        if (w2_bias) w2.bias.bind(w2_bias);
    }

    NN_MODULE(w1, w2)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class SwiGLU : public Module {
public:
    Linear gate_proj;
    Linear up_proj;
    Linear down_proj;

    SwiGLU() = default;
    SwiGLU(std::string gate_name, std::string up_name, std::string down_name)
        : gate_name_(std::move(gate_name)),
          up_name_(std::move(up_name)),
          down_name_(std::move(down_name)) {}

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn(self.gate_name_, self.gate_proj);
        fn(self.up_name_, self.up_proj);
        fn(self.down_name_, self.down_proj);
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

private:
    std::string gate_name_ = "gate_proj";
    std::string up_name_ = "up_proj";
    std::string down_name_ = "down_proj";
};

} // namespace nn
