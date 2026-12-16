#pragma once

#include "nn/layers/activation.h"
#include "nn/layers/linear.h"

#include <string>
#include <utility>

namespace nn {

class FeedForward : public Module<FeedForward> {
public:
    Linear& w1 = submodule<Linear>("w1");
    Linear& w2 = submodule<Linear>("w2");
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

    ggml_tensor* forward(Context& context, ggml_tensor* input);
};

class SwiGLU : public Module<SwiGLU> {
public:
    Linear& gate_proj;
    Linear& up_proj;
    Linear& down_proj;

    SwiGLU() : SwiGLU("gate_proj", "up_proj", "down_proj") {}
    SwiGLU(std::string gate_name, std::string up_name, std::string down_name)
        : gate_proj(submodule<Linear>(std::move(gate_name))),
          up_proj(submodule<Linear>(std::move(up_name))),
          down_proj(submodule<Linear>(std::move(down_name))) {}

    ggml_tensor* forward(Context& context, ggml_tensor* input);
};

} // namespace nn
