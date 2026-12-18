#pragma once

#include "nn/nn.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

namespace gpt_sovits::vits {

// Conditioning modules shared by GPT-SoVITS VITS variants.

class TemporalGLU final : public nn::Module {
public:
    nn::Parameter weight = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::conv1d_weight);
    nn::Parameter bias = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::bias);

    NN_MODULE(weight, bias)

    TemporalGLU();
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x);
};

class ReferenceEncoder final : public nn::Module {
public:
    nn::Linear spectral0;
    nn::Linear spectral3;
    TemporalGLU temporal0;
    TemporalGLU temporal1;
    nn::Linear q_proj;
    nn::Linear k_proj;
    nn::Linear v_proj;
    nn::Linear attention_out;
    nn::Linear output;

    NN_MODULE(
        spectral0, spectral3, temporal0, temporal1,
        q_proj, k_proj, v_proj, attention_out, output)

    ReferenceEncoder();
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& mel);
};

} // namespace gpt_sovits::vits
