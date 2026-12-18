#pragma once

#include "nn/nn.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <memory>
#include <vector>

namespace gpt_sovits::vits {

// Encoder modules shared by GPT-SoVITS VITS variants.

class LayerNorm final : public nn::Module {
public:
    nn::Parameter gamma = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine);
    nn::Parameter beta = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine);

    NN_MODULE(gamma, beta)

    LayerNorm();
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x);
};

class EncoderLayer final : public nn::Module {
public:
    nn::Conv1d q_proj;
    nn::Conv1d k_proj;
    nn::Conv1d v_proj;
    nn::Conv1d out_proj;
    nn::Parameter relative_key = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::relative_position);
    nn::Parameter relative_value = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::relative_position);
    LayerNorm norm1;
    LayerNorm norm2;
    nn::Conv1d ffn1;
    nn::Conv1d ffn2;

    NN_MODULE(
        q_proj, k_proj, v_proj, out_proj, relative_key, relative_value,
        norm1, norm2, ffn1, ffn2)

    EncoderLayer(int heads, int head_dim);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x);

private:
    int heads_ = 0;
    int head_dim_ = 0;
};

class Encoder final : public nn::Module {
public:
    Encoder(int layers, int heads, int head_dim);

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("layers", self.layers_);
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x);

private:
    std::vector<EncoderLayer> layers_;
};

class MRTE final : public nn::Module {
public:
    MRTE();
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& semantic,
        const tensor::Tensor& text,
        const tensor::Tensor& speaker);

    nn::Conv1d semantic_proj;
    nn::Conv1d text_proj;
    nn::Conv1d q_proj;
    nn::Conv1d k_proj;
    nn::Conv1d v_proj;
    nn::Conv1d out_proj;
    nn::Conv1d result_proj;

    NN_MODULE(semantic_proj, text_proj, q_proj, k_proj, v_proj, out_proj, result_proj)
};

} // namespace gpt_sovits::vits
