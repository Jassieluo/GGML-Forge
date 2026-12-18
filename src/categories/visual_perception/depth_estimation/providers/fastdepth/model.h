#pragma once

#include "nn/nn.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <vector>

namespace visual_perception::depth::fastdepth {

enum class Activation { none, relu, relu6 };

class ConvAct final : public nn::Module {
public:
    ConvAct(int kernel, int stride, int padding, int groups, Activation activation);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(conv)

private:
    Activation activation_;
    nn::Conv2d conv;
};

class Separable final : public nn::Module {
public:
    Separable(int channels, int kernel, int stride, int padding, Activation activation);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(depthwise, pointwise)

private:
    ConvAct depthwise;
    ConvAct pointwise;
};

class Model final : public nn::Module {
public:
    Model();
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(stem, encoder, decoder, output)

private:
    ConvAct stem;
    std::vector<Separable> encoder;
    std::vector<Separable> decoder;
    ConvAct output;
};

} // namespace visual_perception::depth::fastdepth
