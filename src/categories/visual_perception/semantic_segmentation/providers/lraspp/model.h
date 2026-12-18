#pragma once

#include "nn/nn.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <optional>
#include <vector>

namespace visual_perception::segmentation::lraspp {

enum class Activation { none, relu, hardswish };

class ConvAct final : public nn::Module {
public:
    ConvAct(int kernel, int stride, int padding, int dilation, int groups,
            Activation activation);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(conv)

private:
    Activation activation_;
    nn::Conv2d conv;
};

class SqueezeExcitation final : public nn::Module {
public:
    SqueezeExcitation();
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(fc1, fc2)

private:
    nn::Conv2d fc1;
    nn::Conv2d fc2;
};

class InvertedResidual final : public nn::Module {
public:
    InvertedResidual(int input_channels, int expanded_channels, int output_channels,
                     int kernel, int stride, int dilation, bool squeeze_excitation,
                     Activation activation);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(expand, depthwise, se, project)

private:
    bool residual_ = false;
    std::optional<ConvAct> expand;
    ConvAct depthwise;
    std::optional<SqueezeExcitation> se;
    ConvAct project;
};

class Backbone final : public nn::Module {
public:
    Backbone();
    struct Output {
        tensor::Tensor low;
        tensor::Tensor high;
    };
    Output forward(tensor::Context& context, const tensor::Tensor& input);

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("stem", self.stem);
        fn("blocks", self.blocks);
        fn("final", self.final_conv);
    }

private:
    ConvAct stem;
    std::vector<InvertedResidual> blocks;
    ConvAct final_conv;
};

class Head final : public nn::Module {
public:
    Head();
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& low,
        const tensor::Tensor& high);

    NN_MODULE(cbr, scale, low_classifier, high_classifier)

private:
    ConvAct cbr;
    nn::Conv2d scale;
    nn::Conv2d low_classifier;
    nn::Conv2d high_classifier;
};

class Model final : public nn::Module {
public:
    explicit Model(int class_count = 21);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(backbone, classifier)

private:
    int class_count_;
    Backbone backbone;
    Head classifier;
};

} // namespace visual_perception::segmentation::lraspp
