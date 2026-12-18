#pragma once

#include "nn/nn.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <vector>

namespace visual_perception::depth::stereonet {

class ResidualBlock final : public nn::Module {
public:
    explicit ResidualBlock(int dilation = 1);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(first, second)

private:
    nn::Conv2d first;
    nn::Conv2d second;
};

class FeatureExtractor final : public nn::Module {
public:
    FeatureExtractor();
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(downsample, residual, output)

private:
    std::vector<nn::Conv2d> downsample;
    std::vector<ResidualBlock> residual;
    nn::Conv2d output;
};

class CostVolume final : public nn::Module {
public:
    CostVolume();
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& reference,
        const tensor::Tensor& target);

    NN_MODULE(layers, output)

private:
    std::vector<nn::Conv3d> layers;
    nn::Conv3d output;
};

class Refiner final : public nn::Module {
public:
    Refiner();
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& reference,
        const tensor::Tensor& disparity,
        int width,
        int height);

    NN_MODULE(input, residual, output)

private:
    nn::Conv2d input;
    std::vector<ResidualBlock> residual;
    nn::Conv2d output;
};

class Model final : public nn::Module {
public:
    Model();
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& left,
        const tensor::Tensor& right);

    NN_MODULE(features, cost, refiners)

private:
    FeatureExtractor features;
    CostVolume cost;
    std::vector<Refiner> refiners;
};

} // namespace visual_perception::depth::stereonet
