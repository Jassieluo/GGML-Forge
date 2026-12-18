#include "providers/fastdepth/model.h"

#include <array>
#include <stdexcept>

namespace visual_perception::depth::fastdepth {
namespace {

tensor::Tensor upscale_2x_nearest(const tensor::Tensor& x) {
    tensor::Context& context = tensor::require_context(x);
    ggml_tensor* up = ggml_upscale(
        context.native_handle(), x.as_ggml_4d(), 2, GGML_SCALE_MODE_NEAREST);
    if (!up) {
        throw std::runtime_error("FastDepth upscale_2x_nearest returned nullptr");
    }
    return tensor::Tensor::from_ggml(
        context, up, {x.size(0), x.size(1), x.size(2) * 2, x.size(3) * 2});
}

} // namespace

ConvAct::ConvAct(int kernel, int stride, int padding, int groups, Activation activation)
    : activation_(activation), conv(stride, padding) {
    (void)kernel;
    conv.groups = groups;
}

tensor::Tensor ConvAct::forward(const tensor::Tensor& input) {
    tensor::Context& context = tensor::require_context(input);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor value = conv.forward(input);
    if (!value.defined()) {
        throw std::runtime_error("FastDepth convolution layout rejected");
    }
    if (activation_ == Activation::relu) {
        return value.relu();
    }
    if (activation_ == Activation::relu6) {
        return tensor::Tensor::from_ggml(
            context,
            ggml_clamp(context.native_handle(), value.as_ggml_1d(), 0.0f, 6.0f),
            value.shape());
    }
    return value;
}

Separable::Separable(int channels, int kernel, int stride, int padding, Activation activation)
    : depthwise(kernel, stride, padding, channels, activation),
      pointwise(1, 1, 0, 1, activation) {}

tensor::Tensor Separable::forward(const tensor::Tensor& input) {
    tensor::Context& context = tensor::require_context(input);
    tensor::Context::BackendGuard guard = enter_backend(context);
    return pointwise.forward(depthwise.forward(input));
}

Model::Model()
    : stem(3, 2, 1, 1, Activation::relu6),
      output(1, 1, 0, 1, Activation::none) {
    const std::array<int, 13> input = {16, 56, 88, 120, 144, 256, 408, 376, 272, 288, 296, 328, 480};
    const std::array<int, 13> stride = {1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 1};
    encoder.reserve(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        encoder.emplace_back(input[i], 3, stride[i], 1, Activation::relu6);
    }
    decoder.reserve(5);
    decoder.emplace_back(512, 5, 1, 2, Activation::relu);
    decoder.emplace_back(200, 5, 1, 2, Activation::relu);
    decoder.emplace_back(256, 5, 1, 2, Activation::relu);
    decoder.emplace_back(120, 5, 1, 2, Activation::relu);
    decoder.emplace_back(56, 5, 1, 2, Activation::relu);
}

tensor::Tensor Model::forward(const tensor::Tensor& input) {
    tensor::Context& context = tensor::require_context(input);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor value = stem.forward(input);
    tensor::Tensor skip112;
    tensor::Tensor skip56;
    tensor::Tensor skip28;
    for (size_t i = 0; i < encoder.size(); ++i) {
        value = encoder[i].forward(value);
        if (i == 0) skip112 = value;
        if (i == 2) skip56 = value;
        if (i == 4) skip28 = value;
    }
    value = upscale_2x_nearest(decoder[0].forward(value));
    value = upscale_2x_nearest(decoder[1].forward(value));
    value = value + skip28;
    value = upscale_2x_nearest(decoder[2].forward(value));
    value = value + skip56;
    value = upscale_2x_nearest(decoder[3].forward(value));
    value = value + skip112;
    value = upscale_2x_nearest(decoder[4].forward(value));
    return output.forward(value);
}

} // namespace visual_perception::depth::fastdepth
