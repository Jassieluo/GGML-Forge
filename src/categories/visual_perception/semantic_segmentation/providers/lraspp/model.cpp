#include "providers/lraspp/model.h"

#include "nn/functional/interpolation.h"

#include <stdexcept>

namespace visual_perception::segmentation::lraspp {

ConvAct::ConvAct(int kernel, int stride, int padding, int dilation, int groups,
                 Activation activation)
    : activation_(activation), conv(stride, padding) {
    (void)kernel;
    conv.dilation_width = dilation;
    conv.dilation_height = dilation;
    conv.groups = groups;
}

tensor::Tensor ConvAct::forward(const tensor::Tensor& input) {
    tensor::Context& context = tensor::require_context(input);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor value = conv.forward(input);
    if (!value.defined()) {
        throw std::runtime_error("LR-ASPP convolution layout rejected");
    }
    if (activation_ == Activation::relu) {
        return value.relu();
    }
    if (activation_ == Activation::hardswish) {
        return tensor::Tensor::from_ggml(
            context,
            ggml_hardswish(context.native_handle(), value.as_ggml_1d()),
            value.shape());
    }
    return value;
}

SqueezeExcitation::SqueezeExcitation()
    : fc1(1, 0),
      fc2(1, 0) {}

tensor::Tensor SqueezeExcitation::forward(const tensor::Tensor& input) {
    tensor::Context& context = tensor::require_context(input);
    tensor::Context::BackendGuard guard = enter_backend(context);
    ggml_context* ctx = context.native_handle();
    ggml_tensor* pooled_raw = ggml_pool_2d(
        ctx, input.as_ggml_4d(), GGML_OP_POOL_AVG,
        static_cast<int>(input.size(3)), static_cast<int>(input.size(2)),
        1, 1, 0, 0);
    tensor::Tensor scale_val = tensor::Tensor::from_ggml(
        context, pooled_raw, {input.size(0), input.size(1), 1, 1});
    scale_val = fc1.forward(scale_val).relu();
    scale_val = fc2.forward(scale_val);
    scale_val = tensor::Tensor::from_ggml(
        context,
        ggml_hardsigmoid(ctx, scale_val.as_ggml_1d()),
        scale_val.shape());
    return input * scale_val;
}

InvertedResidual::InvertedResidual(int input_channels, int expanded_channels,
                                   int output_channels, int kernel, int stride,
                                   int dilation, bool squeeze_excitation,
                                   Activation activation)
    : residual_(stride == 1 && input_channels == output_channels),
      depthwise(kernel, stride, ((kernel - 1) / 2) * dilation, dilation,
                expanded_channels, activation),
      project(1, 1, 0, 1, 1, Activation::none) {
    if (input_channels != expanded_channels) {
        expand.emplace(1, 1, 0, 1, 1, activation);
    }
    if (squeeze_excitation) {
        se.emplace();
    }
}

tensor::Tensor InvertedResidual::forward(const tensor::Tensor& input) {
    tensor::Context& context = tensor::require_context(input);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor value = expand.has_value() ? expand->forward(input) : input;
    value = depthwise.forward(value);
    if (se.has_value()) {
        value = se->forward(value);
    }
    value = project.forward(value);
    return residual_ ? (input + value) : value;
}

Backbone::Backbone()
    : stem(3, 2, 1, 1, 1, Activation::hardswish),
      final_conv(1, 1, 0, 1, 1, Activation::hardswish) {
    blocks.reserve(15);
    blocks.emplace_back(16, 16, 16, 3, 1, 1, false, Activation::relu);
    blocks.emplace_back(16, 64, 24, 3, 2, 1, false, Activation::relu);
    blocks.emplace_back(24, 72, 24, 3, 1, 1, false, Activation::relu);
    blocks.emplace_back(24, 72, 40, 5, 2, 1, true, Activation::relu);
    blocks.emplace_back(40, 120, 40, 5, 1, 1, true, Activation::relu);
    blocks.emplace_back(40, 120, 40, 5, 1, 1, true, Activation::relu);
    blocks.emplace_back(40, 240, 80, 3, 2, 1, false, Activation::hardswish);
    blocks.emplace_back(80, 200, 80, 3, 1, 1, false, Activation::hardswish);
    blocks.emplace_back(80, 184, 80, 3, 1, 1, false, Activation::hardswish);
    blocks.emplace_back(80, 184, 80, 3, 1, 1, false, Activation::hardswish);
    blocks.emplace_back(80, 480, 112, 3, 1, 1, true, Activation::hardswish);
    blocks.emplace_back(112, 672, 112, 3, 1, 1, true, Activation::hardswish);
    blocks.emplace_back(112, 672, 160, 5, 1, 2, true, Activation::hardswish);
    blocks.emplace_back(160, 960, 160, 5, 1, 2, true, Activation::hardswish);
    blocks.emplace_back(160, 960, 160, 5, 1, 2, true, Activation::hardswish);
}

Backbone::Output Backbone::forward(const tensor::Tensor& input) {
    tensor::Context& context = tensor::require_context(input);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor value = stem.forward(input);
    tensor::Tensor low;
    for (size_t index = 0; index < blocks.size(); ++index) {
        value = blocks[index].forward(value);
        if (index == 3) {
            low = value;
        }
    }
    return {low, final_conv.forward(value)};
}

Head::Head()
    : cbr(1, 1, 0, 1, 1, Activation::relu),
      scale(1, 0),
      low_classifier(1, 0),
      high_classifier(1, 0) {}

tensor::Tensor Head::forward(
    const tensor::Tensor& low, const tensor::Tensor& high) {
    tensor::Context& context = tensor::require_same_context(low, high);
    tensor::Context::BackendGuard guard = enter_backend(context);
    ggml_tensor* pooled_raw = ggml_pool_2d(
        context.native_handle(), high.as_ggml_4d(), GGML_OP_POOL_AVG,
        static_cast<int>(high.size(3)), static_cast<int>(high.size(2)),
        1, 1, 0, 0);
    tensor::Tensor pooled = tensor::Tensor::from_ggml(
        context, pooled_raw, {high.size(0), high.size(1), 1, 1});
    tensor::Tensor scale_val = scale.forward(pooled).sigmoid();
    tensor::Tensor value = cbr.forward(high) * scale_val;
    value = high_classifier.forward(value);

    ggml_ops_ext::ops_resize_nd_config resize;
    resize.input_size[0] = static_cast<int32_t>(value.size(3));
    resize.input_size[1] = static_cast<int32_t>(value.size(2));
    resize.output_size[0] = static_cast<int32_t>(low.size(3));
    resize.output_size[1] = static_cast<int32_t>(low.size(2));
    resize.mode = ggml_ops_ext::ops_resize_mode::linear;
    resize.align_corners = false;
    value = nn::functional::resize2d(value, resize);
    return low_classifier.forward(low) + value;
}

Model::Model(int class_count)
    : class_count_(class_count) {}

tensor::Tensor Model::forward(const tensor::Tensor& input) {
    (void)class_count_;
    tensor::Context& context = tensor::require_context(input);
    tensor::Context::BackendGuard guard = enter_backend(context);
    const Backbone::Output features = backbone.forward(input);
    tensor::Tensor logits = classifier.forward(features.low, features.high);
    ggml_ops_ext::ops_resize_nd_config resize;
    resize.input_size[0] = static_cast<int32_t>(logits.size(3));
    resize.input_size[1] = static_cast<int32_t>(logits.size(2));
    resize.output_size[0] = static_cast<int32_t>(input.size(3));
    resize.output_size[1] = static_cast<int32_t>(input.size(2));
    resize.mode = ggml_ops_ext::ops_resize_mode::linear;
    resize.align_corners = false;
    return nn::functional::resize2d(logits, resize);
}

} // namespace visual_perception::segmentation::lraspp
