#include "providers/stereonet/model.h"

#include "nn/functional/interpolation.h"
#include "nn/functional/padding.h"

#include <array>
#include <stdexcept>
#include <vector>

namespace visual_perception::depth::stereonet {
namespace {

tensor::Tensor leaky(const tensor::Tensor& value) {
    tensor::Context& context = tensor::require_context(value);
    return tensor::Tensor::from_ggml(
        context,
        ggml_leaky_relu(context.native_handle(), value.as_ggml_1d(), 0.2f, false),
        value.shape());
}

tensor::Tensor resize_2d(const tensor::Tensor& input, int width, int height) {
    ggml_ops_ext::ops_resize_nd_config config;
    config.input_size[0] = static_cast<int32_t>(input.size(3));
    config.input_size[1] = static_cast<int32_t>(input.size(2));
    config.output_size[0] = width;
    config.output_size[1] = height;
    config.mode = ggml_ops_ext::ops_resize_mode::linear;
    config.align_corners = true;
    return nn::functional::resize2d(input, config);
}

} // namespace

ResidualBlock::ResidualBlock(int dilation)
    : first(1, dilation),
      second(1, dilation) {
    first.dilation_width = first.dilation_height = dilation;
    second.dilation_width = second.dilation_height = dilation;
}

tensor::Tensor ResidualBlock::forward(const tensor::Tensor& x) {
    tensor::Context& context = tensor::require_context(x);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor value = leaky(first.forward(x));
    return leaky(second.forward(value) + x);
}

FeatureExtractor::FeatureExtractor()
    : output(1, 1) {
    downsample.reserve(3);
    for (int i = 0; i < 3; ++i) {
        downsample.emplace_back(2, 2);
    }
    residual.reserve(6);
    for (int i = 0; i < 6; ++i) {
        residual.emplace_back(1);
    }
}

tensor::Tensor FeatureExtractor::forward(const tensor::Tensor& x) {
    tensor::Context& context = tensor::require_context(x);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor value = x;
    for (nn::Conv2d& layer : downsample) {
        value = layer.forward(value);
    }
    for (ResidualBlock& block : residual) {
        value = block.forward(value);
    }
    return output.forward(value);
}

CostVolume::CostVolume() {
    layers.resize(4);
    for (nn::Conv3d& layer : layers) {
        layer.padding[0] = layer.padding[1] = layer.padding[2] = 1;
    }
    output.padding[0] = output.padding[1] = output.padding[2] = 1;
}

tensor::Tensor CostVolume::forward(
    const tensor::Tensor& reference,
    const tensor::Tensor& target) {
    tensor::Context& context = tensor::require_same_context(reference, target);
    tensor::Context::BackendGuard guard = enter_backend(context);
    constexpr int disparities = 32;
    const int64_t width = reference.size(3);
    const int64_t height = reference.size(2);
    if (width < disparities || target.shape() != reference.shape()) {
        throw std::runtime_error("StereoNet feature geometry is invalid");
    }

    std::vector<tensor::Tensor> slabs;
    slabs.reserve(disparities);
    for (int d = 0; d < disparities; ++d) {
        tensor::Tensor slab;
        if (d == 0) {
            slab = reference - target;
        } else {
            tensor::Tensor diff = reference.slice(3, d, width) - target.slice(3, 0, width - d);
            ggml_ops_ext::ops_pad_nd_config padding;
            padding.input_size[0] = static_cast<int32_t>(width - d);
            padding.input_size[1] = static_cast<int32_t>(height);
            padding.padding_before[0] = d;
            slab = nn::functional::pad2d(diff, padding);
        }
        slabs.push_back(slab.unsqueeze(2));
    }
    tensor::Tensor value = tensor::Tensor::cat(slabs, 2);
    for (nn::Conv3d& layer : layers) {
        value = leaky(layer.forward(value));
    }
    value = output.forward(value);

    tensor::Tensor prob = (-value.reshape({disparities, height, width})).softmax(0);
    std::vector<float> grid(disparities);
    for (int i = 0; i < disparities; ++i) {
        grid[i] = 256.0f * i / (disparities - 1);
    }
    tensor::Tensor grid_t = context.constant<float>(
        "stereonet.disparity_grid", {disparities, 1, 1}, grid);
    tensor::Tensor weighted = (prob * grid_t).permute({1, 2, 0});
    ggml_tensor* disp_raw = ggml_sum_rows(context.native_handle(), weighted.as_ggml_3d());
    if (!disp_raw) {
        throw std::runtime_error("StereoNet ggml_sum_rows returned nullptr");
    }
    return tensor::Tensor::from_ggml(context, disp_raw, {1, 1, height, width});
}

Refiner::Refiner()
    : input(1, 1),
      output(1, 1) {
    constexpr std::array<int, 6> dilations = {1, 2, 4, 8, 1, 1};
    residual.reserve(dilations.size());
    for (int dilation : dilations) {
        residual.emplace_back(dilation);
    }
}

tensor::Tensor Refiner::forward(
    const tensor::Tensor& reference,
    const tensor::Tensor& disparity,
    int width,
    int height) {
    tensor::Context& context = tensor::require_same_context(reference, disparity);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor reference_scaled = resize_2d(reference, width, height);
    tensor::Tensor disparity_scaled = resize_2d(disparity, width, height);
    tensor::Tensor joined = tensor::Tensor::cat({reference_scaled, disparity_scaled}, 1);
    tensor::Tensor value = input.forward(joined);
    for (ResidualBlock& block : residual) {
        value = block.forward(value);
    }
    return (output.forward(value) + disparity_scaled).relu();
}

Model::Model() {
    refiners.resize(3);
}

tensor::Tensor Model::forward(
    const tensor::Tensor& left,
    const tensor::Tensor& right) {
    tensor::Context& context = tensor::require_same_context(left, right);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor left_features = features.forward(left);
    tensor::Tensor right_features = features.forward(right);
    tensor::Tensor disparity = cost.forward(left_features, right_features);
    for (int i = 0; i < 3; ++i) {
        const int divisor = 1 << (2 - i);
        disparity = refiners[static_cast<size_t>(i)].forward(
            left, disparity,
            static_cast<int>(left.size(3)) / divisor,
            static_cast<int>(left.size(2)) / divisor);
    }
    return disparity;
}

} // namespace visual_perception::depth::stereonet
