#include "providers/yolo/v8/classification_model.h"

#include <sstream>
#include <stdexcept>
#include <utility>

namespace visual_perception::yolo::v8::classification {
namespace {

tensor::Shape logical_shape(const io::TensorInfo& info) {
    return info.logical_shape.empty()
        ? info.layout.logical_shape(info.storage_shape)
        : info.logical_shape;
}

int convolution_outputs(const io::Source& source, const std::string& name) {
    const std::optional<size_t> index = source.find(name);
    if (!index) return 0;
    const tensor::Shape shape = logical_shape(source.info(*index));
    return shape.size() == 4 && shape[3] > 0 ? static_cast<int>(shape[3]) : 0;
}

int linear_outputs(const io::Source& source, const std::string& name) {
    const std::optional<size_t> index = source.find(name);
    if (!index) return 0;
    const tensor::Shape shape = logical_shape(source.info(*index));
    return shape.size() == 2 && shape[1] > 0 ? static_cast<int>(shape[1]) : 0;
}

} // namespace

bool Config::valid() const {
    if (head_channels <= 0 || class_count <= 0) return false;
    for (int layer : {0, 1, 3, 5, 7}) {
        if (out_channels[layer] <= 0) return false;
    }
    for (int layer : {2, 4, 6, 8}) {
        if (out_channels[layer] <= 0 || hidden_channels[layer] <= 0 ||
            repeats[layer] <= 0) return false;
    }
    return true;
}

Config Config::from_source(const io::Source& source,
                           int expected_classes, std::string& error) {
    Config config;
    error.clear();
    for (int layer : {0, 1, 3, 5, 7}) {
        config.out_channels[layer] = convolution_outputs(
            source, "model." + std::to_string(layer) + ".conv.weight");
    }
    for (int layer : {2, 4, 6, 8}) {
        const std::string base = "model." + std::to_string(layer);
        config.out_channels[layer] = convolution_outputs(source, base + ".cv2.conv.weight");
        const int cv1_outputs = convolution_outputs(source, base + ".cv1.conv.weight");
        config.hidden_channels[layer] = cv1_outputs / 2;
        while (source.find(base + ".m." + std::to_string(config.repeats[layer]) +
                           ".cv1.conv.weight")) {
            ++config.repeats[layer];
        }
    }
    config.head_channels = convolution_outputs(source, "model.9.conv.conv.weight");
    config.class_count = linear_outputs(source, "model.9.linear.weight");
    if (!config.valid()) {
        error = "YOLOv8 Classify tensor topology is incomplete or invalid";
    } else if (config.class_count != expected_classes) {
        std::ostringstream message;
        message << "YOLOv8 Classify metadata/topology mismatch: classes="
                << config.class_count << "/" << expected_classes;
        error = message.str();
    }
    return config;
}

Classify::Classify(const Config& config)
    : conv(config.out_channels[8], config.head_channels, 1) {}

tensor::Tensor Classify::forward(tensor::Context& context, const tensor::Tensor& input) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor value = conv.forward(context, input);
    const int k_w = static_cast<int>(value.size(3));
    const int k_h = static_cast<int>(value.size(2));
    ggml_tensor* pooled = ggml_pool_2d(
        context.native_handle(), value.as_ggml_4d(), GGML_OP_POOL_AVG,
        k_w, k_h, k_w, k_h, 0, 0);
    if (!pooled) {
        throw std::runtime_error("YOLOv8 Classify ggml_pool_2d returned nullptr");
    }
    tensor::Tensor feat = tensor::Tensor::from_ggml(
        context, pooled, {value.size(0), value.size(1)});
    return linear.forward(context, feat);
}

Graph::Graph(const Config& config)
    : layer0_(3, config.out_channels[0], 3, 2),
      layer1_(config.out_channels[0], config.out_channels[1], 3, 2),
      layer2_(config.out_channels[1], config.out_channels[2], config.hidden_channels[2],
              config.repeats[2], true),
      layer3_(config.out_channels[2], config.out_channels[3], 3, 2),
      layer4_(config.out_channels[3], config.out_channels[4], config.hidden_channels[4],
              config.repeats[4], true),
      layer5_(config.out_channels[4], config.out_channels[5], 3, 2),
      layer6_(config.out_channels[5], config.out_channels[6], config.hidden_channels[6],
              config.repeats[6], true),
      layer7_(config.out_channels[6], config.out_channels[7], 3, 2),
      layer8_(config.out_channels[7], config.out_channels[8], config.hidden_channels[8],
              config.repeats[8], true),
      layer9_(config) {}

tensor::Tensor Graph::forward(tensor::Context& context, const tensor::Tensor& input) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor x = layer0_.forward(context, input);
    x = layer1_.forward(context, x);
    x = layer2_.forward(context, x);
    x = layer3_.forward(context, x);
    x = layer4_.forward(context, x);
    x = layer5_.forward(context, x);
    x = layer6_.forward(context, x);
    x = layer7_.forward(context, x);
    x = layer8_.forward(context, x);
    return layer9_.forward(context, x);
}

Model::Model(Config config)
    : config_(std::move(config)), model(config_) {}

tensor::Tensor Model::forward(tensor::Context& context, const tensor::Tensor& input) {
    return model.forward(context, input);
}

} // namespace visual_perception::yolo::v8::classification
