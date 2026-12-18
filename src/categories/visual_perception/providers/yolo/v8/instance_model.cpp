#include "providers/yolo/v8/instance_model.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace visual_perception::yolo::v8 {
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

tensor::Tensor upscale_2x_nearest(tensor::Context& context, const tensor::Tensor& x) {
    ggml_tensor* up = ggml_upscale(
        context.native_handle(), x.as_ggml_4d(), 2, GGML_SCALE_MODE_NEAREST);
    if (!up) {
        throw std::runtime_error("YOLOv8 upscale_2x_nearest returned nullptr");
    }
    return tensor::Tensor::from_ggml(
        context, up, {x.size(0), x.size(1), x.size(2) * 2, x.size(3) * 2});
}

tensor::Tensor max_pool_5x5_stride1_pad2(tensor::Context& context, const tensor::Tensor& x) {
    ggml_tensor* pooled = ggml_pool_2d(
        context.native_handle(), x.as_ggml_4d(), GGML_OP_POOL_MAX, 5, 5, 1, 1, 2, 2);
    if (!pooled) {
        throw std::runtime_error("YOLOv8 max_pool_5x5_stride1_pad2 returned nullptr");
    }
    return tensor::Tensor::from_ggml(context, pooled, x.shape());
}

} // namespace

bool Config::valid() const {
    if (class_count <= 0 || reg_max <= 0 || detect_box_channels <= 0 ||
        detect_class_channels <= 0) return false;
    if (task == Task::instance_segmentation &&
        (mask_count <= 0 || mask_channels <= 0 || prototype_channels <= 0)) return false;
    if (task == Task::pose &&
        (keypoint_count <= 0 || (keypoint_dimensions != 2 && keypoint_dimensions != 3) ||
         keypoint_channels <= 0)) return false;
    if (task == Task::oriented_detection &&
        (angle_count != 1 || angle_channels <= 0)) return false;
    for (int layer : {0, 1, 3, 5, 7, 9, 16, 19}) {
        if (out_channels[layer] <= 0) return false;
    }
    for (int layer : {2, 4, 6, 8, 12, 15, 18, 21}) {
        if (out_channels[layer] <= 0 || hidden_channels[layer] <= 0 ||
            repeats[layer] <= 0) return false;
    }
    return true;
}

Config Config::from_source(const io::Source& source, int expected_classes,
                           int expected_reg_max, Task expected_task,
                           int expected_mask_count, int expected_keypoint_count,
                           int expected_keypoint_dimensions, int expected_angle_count,
                           std::string& error) {
    Config config;
    error.clear();
    config.task = expected_task;
    for (int layer : {0, 1, 3, 5, 7, 16, 19}) {
        config.out_channels[layer] = convolution_outputs(
            source, "model." + std::to_string(layer) + ".conv.weight");
    }
    for (int layer : {2, 4, 6, 8, 12, 15, 18, 21}) {
        const std::string base = "model." + std::to_string(layer);
        config.out_channels[layer] = convolution_outputs(source, base + ".cv2.conv.weight");
        const int cv1_outputs = convolution_outputs(source, base + ".cv1.conv.weight");
        config.hidden_channels[layer] = cv1_outputs / 2;
        while (source.find(base + ".m." + std::to_string(config.repeats[layer]) +
                           ".cv1.conv.weight")) {
            ++config.repeats[layer];
        }
    }
    config.out_channels[9] = convolution_outputs(source, "model.9.cv2.conv.weight");
    config.detect_box_channels = convolution_outputs(
        source, "model.22.cv2.0.0.conv.weight");
    config.detect_class_channels = convolution_outputs(
        source, "model.22.cv3.0.0.conv.weight");
    const int box_outputs = convolution_outputs(source, "model.22.cv2.0.2.weight");
    config.class_count = convolution_outputs(source, "model.22.cv3.0.2.weight");
    config.reg_max = box_outputs > 0 && box_outputs % 4 == 0 ? box_outputs / 4 : 0;
    if (config.task == Task::instance_segmentation) {
        config.mask_channels = convolution_outputs(source, "model.22.cv4.0.0.conv.weight");
        config.mask_count = convolution_outputs(source, "model.22.cv4.0.2.weight");
        config.prototype_channels = convolution_outputs(source, "model.22.proto.cv1.conv.weight");
        const int prototype_masks = convolution_outputs(source, "model.22.proto.cv3.conv.weight");
        for (int scale = 0; scale < 3; ++scale) {
            const std::string base = "model.22.cv4." + std::to_string(scale);
            if (convolution_outputs(source, base + ".0.conv.weight") != config.mask_channels ||
                convolution_outputs(source, base + ".1.conv.weight") != config.mask_channels ||
                convolution_outputs(source, base + ".2.weight") != config.mask_count) {
                error = "YOLOv8 Segment mask branch topology is inconsistent";
                return config;
            }
        }
        if (prototype_masks != config.mask_count || config.mask_count != expected_mask_count) {
            error = "YOLOv8 Segment prototype/mask metadata mismatch";
            return config;
        }
    } else if (config.task == Task::pose) {
        config.keypoint_count = expected_keypoint_count;
        config.keypoint_dimensions = expected_keypoint_dimensions;
        config.keypoint_channels = convolution_outputs(
            source, "model.22.cv4.0.0.conv.weight");
        const int keypoint_outputs = config.keypoint_count * config.keypoint_dimensions;
        for (int scale = 0; scale < 3; ++scale) {
            const std::string base = "model.22.cv4." + std::to_string(scale);
            if (convolution_outputs(source, base + ".0.conv.weight") != config.keypoint_channels ||
                convolution_outputs(source, base + ".1.conv.weight") != config.keypoint_channels ||
                convolution_outputs(source, base + ".2.weight") != keypoint_outputs) {
                error = "YOLOv8 Pose keypoint branch topology is inconsistent";
                return config;
            }
        }
    } else if (config.task == Task::oriented_detection) {
        config.angle_count = expected_angle_count;
        config.angle_channels = convolution_outputs(
            source, "model.22.cv4.0.0.conv.weight");
        for (int scale = 0; scale < 3; ++scale) {
            const std::string base = "model.22.cv4." + std::to_string(scale);
            if (convolution_outputs(source, base + ".0.conv.weight") != config.angle_channels ||
                convolution_outputs(source, base + ".1.conv.weight") != config.angle_channels ||
                convolution_outputs(source, base + ".2.weight") != config.angle_count) {
                error = "YOLOv8 OBB angle branch topology is inconsistent";
                return config;
            }
        }
    }
    if (!config.valid()) {
        error = "YOLOv8 tensor topology is incomplete or invalid";
    } else if (config.class_count != expected_classes || config.reg_max != expected_reg_max) {
        std::ostringstream message;
        message << "YOLOv8 metadata/topology mismatch: classes=" << config.class_count
                << "/" << expected_classes << ", reg_max=" << config.reg_max
                << "/" << expected_reg_max;
        error = message.str();
    }
    return config;
}

Conv::Conv(int, int, int kernel, int stride)
    : conv(stride, kernel / 2) {}

tensor::Tensor Conv::forward(tensor::Context& context, const tensor::Tensor& input) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    return conv.forward(context, input).silu();
}

Bottleneck::Bottleneck(int channels, bool shortcut)
    : shortcut_(shortcut),
      cv1(channels, channels, 3),
      cv2(channels, channels, 3) {}

tensor::Tensor Bottleneck::forward(tensor::Context& context, const tensor::Tensor& input) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor output = cv2.forward(context, cv1.forward(context, input));
    return shortcut_ ? (input + output) : output;
}

C2f::C2f(int input_channels, int output_channels, int hidden_channels,
         int repeats, bool shortcut)
    : hidden_channels_(hidden_channels),
      cv1(input_channels, hidden_channels * 2, 1),
      cv2(hidden_channels * (2 + repeats), output_channels, 1) {
    m.reserve(static_cast<size_t>(repeats));
    for (int index = 0; index < repeats; ++index) {
        m.emplace_back(hidden_channels, shortcut);
    }
}

tensor::Tensor C2f::forward(tensor::Context& context, const tensor::Tensor& input) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    (void)hidden_channels_;
    std::vector<tensor::Tensor> parts = cv1.forward(context, input).chunk(2, 1);
    tensor::Tensor last = parts[1];
    parts.reserve(2 + m.size());
    for (Bottleneck& block : m) {
        last = block.forward(context, last);
        parts.push_back(last);
    }
    return cv2.forward(context, tensor::Tensor::cat(parts, 1));
}

Sppf::Sppf(int input_channels, int output_channels)
    : cv1(input_channels, input_channels / 2, 1),
      cv2(input_channels * 2, output_channels, 1) {}

tensor::Tensor Sppf::forward(tensor::Context& context, const tensor::Tensor& input) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor first = cv1.forward(context, input);
    tensor::Tensor second = max_pool_5x5_stride1_pad2(context, first);
    tensor::Tensor third = max_pool_5x5_stride1_pad2(context, second);
    tensor::Tensor fourth = max_pool_5x5_stride1_pad2(context, third);
    tensor::Tensor joined = tensor::Tensor::cat({first, second, third, fourth}, 1);
    return cv2.forward(context, joined);
}

HeadBranch::HeadBranch(int input_channels, int hidden_channels, int output_channels)
    : first_(input_channels, hidden_channels, 3),
      second_(hidden_channels, hidden_channels, 3),
      output_(1, 0) {
    (void)output_channels;
}

tensor::Tensor HeadBranch::forward(tensor::Context& context, const tensor::Tensor& input) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    return output_.forward(context, second_.forward(context, first_.forward(context, input)));
}

Proto::Proto(const Config& config)
    : cv1(config.out_channels[15], config.prototype_channels, 3),
      cv2(config.prototype_channels, config.prototype_channels, 3),
      cv3(config.prototype_channels, config.mask_count, 1) {
    upsample.stride[0] = 2;
    upsample.stride[1] = 2;
}

tensor::Tensor Proto::forward(tensor::Context& context, const tensor::Tensor& input) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor value = cv1.forward(context, input);
    value = upsample.forward(context, value);
    value = cv2.forward(context, value);
    return cv3.forward(context, value);
}

Detect::Detect(const Config& config)
    : reg_max_(config.reg_max),
      class_count_(config.class_count),
      extra_count_(config.task == Task::instance_segmentation
                       ? config.mask_count
                       : (config.task == Task::pose
                              ? config.keypoint_count * config.keypoint_dimensions
                              : (config.task == Task::oriented_detection
                                     ? config.angle_count : 0))) {
    const std::array<int, 3> inputs = {
        config.out_channels[15], config.out_channels[18], config.out_channels[21]};
    cv2.reserve(inputs.size());
    cv3.reserve(inputs.size());
    for (int input : inputs) {
        cv2.emplace_back(input, config.detect_box_channels, config.reg_max * 4);
        cv3.emplace_back(input, config.detect_class_channels, config.class_count);
    }
    if (config.task == Task::instance_segmentation) {
        proto.emplace(config);
        cv4.emplace();
        cv4->reserve(inputs.size());
        for (int input : inputs) {
            cv4->emplace_back(input, config.mask_channels, config.mask_count);
        }
    } else if (config.task == Task::pose) {
        cv4.emplace();
        cv4->reserve(inputs.size());
        for (int input : inputs) {
            cv4->emplace_back(input, config.keypoint_channels, extra_count_);
        }
    } else if (config.task == Task::oriented_detection) {
        cv4.emplace();
        cv4->reserve(inputs.size());
        for (int input : inputs) {
            cv4->emplace_back(input, config.angle_channels, config.angle_count);
        }
    }
}

tensor::Tensor Detect::forward_scale(
    tensor::Context& context, const tensor::Tensor& input, size_t scale) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor boxes = cv2[scale].forward(context, input);
    tensor::Tensor classes = cv3[scale].forward(context, input);
    if (cv4.has_value()) {
        tensor::Tensor extra = (*cv4)[scale].forward(context, input);
        return tensor::Tensor::cat({boxes, classes, extra}, 1);
    }
    return tensor::Tensor::cat({boxes, classes}, 1);
}

tensor::Tensor Detect::forward_prototypes(
    tensor::Context& context, const tensor::Tensor& input) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    return proto.has_value() ? proto->forward(context, input) : tensor::Tensor{};
}

Graph::Graph(const Config& config)
    : layer0_(3, config.out_channels[0], 3, 2),
      layer1_(config.out_channels[0], config.out_channels[1], 3, 2),
      layer2_(config.out_channels[1], config.out_channels[2],
              config.hidden_channels[2], config.repeats[2], true),
      layer3_(config.out_channels[2], config.out_channels[3], 3, 2),
      layer4_(config.out_channels[3], config.out_channels[4],
              config.hidden_channels[4], config.repeats[4], true),
      layer5_(config.out_channels[4], config.out_channels[5], 3, 2),
      layer6_(config.out_channels[5], config.out_channels[6],
              config.hidden_channels[6], config.repeats[6], true),
      layer7_(config.out_channels[6], config.out_channels[7], 3, 2),
      layer8_(config.out_channels[7], config.out_channels[8],
              config.hidden_channels[8], config.repeats[8], true),
      layer9_(config.out_channels[8], config.out_channels[9]),
      layer12_(config.out_channels[9] + config.out_channels[6],
               config.out_channels[12], config.hidden_channels[12],
               config.repeats[12], false),
      layer15_(config.out_channels[12] + config.out_channels[4],
               config.out_channels[15], config.hidden_channels[15],
               config.repeats[15], false),
      layer16_(config.out_channels[15], config.out_channels[16], 3, 2),
      layer18_(config.out_channels[16] + config.out_channels[12],
               config.out_channels[18], config.hidden_channels[18],
               config.repeats[18], false),
      layer19_(config.out_channels[18], config.out_channels[19], 3, 2),
      layer21_(config.out_channels[19] + config.out_channels[9],
               config.out_channels[21], config.hidden_channels[21],
               config.repeats[21], false),
      layer22_(config) {}

tensor::Tensor Graph::forward(tensor::Context& context, const tensor::Tensor& input) {
    return forward_outputs(context, input).predictions;
}

Outputs Graph::forward_outputs(tensor::Context& context, const tensor::Tensor& input) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor x0 = layer0_.forward(context, input);
    tensor::Tensor x1 = layer1_.forward(context, x0);
    tensor::Tensor x2 = layer2_.forward(context, x1);
    tensor::Tensor x3 = layer3_.forward(context, x2);
    tensor::Tensor x4 = layer4_.forward(context, x3);
    tensor::Tensor x5 = layer5_.forward(context, x4);
    tensor::Tensor x6 = layer6_.forward(context, x5);
    tensor::Tensor x7 = layer7_.forward(context, x6);
    tensor::Tensor x8 = layer8_.forward(context, x7);
    tensor::Tensor x9 = layer9_.forward(context, x8);
    tensor::Tensor x12 = layer12_.forward(
        context, tensor::Tensor::cat({upscale_2x_nearest(context, x9), x6}, 1));
    tensor::Tensor x15 = layer15_.forward(
        context, tensor::Tensor::cat({upscale_2x_nearest(context, x12), x4}, 1));
    tensor::Tensor x16 = layer16_.forward(context, x15);
    tensor::Tensor x18 = layer18_.forward(context, tensor::Tensor::cat({x16, x12}, 1));
    tensor::Tensor x19 = layer19_.forward(context, x18);
    tensor::Tensor x21 = layer21_.forward(context, tensor::Tensor::cat({x19, x9}, 1));

    auto flatten = [&](const tensor::Tensor& feature, size_t scale) -> tensor::Tensor {
        tensor::Tensor value = layer22_.forward_scale(context, feature, scale).contiguous();
        return value.reshape({layer22_.prediction_channels(), value.size(2) * value.size(3)});
    };
    tensor::Tensor p3 = flatten(x15, 0);
    tensor::Tensor p4 = flatten(x18, 1);
    tensor::Tensor p5 = flatten(x21, 2);
    Outputs outputs;
    outputs.predictions = tensor::Tensor::cat({p3, p4, p5}, 1);
    outputs.prototypes = layer22_.forward_prototypes(context, x15);
    return outputs;
}

Model::Model(Config config)
    : config_(std::move(config)), model(config_) {}

tensor::Tensor Model::forward(tensor::Context& context, const tensor::Tensor& input) {
    return model.forward(context, input);
}

Outputs Model::forward_outputs(tensor::Context& context, const tensor::Tensor& input) {
    return model.forward_outputs(context, input);
}

} // namespace visual_perception::yolo::v8
