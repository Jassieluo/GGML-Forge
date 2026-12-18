#pragma once

#include "io/source.h"
#include "nn/nn.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace visual_perception::yolo::v8 {

enum class Task {
    detection,
    instance_segmentation,
    pose,
    oriented_detection,
};

struct Outputs {
    tensor::Tensor predictions;
    tensor::Tensor prototypes;
};

struct Config {
    std::array<int, 23> out_channels{};
    std::array<int, 23> hidden_channels{};
    std::array<int, 23> repeats{};
    int detect_box_channels = 0;
    int detect_class_channels = 0;
    int reg_max = 0;
    int class_count = 0;
    Task task = Task::detection;
    int mask_count = 0;
    int mask_channels = 0;
    int prototype_channels = 0;
    int keypoint_count = 0;
    int keypoint_dimensions = 0;
    int keypoint_channels = 0;
    int angle_count = 0;
    int angle_channels = 0;

    bool valid() const;
    static Config from_source(const io::Source& source, int expected_classes,
                              int expected_reg_max, Task expected_task,
                              int expected_mask_count, int expected_keypoint_count,
                              int expected_keypoint_dimensions, int expected_angle_count,
                              std::string& error);
};

class Conv final : public nn::Module {
public:
    Conv(int input_channels, int output_channels, int kernel, int stride = 1);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(conv)

private:
    nn::Conv2d conv;
};

class Bottleneck final : public nn::Module {
public:
    Bottleneck(int channels, bool shortcut);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(cv1, cv2)

private:
    bool shortcut_ = false;
    Conv cv1;
    Conv cv2;
};

class C2f final : public nn::Module {
public:
    C2f(int input_channels, int output_channels, int hidden_channels,
        int repeats, bool shortcut);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(cv1, cv2, m)

private:
    int hidden_channels_ = 0;
    Conv cv1;
    Conv cv2;
    std::vector<Bottleneck> m;
};

class Sppf final : public nn::Module {
public:
    Sppf(int input_channels, int output_channels);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(cv1, cv2)

private:
    Conv cv1;
    Conv cv2;
};

class HeadBranch final : public nn::Module {
public:
    HeadBranch(int input_channels, int hidden_channels, int output_channels);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("0", self.first_);
        fn("1", self.second_);
        fn("2", self.output_);
    }

private:
    Conv first_;
    Conv second_;
    nn::Conv2d output_;
};

class Proto final : public nn::Module {
public:
    explicit Proto(const Config& config);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(cv1, upsample, cv2, cv3)

private:
    Conv cv1;
    nn::ConvTranspose2d upsample;
    Conv cv2;
    Conv cv3;
};

class Detect final : public nn::Module {
public:
    explicit Detect(const Config& config);
    tensor::Tensor forward_scale(
        tensor::Context& context, const tensor::Tensor& input, size_t scale);
    tensor::Tensor forward_prototypes(
        tensor::Context& context, const tensor::Tensor& input);
    int output_channels() const { return reg_max_ * 4 + class_count_; }
    int prediction_channels() const { return output_channels() + extra_count_; }
    bool has_masks() const { return proto.has_value(); }

    NN_MODULE(cv2, cv3, proto, cv4)

private:
    int reg_max_ = 0;
    int class_count_ = 0;
    int extra_count_ = 0;
    std::vector<HeadBranch> cv2;
    std::vector<HeadBranch> cv3;
    std::optional<Proto> proto;
    std::optional<std::vector<HeadBranch>> cv4;
};

class Graph final : public nn::Module {
public:
    explicit Graph(const Config& config);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
    Outputs forward_outputs(tensor::Context& context, const tensor::Tensor& input);

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("0", self.layer0_);
        fn("1", self.layer1_);
        fn("2", self.layer2_);
        fn("3", self.layer3_);
        fn("4", self.layer4_);
        fn("5", self.layer5_);
        fn("6", self.layer6_);
        fn("7", self.layer7_);
        fn("8", self.layer8_);
        fn("9", self.layer9_);
        fn("12", self.layer12_);
        fn("15", self.layer15_);
        fn("16", self.layer16_);
        fn("18", self.layer18_);
        fn("19", self.layer19_);
        fn("21", self.layer21_);
        fn("22", self.layer22_);
    }

private:
    Conv layer0_;
    Conv layer1_;
    C2f layer2_;
    Conv layer3_;
    C2f layer4_;
    Conv layer5_;
    C2f layer6_;
    Conv layer7_;
    C2f layer8_;
    Sppf layer9_;
    C2f layer12_;
    C2f layer15_;
    Conv layer16_;
    C2f layer18_;
    Conv layer19_;
    C2f layer21_;
    Detect layer22_;
};

class Model final : public nn::Module {
public:
    explicit Model(Config config);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
    Outputs forward_outputs(tensor::Context& context, const tensor::Tensor& input);
    const Config& config() const { return config_; }

    NN_MODULE(model)

private:
    Config config_;
    Graph model;
};

} // namespace visual_perception::yolo::v8
