#pragma once

#include "providers/yolo/v8/instance_model.h"

#include <array>
#include <string>

namespace visual_perception::yolo::v8::classification {

struct Config {
    std::array<int, 10> out_channels{};
    std::array<int, 10> hidden_channels{};
    std::array<int, 10> repeats{};
    int head_channels = 0;
    int class_count = 0;

    bool valid() const;
    static Config from_source(const io::Source& source,
                              int expected_classes, std::string& error);
};

class Classify final : public nn::Module {
public:
    explicit Classify(const Config& config);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

    NN_MODULE(conv, linear)

private:
    Conv conv;
    nn::Linear linear;
};

class Graph final : public nn::Module {
public:
    explicit Graph(const Config& config);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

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
    Classify layer9_;
};

class Model final : public nn::Module {
public:
    explicit Model(Config config);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
    const Config& config() const { return config_; }

    NN_MODULE(model)

private:
    Config config_;
    Graph model;
};

} // namespace visual_perception::yolo::v8::classification
