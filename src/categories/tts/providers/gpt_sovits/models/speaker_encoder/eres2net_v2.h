#pragma once

#include "nn/nn.h"
#include "runtime/workspace.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <optional>
#include <string>
#include <vector>

namespace gpt_sovits {

struct SpeakerAFF : public nn::Module {
    nn::Conv2d first;
    nn::Conv2d second;

    NN_MODULE(first, second)

    tensor::Tensor forward(
        tensor::Context& context, const tensor::Tensor& x, const tensor::Tensor& residual);
};

struct ERes2NetV2Block : public nn::Module {
    nn::Conv2d first;
    std::vector<nn::Conv2d> branches;
    nn::Conv2d output;
    std::vector<SpeakerAFF> fusions;
    std::optional<nn::Conv2d> shortcut;

    NN_MODULE(first, branches, output, fusions, shortcut)

    ERes2NetV2Block(
        int input_channels,
        int planes,
        int stride,
        bool use_aff,
        int base_width = 24,
        int scale = 4,
        int expansion = 4);

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

private:
    int width_ = 0;
    int scale_ = 0;
    bool use_aff_ = false;
};

struct ERes2NetV2Stage : public nn::Module {
    std::vector<ERes2NetV2Block> blocks;

    NN_MODULE(blocks)

    ERes2NetV2Stage(
        int input_channels,
        int planes,
        int block_count,
        int stride,
        bool use_aff);

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class ERes2NetV2 : public nn::Module {
public:
    nn::Conv2d input;
    ERes2NetV2Stage stage1{64, 64, 3, 1, false};
    ERes2NetV2Stage stage2{256, 128, 4, 2, false};
    ERes2NetV2Stage stage3{512, 256, 6, 2, true};
    ERes2NetV2Stage stage4{1024, 512, 3, 2, true};
    nn::Conv2d stage3_downsample{2, 1};
    SpeakerAFF output_fusion;

    NN_MODULE(input, stage1, stage2, stage3, stage4, stage3_downsample, output_fusion)

    ERes2NetV2();

    bool load(const std::string& path, ggml_backend_t backend);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& fbank);
};

class ERes2NetV2Runner {
public:
    ERes2NetV2Runner(ERes2NetV2& model, ggml_backend_t backend, runtime::Workspace* workspace = nullptr)
        : model_(model), backend_(backend), workspace_(workspace) {}

    bool encode(const std::vector<float>& fbank, int frame_count, std::vector<float>& embedding);

private:
    ERes2NetV2& model_;
    ggml_backend_t backend_ = nullptr;
    runtime::Workspace* workspace_ = nullptr;
};

} // namespace gpt_sovits
