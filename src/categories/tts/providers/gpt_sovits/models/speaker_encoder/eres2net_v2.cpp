#include "providers/gpt_sovits/models/speaker_encoder/eres2net_v2.h"

#include "gguf.h"
#include "io/gguf.h"
#include "io/load.h"
#include "ops/ops.h"
#include "runtime/executor.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <memory>

namespace gpt_sovits {
namespace {

tensor::Tensor hard_relu(tensor::Context& context, const tensor::Tensor& input) {
    ggml_tensor* clamped = ggml_clamp(context.native_handle(), input.as_ggml_nd(), 0.0f, 20.0f);
    return tensor::Tensor::from_ggml(context, clamped, input.shape());
}

} // namespace

tensor::Tensor SpeakerAFF::forward(
    tensor::Context& context, const tensor::Tensor& x, const tensor::Tensor& residual
) {
    tensor::Tensor joined = tensor::Tensor::cat({x, residual}, 1);
    tensor::Tensor attention =
        second.forward(context, first.forward(context, joined).silu()).tanh() + 1.0f;
    tensor::Tensor inverse = attention * (-1.0f) + 2.0f;
    return x * attention + residual * inverse;
}

ERes2NetV2Block::ERes2NetV2Block(
    int input_channels,
    int planes,
    int stride,
    bool use_aff,
    int base_width,
    int scale,
    int expansion
) : width_(static_cast<int>(std::floor(planes * (base_width / 64.0)))),
    scale_(scale), use_aff_(use_aff) {
    first.stride_width = stride;
    first.stride_height = stride;
    branches.resize(static_cast<size_t>(scale_));
    for (int i = 0; i < scale_; ++i) {
        nn::Conv2d& branch = branches[static_cast<size_t>(i)];
        branch.padding_width = 1;
        branch.padding_height = 1;
        if (i > 0 && use_aff_) fusions.emplace_back();
    }
    if (stride != 1 || input_channels != expansion * planes) {
        shortcut.emplace(stride, 0);
    }
}

tensor::Tensor ERes2NetV2Block::forward(tensor::Context& context, const tensor::Tensor& input) {
    tensor::Tensor residual = shortcut.has_value() ? shortcut->forward(context, input) : input;
    tensor::Tensor expanded = hard_relu(context, first.forward(context, input));
    tensor::Tensor previous;
    tensor::Tensor joined;
    for (int i = 0; i < scale_; ++i) {
        tensor::Tensor current = expanded.slice(1, i * width_, (i + 1) * width_).contiguous();
        if (i > 0) {
            current = use_aff_
                ? fusions[static_cast<size_t>(i - 1)].forward(context, previous, current)
                : (previous + current);
        }
        current = hard_relu(context, branches[static_cast<size_t>(i)].forward(context, current));
        previous = current;
        joined = joined.defined() ? tensor::Tensor::cat({joined, current}, 1) : current;
    }
    tensor::Tensor projected = output.forward(context, joined);
    return hard_relu(context, projected + residual);
}

ERes2NetV2Stage::ERes2NetV2Stage(
    int input_channels,
    int planes,
    int block_count,
    int stride,
    bool use_aff
) {
    blocks.reserve(static_cast<size_t>(block_count));
    blocks.emplace_back(input_channels, planes, stride, use_aff);
    for (int i = 1; i < block_count; ++i) {
        blocks.emplace_back(planes * 4, planes, 1, use_aff);
    }
}

tensor::Tensor ERes2NetV2Stage::forward(tensor::Context& context, const tensor::Tensor& input) {
    tensor::Tensor x = input;
    for (size_t i = 0; i < blocks.size(); ++i) {
        x = blocks[i].forward(context, x);
    }
    return x;
}

ERes2NetV2::ERes2NetV2() {
    input.padding_width = 1;
    input.padding_height = 1;

    const auto mark_high_conv = [](auto& mod) {
        mod.for_each_parameter([](std::string_view, nn::Parameter& p) {
            if (p.spec().usage == nn::Parameter::Usage::conv2d_weight) {
                p.set_sensitivity(nn::Parameter::Sensitivity::high);
            }
        });
    };

    input.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    stage3_downsample.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    mark_high_conv(output_fusion);
    mark_high_conv(stage1);
    mark_high_conv(stage2);
    mark_high_conv(stage3);
    for (ERes2NetV2Block& block : stage4.blocks) {
        for (SpeakerAFF& fusion : block.fusions) {
            mark_high_conv(fusion);
        }
    }
}

bool ERes2NetV2::load(const std::string& path, ggml_backend_t selected_backend) {
    if (!selected_backend) return false;
    std::unique_ptr<io::GGUFSource> source;
    try {
        source = std::make_unique<io::GGUFSource>(path);
    } catch (const std::exception& error) {
        std::cerr << "[ERes2NetV2] " << error.what() << '\n';
        return false;
    }
    const gguf_context* metadata = source->metadata_context();
    const int architecture_key = gguf_find_key(metadata, "general.architecture");
    if (architecture_key < 0 || gguf_get_kv_type(metadata, architecture_key) != GGUF_TYPE_STRING ||
        std::string(gguf_get_val_str(metadata, architecture_key)) != "gpt_sovits_eres2net_v2") {
        std::cerr << "[ERes2NetV2] Invalid architecture metadata.\n";
        return false;
    }
    io::LoadResult loaded = io::load_into(*this, *source, selected_backend);
    if (!loaded) {
        std::cerr << "[ERes2NetV2] " << loaded.error << '\n';
        return false;
    }
    to(selected_backend);
    return true;
}

tensor::Tensor ERes2NetV2::forward(tensor::Context& context, const tensor::Tensor& fbank) {
    ggml_context* ctx = context.native_handle();
    tensor::Tensor stem = input.forward(context, fbank).relu();
    tensor::Tensor first_stage = stage1.forward(context, stem);
    tensor::Tensor second_stage = stage2.forward(context, first_stage);
    tensor::Tensor third_stage = stage3.forward(context, second_stage);
    tensor::Tensor fourth_stage = stage4.forward(context, third_stage);
    tensor::Tensor downsampled = stage3_downsample.forward(context, third_stage);
    tensor::Tensor fused = output_fusion.forward(context, fourth_stage, downsampled);
    ggml_tensor* temporal_mean = ggml_mean(ctx, fused.as_ggml_4d());
    const int64_t nelems = ggml_nelements(temporal_mean);
    return tensor::Tensor::from_ggml(
        context, ggml_reshape_1d(ctx, temporal_mean, nelems), {nelems});
}

bool ERes2NetV2Runner::encode(
    const std::vector<float>& fbank,
    int frame_count,
    std::vector<float>& embedding
) {
    if (!backend_ || frame_count <= 0 ||
        fbank.size() != static_cast<size_t>(frame_count) * 80) return false;
    const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(backend_);
    tensor::Context context(backend_, policy);
    tensor::Tensor input_tensor = context.input<float>(
        "speaker_encoder.fbank", {1, 1, 80, frame_count});
    tensor::Tensor output = model_.forward(context, input_tensor);
    if (!output.defined() || output.numel() != 20480) return false;
    try {
        runtime::Executor executor(backend_, workspace_, policy);
        runtime::Graph graph = executor.build(context, output);
        graph.set_input<float>(input_tensor, fbank);
        graph.run();
        embedding.resize(20480);
        graph.read_output<float>(output, embedding.data(), embedding.size());
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

} // namespace gpt_sovits
