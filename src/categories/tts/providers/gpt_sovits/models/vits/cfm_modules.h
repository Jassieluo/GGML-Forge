#pragma once

#include "nn/nn.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <optional>
#include <vector>

namespace gpt_sovits::vits {

// Conditional flow-matching modules used by the GPT-SoVITS decoder.

class TimestepEmbedding final : public nn::Module {
public:
    nn::Linear first;
    nn::Linear second;

    NN_MODULE(first, second)

    TimestepEmbedding();
    tensor::Tensor forward(tensor::Context& context, float value, int frequency_dim);
};

class ConvNeXtV2Block final : public nn::Module {
public:
    nn::Conv1d depthwise;
    nn::LayerNorm norm;
    nn::Linear pointwise_in;
    nn::Linear pointwise_out;
    nn::Parameter grn_beta = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine);
    nn::Parameter grn_gamma = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine);

    NN_MODULE(depthwise, norm, pointwise_in, pointwise_out, grn_beta, grn_gamma)

    ConvNeXtV2Block();
    tensor::Tensor forward(
        tensor::Context& context, const tensor::Tensor& x, int intermediate_dim);
};

class PositionConvolution final : public nn::Module {
public:
    nn::Conv1d first;
    nn::Conv1d second;

    NN_MODULE(first, second)

    PositionConvolution();
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x);
};

class AdaLNFinal final : public nn::Module {
public:
    nn::Linear linear;

    NN_MODULE(linear)

    AdaLNFinal();
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& embedding,
        int dimension);
};

class FlowMatchingEstimator final : public nn::Module {
public:
    explicit FlowMatchingEstimator(bool use_step_embedding = true);

    NN_MODULE(
        input_projection, output_projection, delta_embedding, time_embedding,
        position_convolution, text_blocks, transformer_blocks, final_norm)

    bool has_step_embedding() const noexcept {
        return use_step_embedding_ && delta_embedding.has_value();
    }
    int num_blocks() const noexcept {
        return static_cast<int>(transformer_blocks.size());
    }

    tensor::Tensor embed_delta(tensor::Context& context, float value);
    tensor::Tensor embed_time(tensor::Context& context, float value);
    tensor::Tensor encode_text(
        tensor::Context& context, const tensor::Tensor& text, int64_t sequence_length);
    tensor::Tensor trunk(
        tensor::Context& context,
        const tensor::Tensor& state,
        const tensor::Tensor& prompt,
        const tensor::Tensor& text);
    tensor::Tensor run_blocks(
        tensor::Context& context,
        const tensor::Tensor& hidden,
        const tensor::Tensor& condition,
        const tensor::Tensor& positions,
        int start_block,
        int end_block);
    tensor::Tensor head(
        tensor::Context& context,
        const tensor::Tensor& hidden,
        const tensor::Tensor& condition);
    tensor::Tensor velocity(
        tensor::Context& context,
        const tensor::Tensor& state,
        const tensor::Tensor& prompt,
        const tensor::Tensor& condition,
        const tensor::Tensor& text,
        const tensor::Tensor& positions);
    bool is_bound() const noexcept { return input_projection.weight.is_bound(); }

private:
    bool use_step_embedding_ = true;
    nn::Linear input_projection;
    nn::Linear output_projection;
    std::optional<TimestepEmbedding> delta_embedding;
    TimestepEmbedding time_embedding;
    PositionConvolution position_convolution;
    std::vector<ConvNeXtV2Block> text_blocks;
    std::vector<nn::DiTBlock> transformer_blocks;
    AdaLNFinal final_norm;
};

} // namespace gpt_sovits::vits
