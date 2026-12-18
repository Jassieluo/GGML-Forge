#include "providers/gpt_sovits/models/vits/cfm_modules.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace gpt_sovits::vits {
namespace {

tensor::Tensor conv1d_tc(nn::Conv1d& conv, tensor::Context& context, const tensor::Tensor& x_tc) {
    return conv.forward(context, x_tc.transpose(0, 1).contiguous()).transpose(0, 1).contiguous();
}

} // namespace

TimestepEmbedding::TimestepEmbedding() = default;

tensor::Tensor TimestepEmbedding::forward(tensor::Context& context, float value, int frequency_dim) {
    std::vector<float> frequencies(static_cast<size_t>(frequency_dim));
    const int half = frequency_dim / 2;
    const double factor = std::log(10000.0) / (half - 1);
    for (int i = 0; i < half; ++i) {
        const float angle = 1000.0f * value * static_cast<float>(std::exp(-i * factor));
        frequencies[static_cast<size_t>(i)] = std::sin(angle);
        frequencies[static_cast<size_t>(i + half)] = std::cos(angle);
    }
    tensor::Tensor encoded = context.constant<float>(
        "vits.timestep", {frequency_dim}, frequencies);
    return second.forward(context, first.forward(context, encoded).silu());
}

ConvNeXtV2Block::ConvNeXtV2Block() {
    depthwise.groups = 512;
    depthwise.padding = 3;
    norm.eps = 1e-6f;
}

tensor::Tensor ConvNeXtV2Block::forward(
    tensor::Context& context,
    const tensor::Tensor& x,
    int intermediate_dim
) {
    ggml_context* ctx = context.native_handle();
    tensor::Tensor residual = x;
    tensor::Tensor value = conv1d_tc(depthwise, context, x);
    value = norm.forward(context, value);
    value = pointwise_in.forward(context, value);
    nn::GELU gelu_erf(false);
    value = gelu_erf.forward(context, value);

    ggml_tensor* val_raw = value.as_ggml_2d();
    ggml_tensor* squared = ggml_sqr(ctx, val_raw);
    ggml_tensor* sums = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, squared)));
    ggml_tensor* magnitude = ggml_cont(ctx, ggml_transpose(ctx, ggml_sqrt(ctx, sums)));
    ggml_tensor* mean = ggml_scale(ctx, ggml_sum_rows(ctx, magnitude), 1.0f / intermediate_dim);
    ggml_tensor* normalized = ggml_div(ctx, magnitude, nn::F::detail::add_scalar(ctx, mean, 1e-6f));
    ggml_tensor* modulated = ggml_mul(ctx, val_raw, ggml_repeat(ctx, normalized, val_raw));
    modulated = ggml_mul(ctx, modulated, ggml_repeat(ctx, grn_gamma.tensor(), modulated));
    ggml_tensor* grn_out = ggml_add(
        ctx,
        ggml_add(ctx, modulated, ggml_repeat(ctx, grn_beta.tensor(), modulated)),
        val_raw);
    tensor::Tensor out_t = tensor::Tensor::from_ggml(context, grn_out, value.shape());
    return residual + pointwise_out.forward(context, out_t);
}

PositionConvolution::PositionConvolution() {
    first.groups = 16;
    first.padding = 15;
    second.groups = 16;
    second.padding = 15;
}

tensor::Tensor PositionConvolution::forward(tensor::Context& context, const tensor::Tensor& x) {
    tensor::Tensor h = nn::F::mish(context, conv1d_tc(first, context, x));
    return nn::F::mish(context, conv1d_tc(second, context, h));
}

AdaLNFinal::AdaLNFinal() = default;

tensor::Tensor AdaLNFinal::forward(
    tensor::Context& context,
    const tensor::Tensor& x,
    const tensor::Tensor& embedding,
    int dimension
) {
    tensor::Tensor projected = linear.forward(context, embedding.silu()).reshape({1, 2 * dimension});
    std::vector<tensor::Tensor> parts = projected.chunk(2, -1);
    ggml_tensor* norm_raw = ggml_norm(context.native_handle(), x.as_ggml_2d(), 1e-6f);
    tensor::Tensor normalized = tensor::Tensor::from_ggml(context, norm_raw, x.shape());
    return normalized * (parts[0] + 1.0f) + parts[1];
}

FlowMatchingEstimator::FlowMatchingEstimator(bool use_step_embedding)
    : use_step_embedding_(use_step_embedding) {
    if (use_step_embedding_) {
        delta_embedding.emplace();
        delta_embedding->first.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        delta_embedding->second.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    }
    input_projection.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    output_projection.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    final_norm.linear.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    position_convolution.first.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    position_convolution.second.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    time_embedding.first.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    time_embedding.second.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

    text_blocks.resize(4);
    transformer_blocks.resize(22);
    for (int i = 0; i < 22; ++i) {
        nn::DiTBlock& block = transformer_blocks[static_cast<size_t>(i)];
        block.attn.n_heads = 16;
        block.attn.head_dim = 64;
        block.attn.rope_mode = nn::MultiHeadAttention::RoPEMode::FirstHeadOnly;
        block.ff_norm_eps = 1e-6f;
        if (i == 0 || i == 21) {
            block.attn.v_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
            block.attn.out_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        }
    }
}

tensor::Tensor FlowMatchingEstimator::embed_delta(tensor::Context& context, float value) {
    if (!has_step_embedding()) return {};
    return delta_embedding->forward(context, value, 256);
}

tensor::Tensor FlowMatchingEstimator::embed_time(tensor::Context& context, float value) {
    return time_embedding.forward(context, value, 256);
}

tensor::Tensor FlowMatchingEstimator::encode_text(
    tensor::Context& context,
    const tensor::Tensor& text,
    int64_t sequence_length
) {
    tensor::Tensor encoded =
        text + nn::F::sinusoidal_position_embedding(context, sequence_length, 512);
    for (ConvNeXtV2Block& block : text_blocks) {
        encoded = block.forward(context, encoded, 1024);
    }
    return encoded;
}

tensor::Tensor FlowMatchingEstimator::trunk(
    tensor::Context& context,
    const tensor::Tensor& state,
    const tensor::Tensor& prompt,
    const tensor::Tensor& text
) {
    tensor::Tensor input = tensor::Tensor::cat({state, prompt, text}, 1);
    tensor::Tensor hidden = input_projection.forward(context, input);
    return hidden + position_convolution.forward(context, hidden);
}

tensor::Tensor FlowMatchingEstimator::run_blocks(
    tensor::Context& context,
    const tensor::Tensor& hidden,
    const tensor::Tensor& condition,
    const tensor::Tensor& positions,
    int start_block,
    int end_block
) {
    const int n_blocks = static_cast<int>(transformer_blocks.size());
    const int begin = std::max(0, start_block);
    const int end = std::min(n_blocks, end_block);
    tensor::Tensor h = hidden;
    for (int i = begin; i < end; ++i) {
        h = transformer_blocks[static_cast<size_t>(i)].forward(
            context, h, condition, tensor::Tensor{}, positions);
    }
    return h;
}

tensor::Tensor FlowMatchingEstimator::head(
    tensor::Context& context,
    const tensor::Tensor& hidden,
    const tensor::Tensor& condition
) {
    tensor::Tensor h = final_norm.forward(context, hidden, condition, 1024);
    return output_projection.forward(context, h);
}

tensor::Tensor FlowMatchingEstimator::velocity(
    tensor::Context& context,
    const tensor::Tensor& state,
    const tensor::Tensor& prompt,
    const tensor::Tensor& condition,
    const tensor::Tensor& text,
    const tensor::Tensor& positions
) {
    tensor::Tensor hidden = trunk(context, state, prompt, text);
    hidden = run_blocks(context, hidden, condition, positions, 0, num_blocks());
    return head(context, hidden, condition);
}

} // namespace gpt_sovits::vits
