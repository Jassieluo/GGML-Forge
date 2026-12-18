#include "providers/gpt_sovits/models/vits/encoder.h"

#include <cmath>
#include <string>

namespace gpt_sovits::vits {
namespace {

tensor::Tensor conv1d_tc(nn::Conv1d& conv, tensor::Context& context, const tensor::Tensor& x_tc) {
    return conv.forward(context, x_tc.transpose(0, 1).contiguous()).transpose(0, 1).contiguous();
}

} // namespace

LayerNorm::LayerNorm() = default;

tensor::Tensor LayerNorm::forward(tensor::Context& context, const tensor::Tensor& x) {
    ggml_tensor* out = nn::F::detail::layer_norm(
        context.native_handle(), x.as_ggml_2d(), gamma.tensor(), beta.tensor(),
        1e-5f, resolve_backend(context));
    return tensor::Tensor::from_ggml(context, out, x.shape());
}

EncoderLayer::EncoderLayer(int heads, int head_dim)
    : heads_(heads), head_dim_(head_dim) {
    ffn1.padding = 1;
    ffn2.padding = 1;
}

tensor::Tensor EncoderLayer::forward(tensor::Context& context, const tensor::Tensor& x) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);
    const int64_t time = x.size(0);

    auto project_heads = [&](nn::Conv1d& proj) -> ggml_tensor* {
        tensor::Tensor h = conv1d_tc(proj, context, x)
            .reshape({time, heads_, head_dim_})
            .transpose(0, 1)
            .contiguous()
            .unsqueeze(0);
        if (h.dtype() != GGML_TYPE_F32) {
            h = h.cast(GGML_TYPE_F32).contiguous();
        }
        return h.as_ggml_4d();
    };
    ggml_tensor* q = project_heads(q_proj);
    ggml_tensor* k = project_heads(k_proj);
    ggml_tensor* v = project_heads(v_proj);

    ggml_tensor* rel_k = relative_key.tensor();
    ggml_tensor* rel_v = relative_value.tensor();
    if (rel_k->type != GGML_TYPE_F32) rel_k = ggml_cast(ctx, rel_k, GGML_TYPE_F32);
    if (rel_v->type != GGML_TYPE_F32) rel_v = ggml_cast(ctx, rel_v, GGML_TYPE_F32);

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    ggml_tensor* bias = nn::F::detail::relative_position_keys(ctx, q, rel_k, scale, 4, b);
    tensor::Tensor weights = context.empty<float>("vits.attn.weights", {1, heads_, time, time});
    ggml_tensor* out = nn::F::detail::attention(ctx, q, k, v, bias, weights.raw(), scale, 4, b);
    out = ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3));
    ggml_tensor* attention_output = out;
    out = ggml_reshape_2d(ctx, attention_output, head_dim_ * heads_, time);
    out = ggml_add(
        ctx, out,
        nn::F::detail::relative_position_values(ctx, weights.raw(), rel_v, attention_output, 4, b));
    tensor::Tensor attn_tensor = tensor::Tensor::from_ggml(context, out, {time, head_dim_ * heads_});

    tensor::Tensor h = norm1.forward(context, x + conv1d_tc(out_proj, context, attn_tensor));
    tensor::Tensor ffn = conv1d_tc(ffn2, context, conv1d_tc(ffn1, context, h).relu());
    return norm2.forward(context, h + ffn);
}

Encoder::Encoder(int layers, int heads, int head_dim) {
    layers_.reserve(static_cast<size_t>(layers));
    for (int i = 0; i < layers; ++i) {
        layers_.emplace_back(heads, head_dim);
    }
}

tensor::Tensor Encoder::forward(tensor::Context& context, const tensor::Tensor& x) {
    tensor::Tensor h = x;
    for (EncoderLayer& layer : layers_) {
        h = layer.forward(context, h);
    }
    return h;
}

MRTE::MRTE() = default;

tensor::Tensor MRTE::forward(
    tensor::Context& context,
    const tensor::Tensor& semantic,
    const tensor::Tensor& text,
    const tensor::Tensor& speaker
) {
    constexpr int heads = 4;
    constexpr int head_dim = 128;
    const int64_t semantic_time = semantic.size(0);
    const int64_t text_time = text.size(0);
    tensor::Tensor semantic_hidden = conv1d_tc(semantic_proj, context, semantic);
    tensor::Tensor text_hidden = conv1d_tc(text_proj, context, text);

    auto split_heads = [&](const tensor::Tensor& value, int64_t time) -> tensor::Tensor {
        tensor::Tensor h = value.reshape({time, heads, head_dim}).transpose(0, 1).contiguous();
        if (h.dtype() != GGML_TYPE_F32) {
            h = h.cast(GGML_TYPE_F32).contiguous();
        }
        return h;
    };
    tensor::Tensor q = split_heads(conv1d_tc(q_proj, context, semantic_hidden), semantic_time);
    tensor::Tensor k = split_heads(conv1d_tc(k_proj, context, text_hidden), text_time);
    tensor::Tensor v = split_heads(conv1d_tc(v_proj, context, text_hidden), text_time);

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    ggml_tensor* out_raw = nn::F::detail::attention(
        context.native_handle(),
        q.as_ggml_3d(), k.as_ggml_3d(), v.as_ggml_3d(),
        nullptr, nullptr, scale, -1, resolve_backend(context));
    tensor::Tensor out = tensor::Tensor::from_ggml(context, out_raw, {heads, semantic_time, head_dim})
        .transpose(0, 1)
        .contiguous()
        .reshape({semantic_time, heads * head_dim});
    out = semantic_hidden + conv1d_tc(out_proj, context, out) + speaker.reshape({1, speaker.numel()});
    return conv1d_tc(result_proj, context, out);
}

} // namespace gpt_sovits::vits
