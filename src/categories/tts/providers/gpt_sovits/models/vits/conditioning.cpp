#include "providers/gpt_sovits/models/vits/conditioning.h"

#include <cmath>
#include <vector>

namespace gpt_sovits::vits {

TemporalGLU::TemporalGLU() = default;

tensor::Tensor TemporalGLU::forward(tensor::Context& context, const tensor::Tensor& x) {
    tensor::Tensor transposed = x.transpose(0, 1).contiguous();
    ggml_tensor* w = weight.tensor();
    const int padding = static_cast<int>((ggml_is_quantized(w->type) ? w->ne[1] : w->ne[0]) - 1) / 2;
    ggml_tensor* conv_raw = nn::F::detail::conv1d_no_transpose(
        context.native_handle(), transposed.as_ggml_2d(), w, nullptr,
        1, padding, 1, 1, resolve_backend(context));
    tensor::Tensor conv = tensor::Tensor::from_ggml(
        context, conv_raw, {conv_raw->ne[1], conv_raw->ne[0]}).transpose(0, 1).contiguous();
    ggml_tensor* bias_t = bias.tensor();
    tensor::Tensor b = tensor::Tensor::from_ggml(context, bias_t, {1, bias_t->ne[0]});
    std::vector<tensor::Tensor> parts = (conv + b).chunk(2, -1);
    return x + parts[0] * parts[1].sigmoid();
}

ReferenceEncoder::ReferenceEncoder() = default;

tensor::Tensor ReferenceEncoder::forward(tensor::Context& context, const tensor::Tensor& mel) {
    ggml_context* ctx = context.native_handle();
    const int64_t time = mel.size(0);
    tensor::Tensor x = nn::F::mish(context, spectral0.forward(context, mel));
    x = nn::F::mish(context, spectral3.forward(context, x));
    x = temporal0.forward(context, x);
    x = temporal1.forward(context, x);

    constexpr int heads = 2;
    constexpr int head_dim = 64;
    tensor::Tensor residual = x;
    auto project = [&](nn::Linear& projection) -> ggml_tensor* {
        tensor::Tensor h = projection.forward(context, x)
            .reshape({time, heads, head_dim})
            .transpose(0, 1)
            .contiguous()
            .unsqueeze(0);
        if (h.dtype() != GGML_TYPE_F32) {
            h = h.cast(GGML_TYPE_F32).contiguous();
        }
        return h.as_ggml_4d();
    };
    ggml_tensor* q = project(q_proj);
    ggml_tensor* k = project(k_proj);
    ggml_tensor* v = project(v_proj);

    const float scale = 1.0f / std::sqrt(128.0f);
    ggml_tensor* att_raw = nn::F::detail::attention(
        ctx, q, k, v, nullptr, nullptr, scale, -1, resolve_backend(context));
    tensor::Tensor att = tensor::Tensor::from_ggml(context, att_raw, {1, heads, time, head_dim})
        .squeeze(0)
        .transpose(0, 1)
        .contiguous()
        .reshape({time, heads * head_dim});
    x = output.forward(context, attention_out.forward(context, att) + residual);

    ggml_tensor* xt = x.transpose(0, 1).contiguous().as_ggml_2d();
    ggml_tensor* mean = ggml_cont(
        ctx, ggml_scale(ctx, ggml_sum_rows(ctx, xt), 1.0f / static_cast<float>(time)));
    return tensor::Tensor::from_ggml(context, mean, {mean->ne[1], 1});
}

} // namespace gpt_sovits::vits
