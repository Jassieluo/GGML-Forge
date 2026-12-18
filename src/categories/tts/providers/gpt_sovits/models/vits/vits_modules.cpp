#include "providers/gpt_sovits/models/vits/vits.h"

#include "nn/nn.h"

namespace gpt_sovits {
namespace {

tensor::Tensor conv1d_tc(nn::Conv1d& conv, tensor::Context& context, const tensor::Tensor& x_tc) {
    return conv.forward(context, x_tc.transpose(0, 1).contiguous()).transpose(0, 1).contiguous();
}

} // namespace

tensor::Tensor VITSModel::compute_speaker_embedding(
    tensor::Context& context,
    const tensor::Tensor& mel_spec,
    const tensor::Tensor& sv_emb
) {
    tensor::Tensor ge = reference_encoder.forward(context, mel_spec);

    if (speaker.has_value() && speaker->projection.bias.is_bound()) {
        ggml_tensor* sv_emb_b = speaker->projection.bias.tensor();
        const int64_t dim = sv_emb_b->ne[0];

        tensor::Tensor sv_proj;
        if (sv_emb.defined() && speaker->projection.weight.is_bound()) {
            sv_proj = speaker->projection.forward(context, sv_emb).reshape({dim, 1});
        } else {
            sv_proj = tensor::Tensor::from_ggml(context, sv_emb_b, {dim, 1});
        }

        ge = speaker->activation.forward(context, ge + sv_proj);
    }
    return ge;
}

tensor::Tensor WN::forward(
    tensor::Context& context,
    const tensor::Tensor& x_in_arg,
    const tensor::Tensor& x_mask,
    const tensor::Tensor& g
) {
    tensor::Tensor x = x_in_arg;
    tensor::Tensor output = context.zeros<float>("vits.wn.output", {x.size(0), hidden_channels});

    for (int i = 0; i < n_layers; ++i) {
        tensor::Tensor x_in = conv1d_tc(in_layers[static_cast<size_t>(i)], context, x);
        if (g.defined()) {
            const int64_t cond_offset = static_cast<int64_t>(i) * 2 * hidden_channels;
            tensor::Tensor g_l = g.slice(1, cond_offset, cond_offset + 2 * hidden_channels).contiguous();
            x_in = x_in + g_l;
        }

        tensor::Tensor acts = nn::F::gated_tanh_sigmoid(context, x_in, hidden_channels);
        tensor::Tensor res_skip = conv1d_tc(res_skip_layers[static_cast<size_t>(i)], context, acts);

        if (i < n_layers - 1) {
            tensor::Tensor residual = res_skip.slice(1, 0, hidden_channels).contiguous();
            x = x + residual;
            if (x_mask.defined()) {
                x = x * x_mask;
            }
            tensor::Tensor skip = res_skip.slice(1, hidden_channels, 2 * hidden_channels).contiguous();
            output = output + skip;
        } else {
            output = output + res_skip;
        }
    }
    if (x_mask.defined()) {
        output = output * x_mask;
    }
    return output;
}

tensor::Tensor ResidualCouplingLayer::forward(
    tensor::Context& context,
    const tensor::Tensor& x,
    const tensor::Tensor& x_mask,
    const tensor::Tensor& g
) {
    const int64_t half_channels = x.size(1) / 2;
    tensor::Tensor x0 = x.slice(1, 0, half_channels).contiguous();
    tensor::Tensor x1 = x.slice(1, half_channels, 2 * half_channels).contiguous();

    tensor::Tensor h = conv1d_tc(pre, context, x0);
    if (x_mask.defined()) {
        h = h * x_mask;
    }

    tensor::Tensor projected_condition;
    if (wn.cond_layer.weight.is_bound() && g.defined()) {
        projected_condition = conv1d_tc(wn.cond_layer, context, g);
    }
    h = wn.forward(context, h, x_mask, projected_condition);

    tensor::Tensor mean = conv1d_tc(post, context, h);
    if (x_mask.defined()) {
        mean = mean * x_mask;
    }
    tensor::Tensor new_x1 = x1 - mean;
    return tensor::Tensor::cat({x0, new_x1}, 1).contiguous();
}

tensor::Tensor WNEncoder::forward(
    tensor::Context& context,
    const tensor::Tensor& x,
    const tensor::Tensor& g
) {
    tensor::Tensor h = conv1d_tc(pre, context, x);
    tensor::Tensor projected_condition = g.defined()
        ? conv1d_tc(wn.cond_layer, context, g)
        : tensor::Tensor{};
    tensor::Tensor encoded = wn.forward(context, h, tensor::Tensor{}, projected_condition);
    return conv1d_tc(proj, context, encoded);
}

} // namespace gpt_sovits
