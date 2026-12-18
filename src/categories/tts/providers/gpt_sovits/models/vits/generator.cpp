#include "providers/gpt_sovits/models/vits/generator.h"

#include <string>

namespace gpt_sovits::vits {
namespace {

tensor::Tensor conv1d_raw(
    tensor::Context& context,
    const tensor::Tensor& x_cl,
    nn::Parameter& weight,
    nn::Parameter& bias,
    int stride,
    int padding,
    int dilation,
    ggml_backend_t b
) {
    ggml_tensor* out = nn::F::detail::conv1d_no_transpose(
        context.native_handle(), x_cl.as_ggml_2d(), weight.tensor(), bias.local_tensor(),
        stride, padding, dilation, 1, b);
    return tensor::Tensor::from_ggml(context, out, {out->ne[1], out->ne[0]});
}

tensor::Tensor leaky_relu_cl(tensor::Context& context, const tensor::Tensor& x, float slope) {
    ggml_tensor* out = ggml_leaky_relu(context.native_handle(), x.as_ggml_2d(), slope, false);
    return tensor::Tensor::from_ggml(context, out, x.shape());
}

} // namespace

ConvParameter::ConvParameter(
    bool weight_required, bool transpose, nn::Parameter::Sensitivity sensitivity)
    : weight(weight_required
          ? nn::Parameter::required(
                std::nullopt, transpose ? nn::Parameter::Usage::conv_transpose1d_weight
                                        : nn::Parameter::Usage::conv1d_weight,
                sensitivity)
          : nn::Parameter::optional(
                std::nullopt, transpose ? nn::Parameter::Usage::conv_transpose1d_weight
                                        : nn::Parameter::Usage::conv1d_weight,
                sensitivity)) {}

AliasFreeActivation::AliasFreeActivation() = default;

tensor::Tensor AliasFreeActivation::forward(tensor::Context& context, const tensor::Tensor& x) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    return nn::F::alias_free_activation1d(
        context, x, up_filter.tensor(), down_filter.tensor(), alpha.tensor(), beta.tensor());
}

GeneratorResidualBlock::GeneratorResidualBlock(
    int kernel, bool alias_free, nn::Parameter::Sensitivity sensitivity)
    : kernel_(kernel), alias_free_(alias_free) {
    conv1_.reserve(3);
    conv2_.reserve(3);
    for (int i = 0; i < 3; ++i) {
        conv1_.emplace_back(true, false, sensitivity);
        conv2_.emplace_back(true, false, sensitivity);
    }
    if (alias_free_) {
        activations_.resize(6);
    }
}

tensor::Tensor GeneratorResidualBlock::forward(tensor::Context& context, const tensor::Tensor& x) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    ggml_backend_t b = resolve_backend(context);
    static constexpr int dilations[3] = {1, 3, 5};
    tensor::Tensor current = x;
    for (int i = 0; i < 3; ++i) {
        tensor::Tensor value = alias_free_
            ? activations_[2 * i].forward(context, current)
            : leaky_relu_cl(context, current, 0.1f);
        value = conv1d_raw(
            context, value, conv1_[i].weight, conv1_[i].bias,
            1, (kernel_ - 1) * dilations[i] / 2, dilations[i], b);
        value = alias_free_
            ? activations_[2 * i + 1].forward(context, value)
            : leaky_relu_cl(context, value, 0.1f);
        value = conv1d_raw(
            context, value, conv2_[i].weight, conv2_[i].bias,
            1, (kernel_ - 1) / 2, 1, b);
        current = current + value;
    }
    return current;
}

Generator::Generator(const ModelProfile& profile) : profile_(profile) {
    pre.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    condition.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    post.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

    const bool alias_free = profile_.vocoder_architecture == "bigvgan-v2";
    const int kernels[3] = {3, 7, 11};
    upsample_.reserve(profile_.upsample_rates.size());
    residuals_.reserve(profile_.upsample_rates.size() * 3);
    for (size_t stage = 0; stage < profile_.upsample_rates.size(); ++stage) {
        upsample_.emplace_back(true, true, nn::Parameter::Sensitivity::high);
        const nn::Parameter::Sensitivity residual_sens = (profile_.is_classic || stage >= 1)
            ? nn::Parameter::Sensitivity::high
            : nn::Parameter::Sensitivity::normal;
        for (int branch = 0; branch < 3; ++branch) {
            residuals_.emplace_back(kernels[branch], alias_free, residual_sens);
        }
    }
    if (alias_free) {
        post_activation_.emplace();
    }
}

tensor::Tensor Generator::forward(
    tensor::Context& context,
    const tensor::Tensor& latent,
    const tensor::Tensor& speaker
) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);

    tensor::Tensor x = latent.transpose(0, 1).contiguous();
    x = conv1d_raw(context, x, pre.weight, pre.bias, 1, 3, 1, b);
    if (speaker.defined() && condition.weight.is_bound()) {
        tensor::Tensor conditioning = speaker.reshape({speaker.numel(), 1});
        conditioning = conv1d_raw(context, conditioning, condition.weight, condition.bias, 1, 0, 1, b);
        x = x + conditioning;
    }

    const bool classic = profile_.is_classic;
    const bool alias_free = profile_.vocoder_architecture == "bigvgan-v2";
    for (size_t stage = 0; stage < upsample_.size(); ++stage) {
        if (classic || !alias_free) {
            x = leaky_relu_cl(context, x, 0.1f);
        }
        ggml_tensor* weight = upsample_[stage].weight.tensor();
        const int kernel = static_cast<int>(ggml_is_quantized(weight->type) ? weight->ne[1] : weight->ne[0]);
        const int stride = profile_.upsample_rates[stage];
        ggml_tensor* up_raw = nn::F::detail::conv_transpose1d_no_transpose(
            ctx, x.as_ggml_2d(), weight, upsample_[stage].bias.local_tensor(),
            stride, (kernel - stride) / 2, b);
        x = tensor::Tensor::from_ggml(context, up_raw, {up_raw->ne[1], up_raw->ne[0]});
        tensor::Tensor sum = residuals_[stage * 3].forward(context, x);
        sum = sum + residuals_[stage * 3 + 1].forward(context, x);
        sum = sum + residuals_[stage * 3 + 2].forward(context, x);
        x = sum * (1.0f / 3.0f);
    }
    x = alias_free
        ? post_activation_->forward(context, x)
        : leaky_relu_cl(context, x, 0.01f);
    x = conv1d_raw(context, x, post.weight, post.bias, 1, 3, 1, b);
    tensor::Tensor y = x.transpose(0, 1).contiguous();
    if (alias_free) {
        ggml_tensor* clamped = ggml_clamp(ctx, y.as_ggml_2d(), -1.0f, 1.0f);
        return tensor::Tensor::from_ggml(context, clamped, y.shape());
    }
    return y.tanh();
}

} // namespace gpt_sovits::vits
