#include "nn/layers/feedforward.h"

#include "ops/builders.h"

#include <stdexcept>

namespace nn {

tensor::Tensor FeedForward::forward(const tensor::Tensor& input) {
    if (!input.defined()) {
        throw std::invalid_argument("nn::FeedForward::forward: input tensor is empty");
    }
    tensor::Context& context = tensor::require_context(input);
    tensor::Context::BackendGuard guard = enter_backend(context);
    ggml_backend_t target = resolve_backend(context);
    tensor::Tensor h = w1.forward(input);
    if (act_type == ActivationType::GELU) {
        h = h.gelu();
    } else if (act_type == ActivationType::RELU) {
        h = h.relu();
    } else if (act_type == ActivationType::SILU) {
        h = h.silu();
    } else {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* raw = h.as_ggml_1d();
        ggml_tensor* act_out = nullptr;
        switch (act_type) {
            case ActivationType::GELU_ERF:
                act_out = ggml_gelu_erf(ctx, raw);
                break;
            case ActivationType::LEAKY_RELU:
                act_out = ggml_leaky_relu(ctx, raw, 0.1f, false);
                break;
            case ActivationType::MISH:
                act_out = ggml_ops_mish(ctx, raw, target);
                break;
            case ActivationType::DOUBLE_SWISH:
                act_out = ggml_ops_double_swish(ctx, raw, target);
                break;
            default:
                break;
        }
        if (!act_out) {
            throw std::runtime_error("nn::FeedForward::forward activation returned nullptr");
        }
        h = tensor::Tensor::from_ggml(context, act_out, h.shape());
    }
    tensor::Tensor out = w2.forward(h);
    if (backend()) out = out.pin(backend());
    return out;
}

tensor::Tensor SwiGLU::forward(const tensor::Tensor& input) {
    if (!input.defined()) {
        throw std::invalid_argument("nn::SwiGLU::forward: input tensor is empty");
    }
    tensor::Context& context = tensor::require_context(input);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor gate = gate_proj.forward(input).silu();
    tensor::Tensor up = up_proj.forward(input);
    tensor::Tensor out = down_proj.forward(gate * up);
    if (backend()) out = out.pin(backend());
    return out;
}

} // namespace nn
