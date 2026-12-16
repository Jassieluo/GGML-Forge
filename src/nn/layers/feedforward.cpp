#include "nn/layers/feedforward.h"

#include "nn/core/context.h"
#include "ops/ops.h"

namespace nn {

struct ggml_tensor* FeedForward::forward(Context& context, struct ggml_tensor* x) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);
    struct ggml_tensor* h = w1.forward(context, x);
    switch (act_type) {
        case ActivationType::GELU:
            h = ggml_gelu(ctx, h);
            break;
        case ActivationType::GELU_ERF:
            h = ggml_gelu_erf(ctx, h);
            break;
        case ActivationType::RELU:
            h = ggml_relu(ctx, h);
            break;
        case ActivationType::LEAKY_RELU:
            h = ggml_leaky_relu(ctx, h, 0.1f, false);
            break;
        case ActivationType::MISH:
            h = ggml_ops_mish(ctx, h, b);
            break;
        case ActivationType::DOUBLE_SWISH:
            h = ggml_ops_double_swish(ctx, h, b);
            break;
        case ActivationType::SILU:
            h = ggml_silu(ctx, h);
            break;
    }
    return w2.forward(context, h);
}

ggml_tensor* SwiGLU::forward(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* gate = ggml_silu(ctx, gate_proj.forward(context, input));
    ggml_tensor* up = up_proj.forward(context, input);
    return down_proj.forward(context, ggml_mul(ctx, gate, up));
}

} // namespace nn
