#include "nn/layers/linear.h"

#include "nn/core/context.h"
#include "nn/functional/linear.h"

namespace nn {

ggml_tensor* Linear::forward(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    const ComputePolicy& policy = context.compute_policy();
    if (ggml_n_dims(input) <= 2 && input->ne[2] == 1 && input->ne[3] == 1) {
        return functional::linear(
            ctx, input, weight.tensor(), bias.local_tensor(), target, policy);
    }
    const int64_t d_in = input->ne[0];
    const int64_t s = input->ne[1];
    const int64_t b = input->ne[2];
    const int64_t d4 = input->ne[3];
    ggml_tensor* flat = ggml_reshape_2d(ctx, ggml_cont(ctx, input), d_in, s * b * d4);
    ggml_tensor* y = functional::linear(
        ctx, flat, weight.tensor(), bias.local_tensor(), target, policy);
    const int64_t d_out = y->ne[0];
    if (d4 > 1) {
        return ggml_reshape_4d(ctx, y, d_out, s, b, d4);
    }
    return ggml_reshape_3d(ctx, y, d_out, s, b);
}

} // namespace nn
