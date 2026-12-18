#include "nn/functional/elementwise.h"

namespace nn::functional::detail {

ggml_tensor* add_scalar(ggml_context* ctx, ggml_tensor* input, float value) {
    ggml_tensor* scalar = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    scalar = ggml_fill(ctx, scalar, value);
    return ggml_add(ctx, input, ggml_repeat(ctx, scalar, input));
}

} // namespace nn::functional::detail
