#include "nn/functional/linear.h"

#include <stdexcept>
#include <string>

namespace nn::functional {
namespace detail {

static bool can_multiply(const ggml_tensor* weight, const ggml_tensor* input) {
    return weight->ne[0] == input->ne[0] &&
           weight->ne[2] == input->ne[2] && weight->ne[3] == input->ne[3];
}

static bool use_cpu_policy(ggml_backend_t backend) {
    if (!backend) return true;
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    return !device || ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

ggml_tensor* linear(
    ggml_context* ctx, ggml_tensor* input, ggml_tensor* weight,
    ggml_tensor* bias, ggml_backend_t backend, const runtime::ComputePolicy& policy) {
    if (weight->ne[2] > 1 && weight->ne[0] == 1) {
        weight = ggml_cont(ctx, ggml_reshape_2d(ctx, weight, weight->ne[1], weight->ne[2]));
    }
    ggml_tensor* matmul_weight = weight;
    ggml_tensor* matmul_input = input;
    if (use_cpu_policy(backend)) {
        if (policy.cast_f16_weights_on_cpu && matmul_weight->type == GGML_TYPE_F16) {
            matmul_weight = ggml_cont(ctx, ggml_cast(ctx, matmul_weight, GGML_TYPE_F32));
        }
        if (policy.cast_f16_inputs_on_cpu && matmul_input->type == GGML_TYPE_F16) {
            matmul_input = ggml_cont(ctx, ggml_cast(ctx, matmul_input, GGML_TYPE_F32));
        }
    }
    if (!can_multiply(matmul_weight, matmul_input)) {
        throw std::invalid_argument(
            "nn::functional::linear: incompatible weight [" +
            std::to_string(matmul_weight->ne[0]) + ", " + std::to_string(matmul_weight->ne[1]) +
            "] and input [" +
            std::to_string(matmul_input->ne[0]) + ", " + std::to_string(matmul_input->ne[1]) +
            "] shapes");
    }
    ggml_tensor* output = ggml_mul_mat(ctx, matmul_weight, matmul_input);
    ggml_prec_set_acc(output, policy.accumulation_precision);
    if (bias) output = ggml_add(ctx, output, ggml_reshape_2d(ctx, bias, bias->ne[0], 1));
    return output;
}

} // namespace detail

tensor::Tensor linear(
    const tensor::Tensor& x,
    const tensor::Tensor& weight,
    const tensor::Tensor& bias) {
    if (!x.defined() || !weight.defined() || x.ndim() < 1) {
        throw std::invalid_argument("nn::F::linear: input and weight must not be empty");
    }
    tensor::Context& ctx = tensor::require_same_context(x, weight, bias);
    ggml_tensor* x_raw = (x.ndim() == 1) ? x.as_ggml_1d() : x.flatten(0, -2).as_ggml_2d();
    ggml_tensor* w_raw = weight.as_ggml_2d();
    ggml_tensor* b_raw = bias.defined() ? bias.as_ggml_1d() : nullptr;
    ggml_tensor* out = detail::linear(
        ctx.native_handle(), x_raw, w_raw, b_raw, ctx.backend(), ctx.compute_policy());
    tensor::Shape out_shape = x.shape();
    out_shape.back() = out->ne[0];
    return tensor::Tensor::from_ggml(ctx, out, std::move(out_shape));
}

} // namespace nn::functional
