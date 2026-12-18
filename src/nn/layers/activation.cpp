#include "nn/layers/activation.h"

#include "ops/builders.h"

#include <stdexcept>

namespace nn {
namespace {

tensor::Tensor finish_activation(
    tensor::Context& context, ggml_tensor* out, tensor::Shape shape, ggml_backend_t b) {
    tensor::Tensor result = tensor::Tensor::from_ggml(context, out, std::move(shape));
    if (b) {
        result = result.pin(b);
    }
    return result;
}

ggml_tensor* as_elementwise_raw(const tensor::Tensor& input, const char* layer) {
    if (!input.defined()) {
        throw std::invalid_argument(std::string(layer) + "::forward: input tensor is empty");
    }
    return input.as_ggml_1d();
}

} // namespace

tensor::Tensor SiLU::forward(const tensor::Tensor& input) {
    ggml_tensor* raw = as_elementwise_raw(input, "nn::SiLU");
    tensor::Context& context = tensor::require_context(input);
    return finish_activation(
        context, ggml_silu(context.native_handle(), raw), input.shape(), backend());
}

tensor::Tensor GELU::forward(const tensor::Tensor& input) {
    ggml_tensor* raw = as_elementwise_raw(input, "nn::GELU");
    tensor::Context& context = tensor::require_context(input);
    ggml_tensor* out = approximate
        ? ggml_gelu(context.native_handle(), raw)
        : ggml_gelu_erf(context.native_handle(), raw);
    return finish_activation(context, out, input.shape(), backend());
}

tensor::Tensor ReLU::forward(const tensor::Tensor& input) {
    ggml_tensor* raw = as_elementwise_raw(input, "nn::ReLU");
    tensor::Context& context = tensor::require_context(input);
    return finish_activation(
        context, ggml_relu(context.native_handle(), raw), input.shape(), backend());
}

tensor::Tensor Mish::forward(const tensor::Tensor& input) {
    ggml_tensor* raw = as_elementwise_raw(input, "nn::Mish");
    tensor::Context& context = tensor::require_context(input);
    ggml_tensor* out = ggml_ops_mish(context.native_handle(), raw, resolve_backend(context));
    return finish_activation(context, out, input.shape(), backend());
}

tensor::Tensor Snake::forward(const tensor::Tensor& input) {
    ggml_tensor* raw = as_elementwise_raw(input, "nn::Snake");
    tensor::Context& context = tensor::require_context(input);
    ggml_tensor* out = ggml_ops_snake(
        context.native_handle(), raw, alpha, resolve_backend(context));
    return finish_activation(context, out, input.shape(), backend());
}

tensor::Tensor SnakeBeta::forward(const tensor::Tensor& input) {
    if (!input.defined()) {
        throw std::invalid_argument("nn::SnakeBeta::forward: input tensor is empty");
    }
    tensor::Context& context = tensor::require_context(input);
    ggml_tensor* raw = (input.ndim() > 4)
        ? input.flatten(2, -1).as_ggml_3d()
        : input.as_ggml_nd();
    ggml_tensor* out = ggml_ops_snake_beta(
        context.native_handle(), raw, alpha.tensor(), beta.tensor(), resolve_backend(context));
    return finish_activation(context, out, input.shape(), backend());
}

tensor::Tensor PReLU::forward(const tensor::Tensor& input) {
    if (!input.defined()) {
        throw std::invalid_argument("nn::PReLU::forward: input tensor is empty");
    }
    tensor::Context& context = tensor::require_context(input);
    ggml_tensor* param = weight.local_tensor();
    if (!param) {
        ggml_tensor* out = ggml_relu(
            context.native_handle(), as_elementwise_raw(input, "nn::PReLU"));
        return finish_activation(context, out, input.shape(), backend());
    }
    const int64_t dim = param->ne[0];
    if (input.ndim() >= 2 && input.size(-1) != dim && input.size(1) == dim) {
        tensor::Tensor pos = input.relu();
        tensor::Tensor neg = input - pos;
        tensor::Shape slope_shape(static_cast<size_t>(input.ndim()), 1);
        slope_shape[1] = dim;
        tensor::Tensor slope = tensor::Tensor::from_ggml(context, param, {dim}).reshape(std::move(slope_shape));
        tensor::Tensor res = pos + slope * neg;
        if (backend()) res = res.pin(backend());
        return res;
    }
    ggml_context* ctx = context.native_handle();
    ggml_tensor* raw = (input.ndim() <= 1)
        ? input.as_ggml_1d()
        : input.flatten(0, -2).as_ggml_2d();
    ggml_tensor* positive = ggml_relu(ctx, raw);
    ggml_tensor* negative = ggml_sub(ctx, raw, positive);
    ggml_tensor* slope = param;
    if (raw->ne[0] == 1 && raw->ne[1] == dim) {
        slope = ggml_reshape_2d(ctx, param, 1, dim);
    } else if (raw->ne[0] == dim && raw->ne[1] == 1) {
        slope = ggml_reshape_2d(ctx, param, dim, 1);
    }
    ggml_tensor* out = ggml_add(ctx, positive, ggml_mul(ctx, slope, negative));
    return finish_activation(context, out, input.shape(), backend());
}

tensor::Tensor GLU::forward(const tensor::Tensor& input) {
    if (!input.defined()) {
        throw std::invalid_argument("nn::GLU::forward: input tensor is empty");
    }
    tensor::Context& context = tensor::require_context(input);
    ggml_tensor* raw = (input.ndim() <= 1)
        ? input.as_ggml_1d()
        : input.flatten(0, -2).as_ggml_2d();
    ggml_tensor* out = ggml_ops_glu(context.native_handle(), raw, resolve_backend(context));
    if (!out) throw std::runtime_error("nn::GLU::forward returned nullptr");
    tensor::Shape out_shape = input.shape();
    out_shape.back() = out->ne[0];
    return finish_activation(context, out, std::move(out_shape), backend());
}

} // namespace nn
