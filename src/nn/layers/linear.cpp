#include "nn/layers/linear.h"

#include "nn/functional/linear.h"

#include <stdexcept>

namespace nn {

tensor::Tensor Linear::forward(const tensor::Tensor& input) {
    if (!input.defined()) {
        throw std::invalid_argument("nn::Linear::forward: input tensor is empty");
    }
    if (input.ndim() < 1) {
        throw std::invalid_argument("nn::Linear::forward: input must have at least 1 dimension");
    }
    tensor::Context& context = tensor::require_context(input);
    ggml_backend_t target = resolve_backend(context);
    const runtime::ComputePolicy& policy = context.compute_policy();
    ggml_tensor* raw = (input.ndim() == 1)
        ? input.as_ggml_1d()
        : input.flatten(0, -2).as_ggml_2d();
    ggml_tensor* out = functional::detail::linear(
        context.native_handle(), raw, weight.tensor(), bias.local_tensor(), target, policy);
    tensor::Shape out_shape = input.shape();
    out_shape.back() = out->ne[0];
    tensor::Tensor result = tensor::Tensor::from_ggml(context, out, std::move(out_shape));
    if (backend()) {
        result = result.pin(backend());
    }
    return result;
}

} // namespace nn
