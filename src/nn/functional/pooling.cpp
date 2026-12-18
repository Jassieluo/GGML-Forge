#include "nn/functional/pooling.h"
#include "ops/builders.h"

#include <stdexcept>

namespace nn::functional {
namespace detail {
namespace {

ggml_tensor* pool_nd(
    ggml_context* context,
    ggml_tensor* input,
    const ggml_ops_ext::ops_pool_nd_config& source_config,
    ggml_ops_ext::ops_pool_mode mode,
    int spatial_dims,
    ggml_backend_t backend) {
    ggml_ops_ext::ops_pool_nd_config config = source_config;
    config.spatial_dims = spatial_dims;
    config.mode = mode;
    if (spatial_dims == 1) return ggml_ops_pool_1d(context, input, config, backend);
    if (spatial_dims == 2) return ggml_ops_pool_2d(context, input, config, backend);
    return ggml_ops_pool_3d(context, input, config, backend);
}

ggml_tensor* adaptive_pool_nd(
    ggml_context* context,
    ggml_tensor* input,
    const ggml_ops_ext::ops_adaptive_pool_nd_config& source_config,
    ggml_ops_ext::ops_pool_mode mode,
    int spatial_dims,
    ggml_backend_t backend) {
    ggml_ops_ext::ops_adaptive_pool_nd_config config = source_config;
    config.spatial_dims = spatial_dims;
    config.mode = mode;
    if (spatial_dims == 1) return ggml_ops_adaptive_pool_1d(context, input, config, backend);
    if (spatial_dims == 2) return ggml_ops_adaptive_pool_2d(context, input, config, backend);
    return ggml_ops_adaptive_pool_3d(context, input, config, backend);
}

} // namespace

ggml_tensor* max_pool1d(ggml_context* ctx, ggml_tensor* in, const ggml_ops_ext::ops_pool_nd_config& cfg, ggml_backend_t b) {
    return pool_nd(ctx, in, cfg, ggml_ops_ext::ops_pool_mode::maximum, 1, b);
}
ggml_tensor* avg_pool1d(ggml_context* ctx, ggml_tensor* in, const ggml_ops_ext::ops_pool_nd_config& cfg, ggml_backend_t b) {
    return pool_nd(ctx, in, cfg, ggml_ops_ext::ops_pool_mode::average, 1, b);
}
ggml_tensor* max_pool2d(ggml_context* ctx, ggml_tensor* in, const ggml_ops_ext::ops_pool_nd_config& cfg, ggml_backend_t b) {
    return pool_nd(ctx, in, cfg, ggml_ops_ext::ops_pool_mode::maximum, 2, b);
}
ggml_tensor* avg_pool2d(ggml_context* ctx, ggml_tensor* in, const ggml_ops_ext::ops_pool_nd_config& cfg, ggml_backend_t b) {
    return pool_nd(ctx, in, cfg, ggml_ops_ext::ops_pool_mode::average, 2, b);
}
ggml_tensor* max_pool3d(ggml_context* ctx, ggml_tensor* in, const ggml_ops_ext::ops_pool_nd_config& cfg, ggml_backend_t b) {
    return pool_nd(ctx, in, cfg, ggml_ops_ext::ops_pool_mode::maximum, 3, b);
}
ggml_tensor* avg_pool3d(ggml_context* ctx, ggml_tensor* in, const ggml_ops_ext::ops_pool_nd_config& cfg, ggml_backend_t b) {
    return pool_nd(ctx, in, cfg, ggml_ops_ext::ops_pool_mode::average, 3, b);
}

ggml_tensor* adaptive_max_pool1d(ggml_context* ctx, ggml_tensor* in, const ggml_ops_ext::ops_adaptive_pool_nd_config& cfg, ggml_backend_t b) {
    return adaptive_pool_nd(ctx, in, cfg, ggml_ops_ext::ops_pool_mode::maximum, 1, b);
}
ggml_tensor* adaptive_avg_pool1d(ggml_context* ctx, ggml_tensor* in, const ggml_ops_ext::ops_adaptive_pool_nd_config& cfg, ggml_backend_t b) {
    return adaptive_pool_nd(ctx, in, cfg, ggml_ops_ext::ops_pool_mode::average, 1, b);
}
ggml_tensor* adaptive_max_pool2d(ggml_context* ctx, ggml_tensor* in, const ggml_ops_ext::ops_adaptive_pool_nd_config& cfg, ggml_backend_t b) {
    return adaptive_pool_nd(ctx, in, cfg, ggml_ops_ext::ops_pool_mode::maximum, 2, b);
}
ggml_tensor* adaptive_avg_pool2d(ggml_context* ctx, ggml_tensor* in, const ggml_ops_ext::ops_adaptive_pool_nd_config& cfg, ggml_backend_t b) {
    return adaptive_pool_nd(ctx, in, cfg, ggml_ops_ext::ops_pool_mode::average, 2, b);
}
ggml_tensor* adaptive_max_pool3d(ggml_context* ctx, ggml_tensor* in, const ggml_ops_ext::ops_adaptive_pool_nd_config& cfg, ggml_backend_t b) {
    return adaptive_pool_nd(ctx, in, cfg, ggml_ops_ext::ops_pool_mode::maximum, 3, b);
}
ggml_tensor* adaptive_avg_pool3d(ggml_context* ctx, ggml_tensor* in, const ggml_ops_ext::ops_adaptive_pool_nd_config& cfg, ggml_backend_t b) {
    return adaptive_pool_nd(ctx, in, cfg, ggml_ops_ext::ops_pool_mode::average, 3, b);
}

} // namespace detail

namespace {

tensor::Tensor wrap_pool_1d(tensor::Context& ctx, const tensor::Tensor& in, ggml_tensor* out) {
    if (!out) throw std::runtime_error("nn::F pool1d returned nullptr");
    tensor::Shape s = in.shape();
    s.back() = out->ne[0];
    return tensor::Tensor::from_ggml(ctx, out, std::move(s));
}

tensor::Tensor wrap_pool_2d(tensor::Context& ctx, const tensor::Tensor& in, ggml_tensor* out) {
    if (!out) throw std::runtime_error("nn::F pool2d returned nullptr");
    tensor::Shape s = in.shape();
    s[s.size() - 2] = out->ne[1];
    s.back() = out->ne[0];
    return tensor::Tensor::from_ggml(ctx, out, std::move(s));
}

} // namespace

tensor::Tensor max_pool1d(const tensor::Tensor& input, const ggml_ops_ext::ops_pool_nd_config& config) {
    tensor::Context& ctx = tensor::require_context(input);
    return wrap_pool_1d(ctx, input, detail::max_pool1d(ctx.native_handle(), input.as_ggml_nd(), config, ctx.backend()));
}
tensor::Tensor avg_pool1d(const tensor::Tensor& input, const ggml_ops_ext::ops_pool_nd_config& config) {
    tensor::Context& ctx = tensor::require_context(input);
    return wrap_pool_1d(ctx, input, detail::avg_pool1d(ctx.native_handle(), input.as_ggml_nd(), config, ctx.backend()));
}
tensor::Tensor max_pool2d(const tensor::Tensor& input, const ggml_ops_ext::ops_pool_nd_config& config) {
    tensor::Context& ctx = tensor::require_context(input);
    return wrap_pool_2d(ctx, input, detail::max_pool2d(ctx.native_handle(), input.as_ggml_nd(), config, ctx.backend()));
}
tensor::Tensor avg_pool2d(const tensor::Tensor& input, const ggml_ops_ext::ops_pool_nd_config& config) {
    tensor::Context& ctx = tensor::require_context(input);
    return wrap_pool_2d(ctx, input, detail::avg_pool2d(ctx.native_handle(), input.as_ggml_nd(), config, ctx.backend()));
}
tensor::Tensor max_pool3d(const tensor::Tensor& input, const ggml_ops_ext::ops_pool_nd_config& config) {
    tensor::Context& ctx = tensor::require_context(input);
    const bool has_b = (input.ndim() == 5);
    const int64_t B = has_b ? input.size(0) : 1;
    const int64_t C = input.size(has_b ? 1 : 0);
    const tensor::Tensor packed = input.reshape({B, C, input.size(-3) * input.size(-2) * input.size(-1)});
    ggml_tensor* out = detail::max_pool3d(ctx.native_handle(), packed.as_ggml_3d(), config, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::max_pool3d returned nullptr");
    return tensor::Tensor::from_ggml(ctx, out);
}
tensor::Tensor avg_pool3d(const tensor::Tensor& input, const ggml_ops_ext::ops_pool_nd_config& config) {
    tensor::Context& ctx = tensor::require_context(input);
    const bool has_b = (input.ndim() == 5);
    const int64_t B = has_b ? input.size(0) : 1;
    const int64_t C = input.size(has_b ? 1 : 0);
    const tensor::Tensor packed = input.reshape({B, C, input.size(-3) * input.size(-2) * input.size(-1)});
    ggml_tensor* out = detail::avg_pool3d(ctx.native_handle(), packed.as_ggml_3d(), config, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::avg_pool3d returned nullptr");
    return tensor::Tensor::from_ggml(ctx, out);
}

tensor::Tensor adaptive_max_pool1d(const tensor::Tensor& input, const ggml_ops_ext::ops_adaptive_pool_nd_config& config) {
    tensor::Context& ctx = tensor::require_context(input);
    return wrap_pool_1d(ctx, input, detail::adaptive_max_pool1d(ctx.native_handle(), input.as_ggml_nd(), config, ctx.backend()));
}
tensor::Tensor adaptive_avg_pool1d(const tensor::Tensor& input, const ggml_ops_ext::ops_adaptive_pool_nd_config& config) {
    tensor::Context& ctx = tensor::require_context(input);
    return wrap_pool_1d(ctx, input, detail::adaptive_avg_pool1d(ctx.native_handle(), input.as_ggml_nd(), config, ctx.backend()));
}
tensor::Tensor adaptive_max_pool2d(const tensor::Tensor& input, const ggml_ops_ext::ops_adaptive_pool_nd_config& config) {
    tensor::Context& ctx = tensor::require_context(input);
    return wrap_pool_2d(ctx, input, detail::adaptive_max_pool2d(ctx.native_handle(), input.as_ggml_nd(), config, ctx.backend()));
}
tensor::Tensor adaptive_avg_pool2d(const tensor::Tensor& input, const ggml_ops_ext::ops_adaptive_pool_nd_config& config) {
    tensor::Context& ctx = tensor::require_context(input);
    return wrap_pool_2d(ctx, input, detail::adaptive_avg_pool2d(ctx.native_handle(), input.as_ggml_nd(), config, ctx.backend()));
}
tensor::Tensor adaptive_max_pool3d(const tensor::Tensor& input, const ggml_ops_ext::ops_adaptive_pool_nd_config& config) {
    tensor::Context& ctx = tensor::require_context(input);
    const bool has_b = (input.ndim() == 5);
    const int64_t B = has_b ? input.size(0) : 1;
    const int64_t C = input.size(has_b ? 1 : 0);
    const tensor::Tensor packed = input.reshape({B, C, input.size(-3) * input.size(-2) * input.size(-1)});
    ggml_tensor* out = detail::adaptive_max_pool3d(ctx.native_handle(), packed.as_ggml_3d(), config, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::adaptive_max_pool3d returned nullptr");
    tensor::Shape s = has_b
        ? tensor::Shape{B, C, config.output_size[2], config.output_size[1], config.output_size[0]}
        : tensor::Shape{C, config.output_size[2], config.output_size[1], config.output_size[0]};
    return tensor::Tensor::from_ggml(ctx, out, std::move(s));
}
tensor::Tensor adaptive_avg_pool3d(const tensor::Tensor& input, const ggml_ops_ext::ops_adaptive_pool_nd_config& config) {
    tensor::Context& ctx = tensor::require_context(input);
    const bool has_b = (input.ndim() == 5);
    const int64_t B = has_b ? input.size(0) : 1;
    const int64_t C = input.size(has_b ? 1 : 0);
    const tensor::Tensor packed = input.reshape({B, C, input.size(-3) * input.size(-2) * input.size(-1)});
    ggml_tensor* out = detail::adaptive_avg_pool3d(ctx.native_handle(), packed.as_ggml_3d(), config, ctx.backend());
    if (!out) throw std::runtime_error("nn::F::adaptive_avg_pool3d returned nullptr");
    tensor::Shape s = has_b
        ? tensor::Shape{B, C, config.output_size[2], config.output_size[1], config.output_size[0]}
        : tensor::Shape{C, config.output_size[2], config.output_size[1], config.output_size[0]};
    return tensor::Tensor::from_ggml(ctx, out, std::move(s));
}

} // namespace nn::functional
