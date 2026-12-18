#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ops/contracts/adaptive_pool_nd.h"
#include "ops/contracts/pool_nd.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

namespace nn::functional {

namespace detail {

ggml_tensor* max_pool1d(ggml_context* ctx, ggml_tensor* input,
                        const ggml_ops_ext::ops_pool_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* avg_pool1d(ggml_context* ctx, ggml_tensor* input,
                        const ggml_ops_ext::ops_pool_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* max_pool2d(ggml_context* ctx, ggml_tensor* input,
                        const ggml_ops_ext::ops_pool_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* avg_pool2d(ggml_context* ctx, ggml_tensor* input,
                        const ggml_ops_ext::ops_pool_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* max_pool3d(ggml_context* ctx, ggml_tensor* input,
                        const ggml_ops_ext::ops_pool_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* avg_pool3d(ggml_context* ctx, ggml_tensor* input,
                        const ggml_ops_ext::ops_pool_nd_config& config, ggml_backend_t backend = nullptr);

ggml_tensor* adaptive_max_pool1d(ggml_context* ctx, ggml_tensor* input,
                                 const ggml_ops_ext::ops_adaptive_pool_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* adaptive_avg_pool1d(ggml_context* ctx, ggml_tensor* input,
                                 const ggml_ops_ext::ops_adaptive_pool_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* adaptive_max_pool2d(ggml_context* ctx, ggml_tensor* input,
                                 const ggml_ops_ext::ops_adaptive_pool_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* adaptive_avg_pool2d(ggml_context* ctx, ggml_tensor* input,
                                 const ggml_ops_ext::ops_adaptive_pool_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* adaptive_max_pool3d(ggml_context* ctx, ggml_tensor* input,
                                 const ggml_ops_ext::ops_adaptive_pool_nd_config& config, ggml_backend_t backend = nullptr);
ggml_tensor* adaptive_avg_pool3d(ggml_context* ctx, ggml_tensor* input,
                                 const ggml_ops_ext::ops_adaptive_pool_nd_config& config, ggml_backend_t backend = nullptr);

} // namespace detail

tensor::Tensor max_pool1d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_pool_nd_config& config);
tensor::Tensor avg_pool1d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_pool_nd_config& config);
tensor::Tensor max_pool2d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_pool_nd_config& config);
tensor::Tensor avg_pool2d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_pool_nd_config& config);
tensor::Tensor max_pool3d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_pool_nd_config& config);
tensor::Tensor avg_pool3d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_pool_nd_config& config);

tensor::Tensor adaptive_max_pool1d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_adaptive_pool_nd_config& config);
tensor::Tensor adaptive_avg_pool1d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_adaptive_pool_nd_config& config);
tensor::Tensor adaptive_max_pool2d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_adaptive_pool_nd_config& config);
tensor::Tensor adaptive_avg_pool2d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_adaptive_pool_nd_config& config);
tensor::Tensor adaptive_max_pool3d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_adaptive_pool_nd_config& config);
tensor::Tensor adaptive_avg_pool3d(
    tensor::Context& ctx, const tensor::Tensor& input,
    const ggml_ops_ext::ops_adaptive_pool_nd_config& config);

} // namespace nn::functional
