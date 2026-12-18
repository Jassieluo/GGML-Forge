#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <vector>

namespace nn::functional {

namespace detail {

ggml_tensor* attention(
    ggml_context* ctx,
    ggml_tensor* q,
    ggml_tensor* k,
    ggml_tensor* v,
    ggml_tensor* mask = nullptr,
    ggml_tensor* weights = nullptr,
    float scale = 1.0f,
    int sliding_window = -1,
    ggml_backend_t backend = nullptr);

ggml_tensor* relative_position_keys(
    ggml_context* ctx,
    ggml_tensor* q,
    ggml_tensor* embedding,
    float scale,
    int window,
    ggml_backend_t backend = nullptr);

ggml_tensor* relative_position_values(
    ggml_context* ctx,
    ggml_tensor* weights,
    ggml_tensor* embedding,
    ggml_tensor* attention_output,
    int window,
    ggml_backend_t backend = nullptr);

} // namespace detail

tensor::Tensor attention(
    tensor::Context& ctx,
    const tensor::Tensor& q,
    const tensor::Tensor& k,
    const tensor::Tensor& v,
    const tensor::Tensor& mask = {},
    ggml_tensor* weights = nullptr,
    float scale = 1.0f,
    int sliding_window = -1);

// Builds a [seq_len, seq_len, n_heads] F32 additive causal attention mask
// (0 on allowed keys, -1e9 where c > r or, if window_size > 0, r - c >= window_size).
std::vector<float> causal_mask(int seq_len, int n_heads, int window_size = -1);

} // namespace nn::functional
