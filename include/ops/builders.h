#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <cstdint>

// Builder declarations take the contract config types by reference; callers
// that construct a config include the matching ops/contracts/<op>.h header.
namespace ggml_ops_ext {
struct ops_adaptive_pool_nd_config;
struct ops_arg_reduce_nd_config;
struct ops_conv_nd_config;
struct ops_grid_sample_2d_config;
struct ops_pad_nd_config;
struct ops_pool_nd_config;
struct ops_reduce_nd_config;
struct ops_resize_nd_config;
enum class ops_compare_mode : uint8_t;
enum class ops_logical_mode : uint8_t;
} // namespace ggml_ops_ext

// Global namespace custom operator wrapper functions
// Embedding/Gather uses GGML's native GET_ROWS kernels. Weight is a shared 2D
// table, rows may be floating-point or quantized, and indices may have up to
// three I32 dimensions. Output shape is [embedding_width, ...index_shape].
struct ggml_tensor* ggml_ops_embedding(struct ggml_context* ctx,
                                       struct ggml_tensor* weight,
                                       struct ggml_tensor* indices);

struct ggml_tensor* ggml_ops_attention(struct ggml_context* ctx, struct ggml_tensor* q,
                                       struct ggml_tensor* k, struct ggml_tensor* v,
                                       struct ggml_tensor* bias, struct ggml_tensor* attn_w,
                                       float scale, int32_t window_size, ggml_backend_t backend,
                                       struct ggml_tensor* valid_length = nullptr,
                                       struct ggml_tensor* dependency = nullptr);

struct ggml_tensor* ggml_ops_kv_cache_update(struct ggml_context* ctx, struct ggml_tensor* cache_k,
                                             struct ggml_tensor* cache_v, struct ggml_tensor* new_k,
                                             struct ggml_tensor* new_v,
                                             struct ggml_tensor* position, ggml_backend_t backend);

struct ggml_tensor* ggml_ops_conv_1d(struct ggml_context* ctx, struct ggml_tensor* w,
                                     struct ggml_tensor* x, int stride, int padding, int dilation,
                                     int groups, ggml_backend_t backend,
                                     struct ggml_tensor* bias = nullptr);

struct ggml_tensor* ggml_ops_conv_transpose_1d(struct ggml_context* ctx, struct ggml_tensor* w,
                                               struct ggml_tensor* x, int stride, int padding,
                                               int dilation, int groups, ggml_backend_t backend,
                                               struct ggml_tensor* bias = nullptr);

struct ggml_tensor* ggml_ops_conv_2d(struct ggml_context* ctx, struct ggml_tensor* weight,
                                     struct ggml_tensor* input,
                                     const ggml_ops_ext::ops_conv_nd_config& config,
                                     ggml_backend_t backend, struct ggml_tensor* bias = nullptr);

struct ggml_tensor* ggml_ops_conv_transpose_2d(struct ggml_context* ctx, struct ggml_tensor* weight,
                                               struct ggml_tensor* input,
                                               const ggml_ops_ext::ops_conv_nd_config& config,
                                               ggml_backend_t backend,
                                               struct ggml_tensor* bias = nullptr);

// Conv3D uses packed activations [W*H*D, C, N] because GGML tensors have four
// physical dimensions. config.input_size carries the logical W/H/D shape.
struct ggml_tensor* ggml_ops_conv_3d(struct ggml_context* ctx, struct ggml_tensor* weight,
                                     struct ggml_tensor* input,
                                     const ggml_ops_ext::ops_conv_nd_config& config,
                                     ggml_backend_t backend, struct ggml_tensor* bias = nullptr);

struct ggml_tensor* ggml_ops_conv_transpose_3d(struct ggml_context* ctx, struct ggml_tensor* weight,
                                               struct ggml_tensor* input,
                                               const ggml_ops_ext::ops_conv_nd_config& config,
                                               ggml_backend_t backend,
                                               struct ggml_tensor* bias = nullptr);

struct ggml_tensor* ggml_ops_pool_1d(struct ggml_context* ctx, struct ggml_tensor* input,
                                     const ggml_ops_ext::ops_pool_nd_config& config,
                                     ggml_backend_t backend = nullptr);

struct ggml_tensor* ggml_ops_pool_2d(struct ggml_context* ctx, struct ggml_tensor* input,
                                     const ggml_ops_ext::ops_pool_nd_config& config,
                                     ggml_backend_t backend = nullptr);

struct ggml_tensor* ggml_ops_pool_3d(struct ggml_context* ctx, struct ggml_tensor* input,
                                     const ggml_ops_ext::ops_pool_nd_config& config,
                                     ggml_backend_t backend = nullptr);

struct ggml_tensor* ggml_ops_pad_1d(struct ggml_context* ctx, struct ggml_tensor* input,
                                    const ggml_ops_ext::ops_pad_nd_config& config,
                                    ggml_backend_t backend = nullptr);

struct ggml_tensor* ggml_ops_pad_2d(struct ggml_context* ctx, struct ggml_tensor* input,
                                    const ggml_ops_ext::ops_pad_nd_config& config,
                                    ggml_backend_t backend = nullptr);

struct ggml_tensor* ggml_ops_pad_3d(struct ggml_context* ctx, struct ggml_tensor* input,
                                    const ggml_ops_ext::ops_pad_nd_config& config,
                                    ggml_backend_t backend = nullptr);

struct ggml_tensor*
ggml_ops_adaptive_pool_1d(struct ggml_context* ctx, struct ggml_tensor* input,
                          const ggml_ops_ext::ops_adaptive_pool_nd_config& config,
                          ggml_backend_t backend = nullptr);

struct ggml_tensor*
ggml_ops_adaptive_pool_2d(struct ggml_context* ctx, struct ggml_tensor* input,
                          const ggml_ops_ext::ops_adaptive_pool_nd_config& config,
                          ggml_backend_t backend = nullptr);

struct ggml_tensor*
ggml_ops_adaptive_pool_3d(struct ggml_context* ctx, struct ggml_tensor* input,
                          const ggml_ops_ext::ops_adaptive_pool_nd_config& config,
                          ggml_backend_t backend = nullptr);

struct ggml_tensor* ggml_ops_resize_1d(struct ggml_context* ctx, struct ggml_tensor* input,
                                       const ggml_ops_ext::ops_resize_nd_config& config,
                                       ggml_backend_t backend = nullptr);
struct ggml_tensor* ggml_ops_resize_2d(struct ggml_context* ctx, struct ggml_tensor* input,
                                       const ggml_ops_ext::ops_resize_nd_config& config,
                                       ggml_backend_t backend = nullptr);
struct ggml_tensor* ggml_ops_resize_3d(struct ggml_context* ctx, struct ggml_tensor* input,
                                       const ggml_ops_ext::ops_resize_nd_config& config,
                                       ggml_backend_t backend = nullptr);

struct ggml_tensor* ggml_ops_mish(struct ggml_context* ctx, struct ggml_tensor* x,
                                  ggml_backend_t backend);

enum class ggml_ops_gate_activation : uint8_t {
    silu,
    gelu,
    relu,
    identity,
};

// Foundational operators composed from native GGML nodes. They remain in the
// Ops API so shape/axis semantics are shared by all model categories.
struct ggml_tensor* ggml_ops_rms_norm(struct ggml_context* ctx, struct ggml_tensor* input,
                                      struct ggml_tensor* weight = nullptr, float eps = 1e-5f);

struct ggml_tensor* ggml_ops_group_norm(struct ggml_context* ctx, struct ggml_tensor* input,
                                        int groups, struct ggml_tensor* weight = nullptr,
                                        struct ggml_tensor* bias = nullptr, float eps = 1e-5f);

struct ggml_tensor* ggml_ops_l2_normalize(struct ggml_context* ctx, struct ggml_tensor* input,
                                          int axis = 0, float eps = 1e-12f);

struct ggml_tensor* ggml_ops_gated_activation(struct ggml_context* ctx, struct ggml_tensor* input,
                                              ggml_ops_gate_activation activation, int axis = 0,
                                              ggml_backend_t backend = nullptr);

struct ggml_tensor* ggml_ops_gated_tanh_sigmoid(struct ggml_context* ctx, struct ggml_tensor* x,
                                                int hidden_channels, ggml_backend_t backend);

struct ggml_tensor* ggml_ops_layer_norm(struct ggml_context* ctx, struct ggml_tensor* x,
                                        struct ggml_tensor* gamma, struct ggml_tensor* beta,
                                        float eps, ggml_backend_t backend);

struct ggml_tensor* ggml_ops_double_swish(struct ggml_context* ctx, struct ggml_tensor* x,
                                          ggml_backend_t backend);

struct ggml_tensor* ggml_ops_glu(struct ggml_context* ctx, struct ggml_tensor* x,
                                 ggml_backend_t backend);

struct ggml_tensor* ggml_ops_relative_pe_keys(struct ggml_context* ctx, struct ggml_tensor* q,
                                              struct ggml_tensor* emb_rel_k, float scale,
                                              int32_t window_size, ggml_backend_t backend);

struct ggml_tensor* ggml_ops_relative_pe_values(struct ggml_context* ctx,
                                                struct ggml_tensor* attn_w,
                                                struct ggml_tensor* emb_rel_v,
                                                struct ggml_tensor* attention_output,
                                                int32_t window_size, ggml_backend_t backend);

struct ggml_tensor* ggml_ops_instance_norm(struct ggml_context* ctx, struct ggml_tensor* x,
                                           struct ggml_tensor* gamma, struct ggml_tensor* beta,
                                           float eps, ggml_backend_t backend);

struct ggml_tensor* ggml_ops_snake(struct ggml_context* ctx, struct ggml_tensor* x, float alpha,
                                   ggml_backend_t backend);

struct ggml_tensor* ggml_ops_snake_beta(struct ggml_context* ctx, struct ggml_tensor* x,
                                        struct ggml_tensor* alpha, struct ggml_tensor* beta,
                                        ggml_backend_t backend);

struct ggml_tensor* ggml_ops_alias_free_activation(struct ggml_context* ctx, struct ggml_tensor* x,
                                                   struct ggml_tensor* up_filter,
                                                   struct ggml_tensor* down_filter,
                                                   struct ggml_tensor* alpha,
                                                   struct ggml_tensor* beta,
                                                   ggml_backend_t backend);

struct ggml_tensor* ggml_ops_ada_ln(struct ggml_context* ctx, struct ggml_tensor* x,
                                    struct ggml_tensor* scale, struct ggml_tensor* shift, float eps,
                                    ggml_backend_t backend);

// y = act(layer_norm(x [+ residual]) * gamma + beta). residual may be nullptr.
struct ggml_tensor* ggml_ops_fused_norm_act(struct ggml_context* ctx, struct ggml_tensor* x,
                                            struct ggml_tensor* gamma, struct ggml_tensor* beta,
                                            struct ggml_tensor* residual, float eps,
                                            ggml_ops_gate_activation activation,
                                            ggml_backend_t backend);

// y = x + sinusoidal PE over dims (feature, time); position (I32, 1 element)
// optionally shifts the starting position at execution time (may be nullptr).
// Kernel-required: returns nullptr when the backend has no kernel.
struct ggml_tensor* ggml_ops_pos_encoding(struct ggml_context* ctx, struct ggml_tensor* x,
                                          struct ggml_tensor* position, float base,
                                          int32_t offset, ggml_backend_t backend);

// Fused temperature softmax + top-k/top-p sampling over one logits row.
// uniform is a host-supplied F32 random value in [0, 1); output is I32 [1].
// Kernel-required: returns nullptr when the backend has no kernel.
struct ggml_tensor* ggml_ops_sample_dist(struct ggml_context* ctx, struct ggml_tensor* logits,
                                         struct ggml_tensor* uniform, int32_t top_k, float top_p,
                                         float temperature, ggml_backend_t backend);

// Windowed real STFT: signal F32 [samples, batch] + window F32 [n_fft] ->
// complex spectrum F32 [n_fft/2+1, frames, 2, batch] (dim2: 0=real, 1=imag).
// No implicit center padding. n_fft must be a power of two.
// Kernel-required: returns nullptr when the backend has no kernel.
struct ggml_tensor* ggml_ops_stft(struct ggml_context* ctx, struct ggml_tensor* signal,
                                  struct ggml_tensor* window, int32_t n_fft, int32_t hop,
                                  ggml_backend_t backend);

// Inverse STFT with synthesis window and NOLA overlap normalization:
// spectrum F32 [n_fft/2+1, frames, 2, batch] -> signal F32 [samples, batch],
// samples = (frames-1)*hop + n_fft. Matches torch.istft(center=false).
// Kernel-required: returns nullptr when the backend has no kernel.
struct ggml_tensor* ggml_ops_istft(struct ggml_context* ctx, struct ggml_tensor* spectrum,
                                   struct ggml_tensor* window, int32_t n_fft, int32_t hop,
                                   ggml_backend_t backend);

// Batched 1-D complex FFT along dim 0 of x F32 [n, rows, 2, batch]
// (dim2: 0=real, 1=imag; n a power of two). inverse includes the 1/n scale.
// Kernel-required: returns nullptr when the backend has no kernel.
struct ggml_tensor* ggml_ops_fft(struct ggml_context* ctx, struct ggml_tensor* x,
                                 bool inverse, ggml_backend_t backend);

// Magnitude sqrt(re^2+im^2) (or power spectrum when squared) of a complex
// plane tensor F32 [n, rows, 2, batch] -> F32 [n, rows, 1, batch].
// Degrades to a native view/sqr/add[/sqrt] composition without a kernel.
struct ggml_tensor* ggml_ops_complex_abs(struct ggml_context* ctx, struct ggml_tensor* x,
                                         bool squared, ggml_backend_t backend);

// Duration-based frame expansion: x F32 [channels, frames] + durations I32
// [frames] -> F32 [channels, total]; frame t repeats durations[t] times.
// total is the host-known duration sum (graph shapes are static).
// Kernel-required: returns nullptr when the backend has no kernel.
struct ggml_tensor* ggml_ops_length_regulate(struct ggml_context* ctx, struct ggml_tensor* x,
                                             struct ggml_tensor* durations, int32_t total,
                                             ggml_backend_t backend);

// Sequence-level fused GRU / LSTM: one node runs the whole sequence, gate
// order and weight layout match torch.nn.GRU / torch.nn.LSTM. x F32
// [input_dim, steps] -> y F32 [hidden, steps] (all hidden states; final
// state is the last column). Biases and initial states are optional (pass
// nullptr; both biases or neither). reverse processes the sequence
// last-to-first, writing outputs in place, for bidirectional composition.
// Kernel-required: returns nullptr when the backend has no kernel.
struct ggml_tensor* ggml_ops_gru(struct ggml_context* ctx, struct ggml_tensor* x,
                                 struct ggml_tensor* weight_ih, struct ggml_tensor* weight_hh,
                                 struct ggml_tensor* bias_ih, struct ggml_tensor* bias_hh,
                                 struct ggml_tensor* h0, bool reverse, ggml_backend_t backend);
struct ggml_tensor* ggml_ops_lstm(struct ggml_context* ctx, struct ggml_tensor* x,
                                  struct ggml_tensor* weight_ih, struct ggml_tensor* weight_hh,
                                  struct ggml_tensor* bias_ih, struct ggml_tensor* bias_hh,
                                  struct ggml_tensor* h0, struct ggml_tensor* c0, bool reverse,
                                  ggml_backend_t backend);

// Arbitrary-axis sum/mean/max/min reduction. Axes are a bit mask over GGML
// dimensions ne[0]..ne[3]. Accumulation is F32; output retains input storage type.
struct ggml_tensor* ggml_ops_reduce_nd(
    struct ggml_context* ctx, struct ggml_tensor* input,
    const ggml_ops_ext::ops_reduce_nd_config& config, ggml_backend_t backend);
struct ggml_tensor* ggml_ops_arg_reduce_nd(
    struct ggml_context* ctx, struct ggml_tensor* input,
    const ggml_ops_ext::ops_arg_reduce_nd_config& config, ggml_backend_t backend);
struct ggml_tensor* ggml_ops_compare(struct ggml_context* ctx, struct ggml_tensor* lhs,
                                     struct ggml_tensor* rhs, ggml_ops_ext::ops_compare_mode mode,
                                     ggml_backend_t backend);
struct ggml_tensor* ggml_ops_logical(struct ggml_context* ctx, struct ggml_tensor* lhs,
                                     struct ggml_tensor* rhs, ggml_ops_ext::ops_logical_mode mode,
                                     ggml_backend_t backend);
struct ggml_tensor* ggml_ops_where(struct ggml_context* ctx, struct ggml_tensor* condition,
                                   struct ggml_tensor* when_true, struct ggml_tensor* when_false,
                                   ggml_backend_t backend);
struct ggml_tensor* ggml_ops_grid_sample_2d(
    struct ggml_context* ctx, struct ggml_tensor* input, struct ggml_tensor* grid,
    const ggml_ops_ext::ops_grid_sample_2d_config& config, ggml_backend_t backend);
