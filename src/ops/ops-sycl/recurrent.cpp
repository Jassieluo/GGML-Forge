#include "common.hpp"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "ops/ops.h"
#include "ops_sycl.h"
#include "quantized_conv.h"
#include <oneapi/mkl/blas.hpp>

#include <cstdio>
#include <cstring>

namespace ggml_ops_ext {
namespace sycl {

class RecurrentAddBiasSYCLKernel;
class RecurrentCastF16ToF32SYCLKernel;
class RecurrentCastBf16ToF32SYCLKernel;
template <int WeightType>
class GruRecurrenceSYCLKernel;
template <int WeightType>
class GruRecurrenceGlobalSYCLKernel;
template <int WeightType>
class LstmRecurrenceSYCLKernel;
template <int WeightType>
class LstmRecurrenceGlobalSYCLKernel;

// Sequence-level fused GRU / LSTM (torch.nn gate order; see
// contracts/recurrent.h). Phase 1 uses oneMKL F32 GEMM to project all batch * steps
// frames through weight_ih into a pool-allocated scratch buffer (decoding non-F32
// weights once per call to preserve accuracy on K-quants). Phase 2 launches one
// work-group per batch sequence with h (and c for LSTM) plus the per-step gate
// scratch in local memory for hidden <= ops_sycl_recurrent_max_hidden, or a
// pool-allocated global-memory buffer for larger hidden sizes. Sub-groups
// cooperate on each gate row dot product for coalesced w_hh reads;
// F32/F16/BF16/Q8_0/Q4_0 read weight_hh directly with zero decode buffer.

static inline float recurrent_sigmoidf(float value) {
    return 1.0f / (1.0f + ::sycl::exp(-value));
}

static inline float recurrent_bf16_to_f32(uint16_t raw) {
    return ::sycl::bit_cast<float>(static_cast<uint32_t>(raw) << 16);
}

template <int WeightType, typename HVec>
static inline float recurrent_dot_row_sg(const void* w_hh, int64_t row, const HVec& h,
                                         int64_t hidden, const ::sycl::sub_group& sg) {
    const int64_t lane = static_cast<int64_t>(sg.get_local_linear_id());
    const int64_t sg_size = static_cast<int64_t>(sg.get_local_range()[0]);
    float sum = 0.0f;
    if constexpr (WeightType == GGML_TYPE_F32) {
        const float* w_row = static_cast<const float*>(w_hh) + row * hidden;
        for (int64_t j = lane; j < hidden; j += sg_size) {
            sum += w_row[j] * h[j];
        }
    } else if constexpr (WeightType == GGML_TYPE_F16) {
        const ::sycl::half* w_row = static_cast<const ::sycl::half*>(w_hh) + row * hidden;
        for (int64_t j = lane; j < hidden; j += sg_size) {
            sum += static_cast<float>(w_row[j]) * h[j];
        }
    } else if constexpr (WeightType == GGML_TYPE_BF16) {
        const uint16_t* w_row = static_cast<const uint16_t*>(w_hh) + row * hidden;
        for (int64_t j = lane; j < hidden; j += sg_size) {
            sum += recurrent_bf16_to_f32(w_row[j]) * h[j];
        }
    } else if constexpr (WeightType == GGML_TYPE_Q4_0) {
        const int64_t blocks_per_row = hidden / QK4_0;
        const block_q4_0* blocks = static_cast<const block_q4_0*>(w_hh) + row * blocks_per_row;
        for (int64_t j = lane; j < hidden; j += sg_size) {
            const int64_t bi = j >> 5;
            const int idx = static_cast<int>(j & 31);
            const block_q4_0& blk = blocks[bi];
            const uint8_t packed = blk.qs[idx & 15];
            const int q = ((idx < 16) ? (packed & 0x0f) : (packed >> 4)) - 8;
            sum += static_cast<float>(blk.d) * static_cast<float>(q) * h[j];
        }
    } else if constexpr (WeightType == GGML_TYPE_Q8_0) {
        const int64_t blocks_per_row = hidden / QK8_0;
        const block_q8_0* blocks = static_cast<const block_q8_0*>(w_hh) + row * blocks_per_row;
        for (int64_t j = lane; j < hidden; j += sg_size) {
            const int64_t bi = j >> 5;
            const int idx = static_cast<int>(j & 31);
            const block_q8_0& blk = blocks[bi];
            sum += static_cast<float>(blk.d) * static_cast<float>(blk.qs[idx]) * h[j];
        }
    }
    return ::sycl::reduce_over_group(sg, sum, ::sycl::plus<float>());
}

static bool decode_weight_2d_to_f32_sycl(::sycl::queue* queue, const ggml_tensor* w,
                                         float* dst, int64_t cols, int64_t rows) {
    const int64_t count = cols * rows;
    if (w->type == GGML_TYPE_F16) {
        const ::sycl::half* src = static_cast<const ::sycl::half*>(w->data);
        queue->submit([&](::sycl::handler& handler) {
            handler.parallel_for<RecurrentCastF16ToF32SYCLKernel>(
                ::sycl::range<1>(static_cast<size_t>(count)), [=](::sycl::id<1> id) {
                    const int64_t idx = static_cast<int64_t>(id[0]);
                    dst[idx] = static_cast<float>(src[idx]);
                });
        });
        return true;
    }
    if (w->type == GGML_TYPE_BF16) {
        const uint16_t* src = static_cast<const uint16_t*>(w->data);
        queue->submit([&](::sycl::handler& handler) {
            handler.parallel_for<RecurrentCastBf16ToF32SYCLKernel>(
                ::sycl::range<1>(static_cast<size_t>(count)), [=](::sycl::id<1> id) {
                    const int64_t idx = static_cast<int64_t>(id[0]);
                    dst[idx] = recurrent_bf16_to_f32(src[idx]);
                });
        });
        return true;
    }
#define OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_T)                                             \
    case GGML_T:                                                                            \
        launch_dequantize_conv_weight_coalesced_sycl<GGML_T, float>(                        \
            queue, w->data, dst, cols, 1, rows);                                            \
        return true;
    switch (w->type) {
        OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q4_0)
        OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q4_1)
        OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q5_0)
        OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q5_1)
        OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q8_0)
        OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q2_K)
        OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q3_K)
        OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q4_K)
        OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q5_K)
        OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q6_K)
        OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_TYPE_IQ4_NL)
        OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_TYPE_IQ4_XS)
        OPS_SYCL_RECURRENT_DEQUANT_CASE(GGML_TYPE_MXFP4)
        default:
            return false;
    }
#undef OPS_SYCL_RECURRENT_DEQUANT_CASE
}

static void launch_project_inputs(::sycl::queue* queue, const float* x, const float* w_ih,
                                  const float* b_ih, float* gates_x, int64_t input_dim,
                                  int64_t total_steps, int64_t gate_rows) {
    oneapi::mkl::blas::column_major::gemm(
        *queue,
        oneapi::mkl::transpose::trans,
        oneapi::mkl::transpose::nontrans,
        gate_rows, total_steps, input_dim,
        1.0f,
        w_ih, input_dim,
        x, input_dim,
        0.0f,
        gates_x, gate_rows);
    if (b_ih) {
        const size_t count = static_cast<size_t>(total_steps * gate_rows);
        queue->submit([&](::sycl::handler& handler) {
            handler.parallel_for<RecurrentAddBiasSYCLKernel>(
                ::sycl::range<1>(count), [=](::sycl::id<1> id) {
                    const int64_t idx = static_cast<int64_t>(id[0]);
                    gates_x[idx] += b_ih[idx % gate_rows];
                });
        });
    }
}

// One work-group per batch sequence; state = h[hidden] + rh[3 * hidden].
template <int WeightType>
static void launch_gru_recurrence(::sycl::queue* queue, const float* gates_x, const void* w_hh,
                                  const float* b_hh, const float* h0, bool h0_batched,
                                  float* out, float* global_state, int64_t hidden,
                                  int64_t steps, int64_t batch, int32_t reverse) {
    constexpr size_t local_size = 256;
    if (!global_state) {
        queue->submit([&](::sycl::handler& handler) {
            ::sycl::local_accessor<float, 1> h(::sycl::range<1>(static_cast<size_t>(hidden)), handler);
            ::sycl::local_accessor<float, 1> rh(::sycl::range<1>(static_cast<size_t>(3 * hidden)),
                                                handler);
            handler.parallel_for<GruRecurrenceSYCLKernel<WeightType>>(
                ::sycl::nd_range<1>(static_cast<size_t>(batch) * local_size, local_size),
                [=](::sycl::nd_item<1> item) {
                    const int64_t b = static_cast<int64_t>(item.get_group_linear_id());
                    const int64_t lid = static_cast<int64_t>(item.get_local_linear_id());
                    const int64_t stride = static_cast<int64_t>(local_size);
                    const ::sycl::sub_group sg = item.get_sub_group();
                    const int64_t sg_id = static_cast<int64_t>(sg.get_group_linear_id());
                    const int64_t n_sg = static_cast<int64_t>(sg.get_group_linear_range());
                    const int64_t lane = static_cast<int64_t>(sg.get_local_linear_id());
                    const int64_t gate_rows = 3 * hidden;
                    const float* gx_seq = gates_x + b * steps * gate_rows;
                    float* out_seq = out + b * steps * hidden;
                    const float* h0_seq = h0 ? (h0 + (h0_batched ? b * hidden : 0)) : nullptr;
                    for (int64_t j = lid; j < hidden; j += stride) {
                        h[j] = h0_seq ? h0_seq[j] : 0.0f;
                    }
                    item.barrier(::sycl::access::fence_space::local_space);
                    for (int64_t step = 0; step < steps; ++step) {
                        const int64_t t = reverse ? steps - 1 - step : step;
                        for (int64_t row = sg_id; row < gate_rows; row += n_sg) {
                            const float dot = recurrent_dot_row_sg<WeightType>(w_hh, row, h, hidden, sg);
                            if (lane == 0) {
                                rh[row] = (b_hh ? b_hh[row] : 0.0f) + dot;
                            }
                        }
                        item.barrier(::sycl::access::fence_space::local_space);
                        const float* gx = gx_seq + t * gate_rows;
                        float* out_t = out_seq + t * hidden;
                        for (int64_t j = lid; j < hidden; j += stride) {
                            const float r = recurrent_sigmoidf(gx[j] + rh[j]);
                            const float z = recurrent_sigmoidf(gx[hidden + j] + rh[hidden + j]);
                            const float n =
                                ::sycl::tanh(gx[2 * hidden + j] + r * rh[2 * hidden + j]);
                            h[j] = (1.0f - z) * n + z * h[j];
                            out_t[j] = h[j];
                        }
                        item.barrier(::sycl::access::fence_space::local_space);
                    }
                });
        });
    } else {
        queue->submit([&](::sycl::handler& handler) {
            handler.parallel_for<GruRecurrenceGlobalSYCLKernel<WeightType>>(
                ::sycl::nd_range<1>(static_cast<size_t>(batch) * local_size, local_size),
                [=](::sycl::nd_item<1> item) {
                    const int64_t b = static_cast<int64_t>(item.get_group_linear_id());
                    const int64_t lid = static_cast<int64_t>(item.get_local_linear_id());
                    const int64_t stride = static_cast<int64_t>(local_size);
                    const ::sycl::sub_group sg = item.get_sub_group();
                    const int64_t sg_id = static_cast<int64_t>(sg.get_group_linear_id());
                    const int64_t n_sg = static_cast<int64_t>(sg.get_group_linear_range());
                    const int64_t lane = static_cast<int64_t>(sg.get_local_linear_id());
                    const int64_t gate_rows = 3 * hidden;
                    float* state_base = global_state + b * (hidden + gate_rows);
                    float* h = state_base;
                    float* rh = state_base + hidden;
                    const float* gx_seq = gates_x + b * steps * gate_rows;
                    float* out_seq = out + b * steps * hidden;
                    const float* h0_seq = h0 ? (h0 + (h0_batched ? b * hidden : 0)) : nullptr;
                    for (int64_t j = lid; j < hidden; j += stride) {
                        h[j] = h0_seq ? h0_seq[j] : 0.0f;
                    }
                    item.barrier(::sycl::access::fence_space::global_space);
                    for (int64_t step = 0; step < steps; ++step) {
                        const int64_t t = reverse ? steps - 1 - step : step;
                        for (int64_t row = sg_id; row < gate_rows; row += n_sg) {
                            const float dot = recurrent_dot_row_sg<WeightType>(w_hh, row, h, hidden, sg);
                            if (lane == 0) {
                                rh[row] = (b_hh ? b_hh[row] : 0.0f) + dot;
                            }
                        }
                        item.barrier(::sycl::access::fence_space::global_space);
                        const float* gx = gx_seq + t * gate_rows;
                        float* out_t = out_seq + t * hidden;
                        for (int64_t j = lid; j < hidden; j += stride) {
                            const float r = recurrent_sigmoidf(gx[j] + rh[j]);
                            const float z = recurrent_sigmoidf(gx[hidden + j] + rh[hidden + j]);
                            const float n =
                                ::sycl::tanh(gx[2 * hidden + j] + r * rh[2 * hidden + j]);
                            h[j] = (1.0f - z) * n + z * h[j];
                            out_t[j] = h[j];
                        }
                        item.barrier(::sycl::access::fence_space::global_space);
                    }
                });
        });
    }
}

// One work-group per batch sequence; state = h[hidden] + c[hidden] + rh[4 * hidden].
template <int WeightType>
static void launch_lstm_recurrence(::sycl::queue* queue, const float* gates_x, const void* w_hh,
                                   const float* b_hh, const float* h0, bool h0_batched,
                                   const float* c0, bool c0_batched,
                                   float* out, float* global_state, int64_t hidden,
                                   int64_t steps, int64_t batch, int32_t reverse) {
    constexpr size_t local_size = 256;
    if (!global_state) {
        queue->submit([&](::sycl::handler& handler) {
            ::sycl::local_accessor<float, 1> h(::sycl::range<1>(static_cast<size_t>(hidden)), handler);
            ::sycl::local_accessor<float, 1> c(::sycl::range<1>(static_cast<size_t>(hidden)), handler);
            ::sycl::local_accessor<float, 1> rh(::sycl::range<1>(static_cast<size_t>(4 * hidden)),
                                                handler);
            handler.parallel_for<LstmRecurrenceSYCLKernel<WeightType>>(
                ::sycl::nd_range<1>(static_cast<size_t>(batch) * local_size, local_size),
                [=](::sycl::nd_item<1> item) {
                    const int64_t b = static_cast<int64_t>(item.get_group_linear_id());
                    const int64_t lid = static_cast<int64_t>(item.get_local_linear_id());
                    const int64_t stride = static_cast<int64_t>(local_size);
                    const ::sycl::sub_group sg = item.get_sub_group();
                    const int64_t sg_id = static_cast<int64_t>(sg.get_group_linear_id());
                    const int64_t n_sg = static_cast<int64_t>(sg.get_group_linear_range());
                    const int64_t lane = static_cast<int64_t>(sg.get_local_linear_id());
                    const int64_t gate_rows = 4 * hidden;
                    const float* gx_seq = gates_x + b * steps * gate_rows;
                    float* out_seq = out + b * steps * hidden;
                    const float* h0_seq = h0 ? (h0 + (h0_batched ? b * hidden : 0)) : nullptr;
                    const float* c0_seq = c0 ? (c0 + (c0_batched ? b * hidden : 0)) : nullptr;
                    for (int64_t j = lid; j < hidden; j += stride) {
                        h[j] = h0_seq ? h0_seq[j] : 0.0f;
                        c[j] = c0_seq ? c0_seq[j] : 0.0f;
                    }
                    item.barrier(::sycl::access::fence_space::local_space);
                    for (int64_t step = 0; step < steps; ++step) {
                        const int64_t t = reverse ? steps - 1 - step : step;
                        for (int64_t row = sg_id; row < gate_rows; row += n_sg) {
                            const float dot = recurrent_dot_row_sg<WeightType>(w_hh, row, h, hidden, sg);
                            if (lane == 0) {
                                rh[row] = (b_hh ? b_hh[row] : 0.0f) + dot;
                            }
                        }
                        item.barrier(::sycl::access::fence_space::local_space);
                        const float* gx = gx_seq + t * gate_rows;
                        float* out_t = out_seq + t * hidden;
                        for (int64_t j = lid; j < hidden; j += stride) {
                            const float i = recurrent_sigmoidf(gx[j] + rh[j]);
                            const float f = recurrent_sigmoidf(gx[hidden + j] + rh[hidden + j]);
                            const float g = ::sycl::tanh(gx[2 * hidden + j] + rh[2 * hidden + j]);
                            const float o =
                                recurrent_sigmoidf(gx[3 * hidden + j] + rh[3 * hidden + j]);
                            c[j] = f * c[j] + i * g;
                            h[j] = o * ::sycl::tanh(c[j]);
                            out_t[j] = h[j];
                        }
                        item.barrier(::sycl::access::fence_space::local_space);
                    }
                });
        });
    } else {
        queue->submit([&](::sycl::handler& handler) {
            handler.parallel_for<LstmRecurrenceGlobalSYCLKernel<WeightType>>(
                ::sycl::nd_range<1>(static_cast<size_t>(batch) * local_size, local_size),
                [=](::sycl::nd_item<1> item) {
                    const int64_t b = static_cast<int64_t>(item.get_group_linear_id());
                    const int64_t lid = static_cast<int64_t>(item.get_local_linear_id());
                    const int64_t stride = static_cast<int64_t>(local_size);
                    const ::sycl::sub_group sg = item.get_sub_group();
                    const int64_t sg_id = static_cast<int64_t>(sg.get_group_linear_id());
                    const int64_t n_sg = static_cast<int64_t>(sg.get_group_linear_range());
                    const int64_t lane = static_cast<int64_t>(sg.get_local_linear_id());
                    const int64_t gate_rows = 4 * hidden;
                    float* state_base = global_state + b * (2 * hidden + gate_rows);
                    float* h = state_base;
                    float* c = state_base + hidden;
                    float* rh = state_base + 2 * hidden;
                    const float* gx_seq = gates_x + b * steps * gate_rows;
                    float* out_seq = out + b * steps * hidden;
                    const float* h0_seq = h0 ? (h0 + (h0_batched ? b * hidden : 0)) : nullptr;
                    const float* c0_seq = c0 ? (c0 + (c0_batched ? b * hidden : 0)) : nullptr;
                    for (int64_t j = lid; j < hidden; j += stride) {
                        h[j] = h0_seq ? h0_seq[j] : 0.0f;
                        c[j] = c0_seq ? c0_seq[j] : 0.0f;
                    }
                    item.barrier(::sycl::access::fence_space::global_space);
                    for (int64_t step = 0; step < steps; ++step) {
                        const int64_t t = reverse ? steps - 1 - step : step;
                        for (int64_t row = sg_id; row < gate_rows; row += n_sg) {
                            const float dot = recurrent_dot_row_sg<WeightType>(w_hh, row, h, hidden, sg);
                            if (lane == 0) {
                                rh[row] = (b_hh ? b_hh[row] : 0.0f) + dot;
                            }
                        }
                        item.barrier(::sycl::access::fence_space::global_space);
                        const float* gx = gx_seq + t * gate_rows;
                        float* out_t = out_seq + t * hidden;
                        for (int64_t j = lid; j < hidden; j += stride) {
                            const float i = recurrent_sigmoidf(gx[j] + rh[j]);
                            const float f = recurrent_sigmoidf(gx[hidden + j] + rh[hidden + j]);
                            const float g = ::sycl::tanh(gx[2 * hidden + j] + rh[2 * hidden + j]);
                            const float o =
                                recurrent_sigmoidf(gx[3 * hidden + j] + rh[3 * hidden + j]);
                            c[j] = f * c[j] + i * g;
                            h[j] = o * ::sycl::tanh(c[j]);
                            out_t[j] = h[j];
                        }
                        item.barrier(::sycl::access::fence_space::global_space);
                    }
                });
        });
    }
}

template <int WeightType>
static void dispatch_recurrence(::sycl::queue* queue, bool lstm, const float* gates_x,
                                const void* w_hh, const float* b_hh,
                                const float* h0, bool h0_batched,
                                const float* c0, bool c0_batched,
                                float* out, float* global_state, int64_t hidden,
                                int64_t steps, int64_t batch, int32_t reverse) {
    if (lstm) {
        launch_lstm_recurrence<WeightType>(queue, gates_x, w_hh, b_hh, h0, h0_batched,
                                           c0, c0_batched, out, global_state, hidden,
                                           steps, batch, reverse);
    } else {
        launch_gru_recurrence<WeightType>(queue, gates_x, w_hh, b_hh, h0, h0_batched,
                                          out, global_state, hidden, steps, batch, reverse);
    }
}

static bool launch_recurrent(ggml_backend_t backend, ggml_tensor* node, bool lstm) {
    ::sycl::queue* queue =
        static_cast<::sycl::queue*>(ggml_ops_ext_bridge_sycl_get_queue(backend));
    if (!queue) {
        return false;
    }

    const ggml_tensor* x = node->src[0];
    const ggml_tensor* w_ih = node->src[1];
    const ggml_tensor* w_hh = node->src[2];
    const ggml_tensor* b_ih = node->src[3];
    const ggml_tensor* b_hh = node->src[4];
    const ggml_tensor* h0 = node->src[5];
    const ggml_tensor* c0 = lstm ? node->src[6] : nullptr;
    ops_recurrent_params params;
    std::memcpy(&params, node->op_params, sizeof(params));

    const int64_t input_dim = x->ne[0];
    const int64_t steps = x->ne[1];
    const int64_t batch = x->ne[2];
    const int64_t total_steps = steps * batch;
    const int64_t hidden = w_hh->ne[0];
    const int64_t gate_rows = (lstm ? 4 : 3) * hidden;
    const bool h0_batched = h0 && h0->ne[1] > 1;
    const bool c0_batched = c0 && c0->ne[1] > 1;

    ops_sycl_pool_alloc<float> gates_x(backend);
    if (!gates_x.alloc(static_cast<size_t>(total_steps * gate_rows))) {
        return false;
    }

    ops_sycl_pool_alloc<float> w_ih_f32_buf(backend);
    ops_sycl_pool_alloc<float> w_hh_f32_buf(backend);
    ops_sycl_pool_alloc<float> global_state_buf(backend);
    try {
        const float* w_ih_ptr = static_cast<const float*>(w_ih->data);
        if (w_ih->type != GGML_TYPE_F32) {
            if (!w_ih_f32_buf.alloc(static_cast<size_t>(input_dim * gate_rows))) {
                return false;
            }
            if (!decode_weight_2d_to_f32_sycl(queue, w_ih, w_ih_f32_buf.get(),
                                              input_dim, gate_rows)) {
                return false;
            }
            w_ih_ptr = w_ih_f32_buf.get();
        }
        launch_project_inputs(queue, static_cast<const float*>(x->data),
                              w_ih_ptr,
                              b_ih ? static_cast<const float*>(b_ih->data) : nullptr,
                              gates_x.get(), input_dim, total_steps, gate_rows);

        const bool use_global_state = hidden > ops_sycl_recurrent_max_hidden;
        if (use_global_state) {
            const int64_t state_per_batch = (lstm ? 2 : 1) * hidden + gate_rows;
            if (!global_state_buf.alloc(static_cast<size_t>(batch * state_per_batch))) {
                return false;
            }
        }
        float* global_state_ptr = use_global_state ? global_state_buf.get() : nullptr;

        const float* b_hh_ptr = b_hh ? static_cast<const float*>(b_hh->data) : nullptr;
        const float* h0_ptr = h0 ? static_cast<const float*>(h0->data) : nullptr;
        const float* c0_ptr = c0 ? static_cast<const float*>(c0->data) : nullptr;
        float* out_ptr = static_cast<float*>(node->data);
        switch (w_hh->type) {
            case GGML_TYPE_F32:
                dispatch_recurrence<GGML_TYPE_F32>(queue, lstm, gates_x.get(), w_hh->data,
                                                   b_hh_ptr, h0_ptr, h0_batched, c0_ptr,
                                                   c0_batched, out_ptr, global_state_ptr, hidden,
                                                   steps, batch, params.reverse);
                break;
            case GGML_TYPE_F16:
                dispatch_recurrence<GGML_TYPE_F16>(queue, lstm, gates_x.get(), w_hh->data,
                                                   b_hh_ptr, h0_ptr, h0_batched, c0_ptr,
                                                   c0_batched, out_ptr, global_state_ptr, hidden,
                                                   steps, batch, params.reverse);
                break;
            case GGML_TYPE_BF16:
                dispatch_recurrence<GGML_TYPE_BF16>(queue, lstm, gates_x.get(), w_hh->data,
                                                    b_hh_ptr, h0_ptr, h0_batched, c0_ptr,
                                                    c0_batched, out_ptr, global_state_ptr, hidden,
                                                    steps, batch, params.reverse);
                break;
            case GGML_TYPE_Q4_0:
                dispatch_recurrence<GGML_TYPE_Q4_0>(queue, lstm, gates_x.get(), w_hh->data,
                                                    b_hh_ptr, h0_ptr, h0_batched, c0_ptr,
                                                    c0_batched, out_ptr, global_state_ptr, hidden,
                                                    steps, batch, params.reverse);
                break;
            case GGML_TYPE_Q8_0:
                dispatch_recurrence<GGML_TYPE_Q8_0>(queue, lstm, gates_x.get(), w_hh->data,
                                                    b_hh_ptr, h0_ptr, h0_batched, c0_ptr,
                                                    c0_batched, out_ptr, global_state_ptr, hidden,
                                                    steps, batch, params.reverse);
                break;
            default:
                if (!w_hh_f32_buf.alloc(static_cast<size_t>(hidden * gate_rows))) {
                    return false;
                }
                if (!decode_weight_2d_to_f32_sycl(queue, w_hh, w_hh_f32_buf.get(),
                                                  hidden, gate_rows)) {
                    return false;
                }
                dispatch_recurrence<GGML_TYPE_F32>(queue, lstm, gates_x.get(), w_hh_f32_buf.get(),
                                                   b_hh_ptr, h0_ptr, h0_batched, c0_ptr,
                                                   c0_batched, out_ptr, global_state_ptr, hidden,
                                                   steps, batch, params.reverse);
                break;
        }
        // The scratch buffer returns to the pool at scope exit; the in-order
        // queue keeps any future reuse ordered after these kernels.
    } catch (const ::sycl::exception& error) {
        std::fprintf(stderr, "[ops-sycl] %s failed: %s\n", lstm ? "lstm" : "gru", error.what());
        return false;
    }
    return true;
}

bool ggml_sycl_op_gru_entry(ggml_backend_t backend, struct ggml_tensor* node) {
    return launch_recurrent(backend, node, false);
}

bool ggml_sycl_op_lstm_entry(ggml_backend_t backend, struct ggml_tensor* node) {
    return launch_recurrent(backend, node, true);
}

} // namespace sycl
} // namespace ggml_ops_ext
