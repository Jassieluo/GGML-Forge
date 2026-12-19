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
class LstmRecurrenceSYCLKernel;
template <bool HasCell>
class RecurrentInitStateSYCLKernel;
template <int GateCount>
class RecurrentGateUpdateSYCLKernel;
template <int WeightType>
class RecurrentGemvSYCLKernel;
class RecurrentGemvF32Batch4SYCLKernel;

// Sequence-level fused GRU / LSTM (torch.nn gate order; see
// contracts/recurrent.h). Phase 1 uses oneMKL F32 GEMM to project all batch * steps
// frames through weight_ih into a pool-allocated scratch buffer (decoding non-F32
// weights once per call to preserve accuracy on K-quants).
//
// Phase 2 has two paths:
//   * The original single-work-group fused kernel is kept only for the small
//     hidden / large batch corner (batch >= 32 && hidden <= 256), where one WG
//     per sequence already fills the machine and the local-memory state fits.
//   * The generic path keeps h / c / rh in pool-allocated global memory, so any
//     hidden size (including > 1024) and any batch works. batch >= 4 uses oneMKL
//     GEMM once per step (batch == 4 uses a multi-batch sub-group GEMV that
//     loads each weight row once); batch < 4 uses the single-batch sub-group
//     GEMV. Both are followed by a light gate-update kernel that applies the
//     bias and writes the new state.

static inline float recurrent_sigmoidf(float value) {
    return 1.0f / (1.0f + ::sycl::exp(-value));
}

static inline float recurrent_bf16_to_f32(uint16_t raw) {
    return ::sycl::bit_cast<float>(static_cast<uint32_t>(raw) << 16);
}

// ---- Legacy single-work-group fused recurrence (batch >= 32 && hidden <= 256) ----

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

static bool decode_weight_2d_to_f32_sycl(ggml_backend_t backend, ::sycl::queue* queue,
                                         const ggml_tensor* w, float* dst,
                                         int64_t cols, int64_t rows) {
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
    // Prefer the ggml-sycl row dequantizers (wide, block-cooperative kernels):
    // the per-element conv-weight walkers above are notably slow for K-quants.
    if (ggml_ops_ext_bridge_sycl_dequantize(backend, w, dst, GGML_TYPE_F32)) {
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

template <int WeightType>
static void launch_gru_recurrence(::sycl::queue* queue, const float* gates_x, const void* w_hh,
                                  const float* b_hh, const float* h0, bool h0_batched,
                                  float* out, int64_t hidden, int64_t steps,
                                  int64_t batch, int32_t reverse) {
    constexpr size_t local_size = 256;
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
}

template <int WeightType>
static void launch_lstm_recurrence(::sycl::queue* queue, const float* gates_x, const void* w_hh,
                                   const float* b_hh, const float* h0, bool h0_batched,
                                   const float* c0, bool c0_batched,
                                   float* out, int64_t hidden,
                                   int64_t steps, int64_t batch, int32_t reverse) {
    constexpr size_t local_size = 256;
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
}

template <int WeightType>
static void dispatch_recurrence(::sycl::queue* queue, bool lstm, const float* gates_x,
                                const void* w_hh, const float* b_hh,
                                const float* h0, bool h0_batched,
                                const float* c0, bool c0_batched,
                                float* out, int64_t hidden,
                                int64_t steps, int64_t batch, int32_t reverse) {
    if (lstm) {
        launch_lstm_recurrence<WeightType>(queue, gates_x, w_hh, b_hh, h0, h0_batched,
                                           c0, c0_batched, out, hidden, steps, batch, reverse);
    } else {
        launch_gru_recurrence<WeightType>(queue, gates_x, w_hh, b_hh, h0, h0_batched,
                                          out, hidden, steps, batch, reverse);
    }
}

// ---- Generic Phase 2 path ----------------------------------------------------

template <bool HasCell>
static void launch_recurrent_init_state(::sycl::queue* queue, float* h_buf, float* c_buf,
                                        const float* h0, bool h0_batched,
                                        const float* c0, bool c0_batched,
                                        int64_t hidden, int64_t batch) {
    queue->submit([&](::sycl::handler& handler) {
        handler.parallel_for<RecurrentInitStateSYCLKernel<HasCell>>(
            ::sycl::range<2>(static_cast<size_t>(hidden), static_cast<size_t>(batch)),
            [=](::sycl::id<2> id) {
                const int64_t j = static_cast<int64_t>(id[0]);
                const int64_t b = static_cast<int64_t>(id[1]);
                h_buf[b * hidden + j] = h0 ? h0[(h0_batched ? b * hidden : 0) + j] : 0.0f;
                if constexpr (HasCell) {
                    c_buf[b * hidden + j] = c0 ? c0[(c0_batched ? b * hidden : 0) + j] : 0.0f;
                }
            });
    });
}

// Light gate update: one work-group per 256 hidden columns of each batch. The
// caller has already produced rh = W_hh @ h (oneMKL GEMM or sub-group GEMV).
template <int GateCount>
static void launch_recurrent_gate_update(::sycl::queue* queue, const float* gates_x,
                                         const float* rh, const float* b_hh, float* h_buf,
                                         float* c_buf, float* out, int64_t hidden,
                                         int64_t steps, int64_t batch, int64_t t) {
    constexpr size_t local_size = 256;
    const int64_t hidden_blocks = (hidden + static_cast<int64_t>(local_size) - 1) /
                                  static_cast<int64_t>(local_size);
    const size_t workgroups = static_cast<size_t>(hidden_blocks * batch);
    queue->submit([&](::sycl::handler& handler) {
        handler.parallel_for<RecurrentGateUpdateSYCLKernel<GateCount>>(
            ::sycl::nd_range<1>(workgroups * local_size, local_size),
            [=](::sycl::nd_item<1> item) {
                const int64_t group = static_cast<int64_t>(item.get_group_linear_id());
                const int64_t b = group / hidden_blocks;
                const int64_t block = group - b * hidden_blocks;
                const int64_t j = block * static_cast<int64_t>(local_size) +
                                  static_cast<int64_t>(item.get_local_linear_id());
                if (j >= hidden) return;
                const int64_t gate_rows = static_cast<int64_t>(GateCount) * hidden;
                const float* gx = gates_x + (b * steps + t) * gate_rows;
                const float* rhb = rh + b * gate_rows;
                float* hb = h_buf + b * hidden;
                float* out_t = out + (b * steps + t) * hidden;
                if constexpr (GateCount == 3) {
                    const float br = b_hh ? b_hh[j] : 0.0f;
                    const float bz = b_hh ? b_hh[hidden + j] : 0.0f;
                    const float bn = b_hh ? b_hh[2 * hidden + j] : 0.0f;
                    const float r = recurrent_sigmoidf(gx[j] + rhb[j] + br);
                    const float z = recurrent_sigmoidf(gx[hidden + j] + rhb[hidden + j] + bz);
                    const float n =
                        ::sycl::tanh(gx[2 * hidden + j] + r * (rhb[2 * hidden + j] + bn));
                    const float h_new = (1.0f - z) * n + z * hb[j];
                    hb[j] = h_new;
                    out_t[j] = h_new;
                } else {
                    const float bi = b_hh ? b_hh[j] : 0.0f;
                    const float bf = b_hh ? b_hh[hidden + j] : 0.0f;
                    const float bg = b_hh ? b_hh[2 * hidden + j] : 0.0f;
                    const float bo = b_hh ? b_hh[3 * hidden + j] : 0.0f;
                    const float i = recurrent_sigmoidf(gx[j] + rhb[j] + bi);
                    const float f = recurrent_sigmoidf(gx[hidden + j] + rhb[hidden + j] + bf);
                    const float g = ::sycl::tanh(gx[2 * hidden + j] + rhb[2 * hidden + j] + bg);
                    const float o =
                        recurrent_sigmoidf(gx[3 * hidden + j] + rhb[3 * hidden + j] + bo);
                    const float c_new = f * c_buf[b * hidden + j] + i * g;
                    c_buf[b * hidden + j] = c_new;
                    const float h_new = o * ::sycl::tanh(c_new);
                    hb[j] = h_new;
                    out_t[j] = h_new;
                }
            });
    });
}

// Sub-group GEMV for batch < 8: grid = (ceil(gate_rows / sgs_per_wg), batch),
// 256 threads per work-group, one sub-group per gate row. Weight rows are read
// directly for F32 / F16 / BF16 / Q4_0 / Q8_0; the other quant types go through
// the shared F16 kernel after a one-time half decode.
template <int WeightType>
static inline float recurrent_dot_row_gemv(const void* w_hh, int64_t row, const float* h,
                                           int64_t hidden, const ::sycl::sub_group& sg) {
    const int64_t lane = static_cast<int64_t>(sg.get_local_linear_id());
    const int64_t sg_size = static_cast<int64_t>(sg.get_local_range()[0]);
    float sum = 0.0f;
    if constexpr (WeightType == GGML_TYPE_F32) {
        const float* w_row = static_cast<const float*>(w_hh) + row * hidden;
        if ((hidden & 3) == 0) {
            const auto* w4 = reinterpret_cast<const ::sycl::vec<float, 4>*>(w_row);
            const auto* h4 = reinterpret_cast<const ::sycl::vec<float, 4>*>(h);
            const int64_t count4 = hidden >> 2;
            for (int64_t i = lane; i < count4; i += sg_size) {
                const auto a = w4[i];
                const auto b = h4[i];
                sum += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
            }
        } else {
            for (int64_t j = lane; j < hidden; j += sg_size) {
                sum += w_row[j] * h[j];
            }
        }
    } else if constexpr (WeightType == GGML_TYPE_F16) {
        const ::sycl::half* w_row = static_cast<const ::sycl::half*>(w_hh) + row * hidden;
        if ((hidden & 1) == 0) {
            const auto* w2 = reinterpret_cast<const ::sycl::vec<::sycl::half, 2>*>(w_row);
            const auto* h2 = reinterpret_cast<const ::sycl::vec<float, 2>*>(h);
            const int64_t count2 = hidden >> 1;
            for (int64_t i = lane; i < count2; i += sg_size) {
                const auto a = w2[i];
                const auto b = h2[i];
                sum += static_cast<float>(a[0]) * b[0] + static_cast<float>(a[1]) * b[1];
            }
        } else {
            for (int64_t j = lane; j < hidden; j += sg_size) {
                sum += static_cast<float>(w_row[j]) * h[j];
            }
        }
    } else if constexpr (WeightType == GGML_TYPE_BF16) {
        const uint16_t* w_row = static_cast<const uint16_t*>(w_hh) + row * hidden;
        if ((hidden & 1) == 0) {
            const auto* w32 = reinterpret_cast<const uint32_t*>(w_row);
            const int64_t count2 = hidden >> 1;
            for (int64_t i = lane; i < count2; i += sg_size) {
                const uint32_t packed = w32[i];
                sum += recurrent_bf16_to_f32(static_cast<uint16_t>(packed & 0xffffu)) *
                           h[2 * i] +
                       recurrent_bf16_to_f32(static_cast<uint16_t>(packed >> 16)) *
                           h[2 * i + 1];
            }
        } else {
            for (int64_t j = lane; j < hidden; j += sg_size) {
                sum += recurrent_bf16_to_f32(w_row[j]) * h[j];
            }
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

template <int WeightType>
static void launch_recurrent_gemv(::sycl::queue* queue, const void* w_hh, const float* h_buf,
                                  float* rh_buf, int64_t hidden, int64_t gate_rows,
                                  int64_t batch) {
    constexpr size_t local_size = 256;
    constexpr size_t subgroup_size = 32;
    constexpr int64_t sgs_per_wg = static_cast<int64_t>(local_size / subgroup_size);
    const int64_t row_blocks = (gate_rows + sgs_per_wg - 1) / sgs_per_wg;
    const size_t workgroups = static_cast<size_t>(row_blocks * batch);
    queue->submit([&](::sycl::handler& handler) {
        handler.parallel_for<RecurrentGemvSYCLKernel<WeightType>>(
            ::sycl::nd_range<1>(workgroups * local_size, local_size),
            [=](::sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_size)]] {
                const int64_t group = static_cast<int64_t>(item.get_group_linear_id());
                const int64_t b = group / row_blocks;
                const int64_t block = group - b * row_blocks;
                const ::sycl::sub_group sg = item.get_sub_group();
                const int64_t row =
                    block * sgs_per_wg + static_cast<int64_t>(sg.get_group_linear_id());
                if (row < gate_rows) {
                    const float dot = recurrent_dot_row_gemv<WeightType>(
                        w_hh, row, h_buf + b * hidden, hidden, sg);
                    if (sg.get_local_linear_id() == 0) {
                        rh_buf[b * gate_rows + row] = dot;
                    }
                }
            });
    });
}

// F32 / batch==4: one sub-group per gate row accumulates all four batch
// columns together so each weight is loaded once (instead of four times).
static void launch_recurrent_gemv_f32_batch4(::sycl::queue* queue, const float* w_hh,
                                             const float* h_buf, float* rh_buf,
                                             int64_t hidden, int64_t gate_rows) {
    constexpr size_t local_size = 256;
    constexpr size_t subgroup_size = 32;
    constexpr int64_t sgs_per_wg = static_cast<int64_t>(local_size / subgroup_size);
    const int64_t row_blocks = (gate_rows + sgs_per_wg - 1) / sgs_per_wg;
    queue->submit([&](::sycl::handler& handler) {
        handler.parallel_for<RecurrentGemvF32Batch4SYCLKernel>(
            ::sycl::nd_range<1>(static_cast<size_t>(row_blocks) * local_size, local_size),
            [=](::sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_size)]] {
                const ::sycl::sub_group sg = item.get_sub_group();
                const int64_t row = static_cast<int64_t>(item.get_group_linear_id()) * sgs_per_wg +
                                    static_cast<int64_t>(sg.get_group_linear_id());
                if (row >= gate_rows) return;
                const int64_t lane = static_cast<int64_t>(sg.get_local_linear_id());
                const int64_t sg_size = static_cast<int64_t>(sg.get_local_range()[0]);
                const float* w_row = w_hh + row * hidden;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                if ((hidden & 3) == 0) {
                    const auto* w4 = reinterpret_cast<const ::sycl::vec<float, 4>*>(w_row);
                    const auto* h0 = reinterpret_cast<const ::sycl::vec<float, 4>*>(h_buf);
                    const int64_t n4 = hidden >> 2;
                    for (int64_t i = lane; i < n4; i += sg_size) {
                        const auto wv = w4[i];
                        const auto a0 = h0[i];
                        const auto a1 = h0[n4 + i];
                        const auto a2 = h0[2 * n4 + i];
                        const auto a3 = h0[3 * n4 + i];
                        s0 += wv[0] * a0[0] + wv[1] * a0[1] + wv[2] * a0[2] + wv[3] * a0[3];
                        s1 += wv[0] * a1[0] + wv[1] * a1[1] + wv[2] * a1[2] + wv[3] * a1[3];
                        s2 += wv[0] * a2[0] + wv[1] * a2[1] + wv[2] * a2[2] + wv[3] * a2[3];
                        s3 += wv[0] * a3[0] + wv[1] * a3[1] + wv[2] * a3[2] + wv[3] * a3[3];
                    }
                } else {
                    for (int64_t j = lane; j < hidden; j += sg_size) {
                        const float wv = w_row[j];
                        s0 += wv * h_buf[j];
                        s1 += wv * h_buf[hidden + j];
                        s2 += wv * h_buf[2 * hidden + j];
                        s3 += wv * h_buf[3 * hidden + j];
                    }
                }
                s0 = ::sycl::reduce_over_group(sg, s0, ::sycl::plus<float>());
                s1 = ::sycl::reduce_over_group(sg, s1, ::sycl::plus<float>());
                s2 = ::sycl::reduce_over_group(sg, s2, ::sycl::plus<float>());
                s3 = ::sycl::reduce_over_group(sg, s3, ::sycl::plus<float>());
                if (lane == 0) {
                    rh_buf[row] = s0;
                    rh_buf[gate_rows + row] = s1;
                    rh_buf[2 * gate_rows + row] = s2;
                    rh_buf[3 * gate_rows + row] = s3;
                }
            });
    });
}

static bool launch_recurrent_gemv_default(ggml_backend_t backend, ::sycl::queue* queue,
                                          const ggml_tensor* w_hh, const float* h_buf,
                                          float* rh_buf, int64_t hidden, int64_t gate_rows,
                                          int64_t batch) {
    switch (w_hh->type) {
        case GGML_TYPE_F32:
            launch_recurrent_gemv<GGML_TYPE_F32>(queue, w_hh->data, h_buf, rh_buf, hidden, gate_rows, batch);
            return true;
        case GGML_TYPE_F16:
            launch_recurrent_gemv<GGML_TYPE_F16>(queue, w_hh->data, h_buf, rh_buf, hidden, gate_rows, batch);
            return true;
        case GGML_TYPE_BF16:
            launch_recurrent_gemv<GGML_TYPE_BF16>(queue, w_hh->data, h_buf, rh_buf, hidden, gate_rows, batch);
            return true;
        case GGML_TYPE_Q4_0:
            launch_recurrent_gemv<GGML_TYPE_Q4_0>(queue, w_hh->data, h_buf, rh_buf, hidden, gate_rows, batch);
            return true;
        case GGML_TYPE_Q8_0:
            launch_recurrent_gemv<GGML_TYPE_Q8_0>(queue, w_hh->data, h_buf, rh_buf, hidden, gate_rows, batch);
            return true;
        default:
            break;
    }

    ops_sycl_pool_alloc<::sycl::half> w_hh_half_buf(backend);
    if (!w_hh_half_buf.alloc(static_cast<size_t>(hidden * gate_rows))) {
        return false;
    }
    if (ggml_ops_ext_bridge_sycl_dequantize(backend, w_hh, w_hh_half_buf.get(), GGML_TYPE_F16)) {
        launch_recurrent_gemv<GGML_TYPE_F16>(queue, w_hh_half_buf.get(), h_buf, rh_buf, hidden,
                                             gate_rows, batch);
        return true;
    }
    switch (w_hh->type) {
#define OPS_SYCL_RECURRENT_DECODE_HALF_CASE(GGML_T)                                         \
    case GGML_T:                                                                            \
        launch_dequantize_conv_weight_coalesced_sycl<GGML_T, ::sycl::half>(                 \
            queue, w_hh->data, w_hh_half_buf.get(), hidden, 1, gate_rows);                  \
        break;
        OPS_SYCL_RECURRENT_DECODE_HALF_CASE(GGML_TYPE_Q4_1)
        OPS_SYCL_RECURRENT_DECODE_HALF_CASE(GGML_TYPE_Q5_0)
        OPS_SYCL_RECURRENT_DECODE_HALF_CASE(GGML_TYPE_Q5_1)
        OPS_SYCL_RECURRENT_DECODE_HALF_CASE(GGML_TYPE_Q2_K)
        OPS_SYCL_RECURRENT_DECODE_HALF_CASE(GGML_TYPE_Q3_K)
        OPS_SYCL_RECURRENT_DECODE_HALF_CASE(GGML_TYPE_Q4_K)
        OPS_SYCL_RECURRENT_DECODE_HALF_CASE(GGML_TYPE_Q5_K)
        OPS_SYCL_RECURRENT_DECODE_HALF_CASE(GGML_TYPE_Q6_K)
        OPS_SYCL_RECURRENT_DECODE_HALF_CASE(GGML_TYPE_IQ4_NL)
        OPS_SYCL_RECURRENT_DECODE_HALF_CASE(GGML_TYPE_IQ4_XS)
        OPS_SYCL_RECURRENT_DECODE_HALF_CASE(GGML_TYPE_MXFP4)
        default:
            return false;
    }
#undef OPS_SYCL_RECURRENT_DECODE_HALF_CASE
    launch_recurrent_gemv<GGML_TYPE_F16>(queue, w_hh_half_buf.get(), h_buf, rh_buf, hidden,
                                         gate_rows, batch);
    return true;
}

static bool launch_recurrent_default(ggml_backend_t backend, ::sycl::queue* queue, bool lstm,
                                     const float* gates_x, const ggml_tensor* w_hh,
                                     const float* b_hh, const float* h0, bool h0_batched,
                                     const float* c0, bool c0_batched, float* out,
                                     int64_t hidden, int64_t steps, int64_t batch,
                                     int32_t reverse) {
    const int64_t gate_rows = (lstm ? 4 : 3) * hidden;
    ops_sycl_pool_alloc<float> h_buf(backend);
    ops_sycl_pool_alloc<float> c_buf(backend);
    ops_sycl_pool_alloc<float> rh_buf(backend);
    if (!h_buf.alloc(static_cast<size_t>(batch * hidden))) {
        return false;
    }
    if (lstm && !c_buf.alloc(static_cast<size_t>(batch * hidden))) {
        return false;
    }
    if (!rh_buf.alloc(static_cast<size_t>(batch * gate_rows))) {
        return false;
    }

    if (lstm) {
        launch_recurrent_init_state<true>(queue, h_buf.get(), c_buf.get(), h0, h0_batched,
                                          c0, c0_batched, hidden, batch);
    } else {
        launch_recurrent_init_state<false>(queue, h_buf.get(), nullptr, h0, h0_batched,
                                           nullptr, false, hidden, batch);
    }

    if (batch >= 4) {
        ops_sycl_pool_alloc<float> w_hh_f32_buf(backend);
        const float* w_hh_f32 = static_cast<const float*>(w_hh->data);
        if (w_hh->type != GGML_TYPE_F32) {
            if (!w_hh_f32_buf.alloc(static_cast<size_t>(hidden * gate_rows))) {
                return false;
            }
            if (!decode_weight_2d_to_f32_sycl(backend, queue, w_hh, w_hh_f32_buf.get(), hidden, gate_rows)) {
                return false;
            }
            w_hh_f32 = w_hh_f32_buf.get();
        }
        const bool use_batch4_gemv = batch == 4;
        for (int64_t step = 0; step < steps; ++step) {
            const int64_t t = reverse ? steps - 1 - step : step;
            if (use_batch4_gemv) {
                for (int64_t c = 0; c < batch; c += 4) {
                    launch_recurrent_gemv_f32_batch4(queue, w_hh_f32,
                                                     h_buf.get() + c * hidden,
                                                     rh_buf.get() + c * gate_rows,
                                                     hidden, gate_rows);
                }
            } else {
                oneapi::mkl::blas::column_major::gemm(
                    *queue, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                    gate_rows, batch, hidden, 1.0f, w_hh_f32, hidden,
                    h_buf.get(), hidden, 0.0f, rh_buf.get(), gate_rows);
            }
            if (lstm) {
                launch_recurrent_gate_update<4>(queue, gates_x, rh_buf.get(), b_hh, h_buf.get(),
                                                c_buf.get(), out, hidden, steps, batch, t);
            } else {
                launch_recurrent_gate_update<3>(queue, gates_x, rh_buf.get(), b_hh, h_buf.get(),
                                                c_buf.get(), out, hidden, steps, batch, t);
            }
        }
    } else {
        for (int64_t step = 0; step < steps; ++step) {
            const int64_t t = reverse ? steps - 1 - step : step;
            if (!launch_recurrent_gemv_default(backend, queue, w_hh, h_buf.get(), rh_buf.get(),
                                               hidden, gate_rows, batch)) {
                return false;
            }
            if (lstm) {
                launch_recurrent_gate_update<4>(queue, gates_x, rh_buf.get(), b_hh, h_buf.get(),
                                                c_buf.get(), out, hidden, steps, batch, t);
            } else {
                launch_recurrent_gate_update<3>(queue, gates_x, rh_buf.get(), b_hh, h_buf.get(),
                                                c_buf.get(), out, hidden, steps, batch, t);
            }
        }
    }
    return true;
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
    try {
        const float* w_ih_ptr = static_cast<const float*>(w_ih->data);
        if (w_ih->type != GGML_TYPE_F32) {
            if (!w_ih_f32_buf.alloc(static_cast<size_t>(input_dim * gate_rows))) {
                return false;
            }
            if (!decode_weight_2d_to_f32_sycl(backend, queue, w_ih, w_ih_f32_buf.get(),
                                              input_dim, gate_rows)) {
                return false;
            }
            w_ih_ptr = w_ih_f32_buf.get();
        }
        launch_project_inputs(queue, static_cast<const float*>(x->data),
                              w_ih_ptr,
                              b_ih ? static_cast<const float*>(b_ih->data) : nullptr,
                              gates_x.get(), input_dim, total_steps, gate_rows);

        const float* b_hh_ptr = b_hh ? static_cast<const float*>(b_hh->data) : nullptr;
        const float* h0_ptr = h0 ? static_cast<const float*>(h0->data) : nullptr;
        const float* c0_ptr = c0 ? static_cast<const float*>(c0->data) : nullptr;
        float* out_ptr = static_cast<float*>(node->data);

        if (batch >= 32 && hidden <= 256) {
            // The original single-WG fused kernel is kept for this corner:
            // one work-group per sequence already fills the EU.
            ops_sycl_pool_alloc<float> w_hh_f32_buf(backend);
            switch (w_hh->type) {
                case GGML_TYPE_F32:
                    dispatch_recurrence<GGML_TYPE_F32>(queue, lstm, gates_x.get(), w_hh->data,
                                                       b_hh_ptr, h0_ptr, h0_batched, c0_ptr,
                                                       c0_batched, out_ptr, hidden, steps,
                                                       batch, params.reverse);
                    break;
                case GGML_TYPE_F16:
                    dispatch_recurrence<GGML_TYPE_F16>(queue, lstm, gates_x.get(), w_hh->data,
                                                       b_hh_ptr, h0_ptr, h0_batched, c0_ptr,
                                                       c0_batched, out_ptr, hidden, steps,
                                                       batch, params.reverse);
                    break;
                case GGML_TYPE_BF16:
                    dispatch_recurrence<GGML_TYPE_BF16>(queue, lstm, gates_x.get(), w_hh->data,
                                                        b_hh_ptr, h0_ptr, h0_batched, c0_ptr,
                                                        c0_batched, out_ptr, hidden, steps,
                                                        batch, params.reverse);
                    break;
                case GGML_TYPE_Q4_0:
                    dispatch_recurrence<GGML_TYPE_Q4_0>(queue, lstm, gates_x.get(), w_hh->data,
                                                        b_hh_ptr, h0_ptr, h0_batched, c0_ptr,
                                                        c0_batched, out_ptr, hidden, steps,
                                                        batch, params.reverse);
                    break;
                case GGML_TYPE_Q8_0:
                    dispatch_recurrence<GGML_TYPE_Q8_0>(queue, lstm, gates_x.get(), w_hh->data,
                                                        b_hh_ptr, h0_ptr, h0_batched, c0_ptr,
                                                        c0_batched, out_ptr, hidden, steps,
                                                        batch, params.reverse);
                    break;
                default:
                    if (!w_hh_f32_buf.alloc(static_cast<size_t>(hidden * gate_rows))) {
                        return false;
                    }
                    if (!decode_weight_2d_to_f32_sycl(backend, queue, w_hh, w_hh_f32_buf.get(),
                                                      hidden, gate_rows)) {
                        return false;
                    }
                    dispatch_recurrence<GGML_TYPE_F32>(queue, lstm, gates_x.get(),
                                                       w_hh_f32_buf.get(), b_hh_ptr, h0_ptr,
                                                       h0_batched, c0_ptr, c0_batched, out_ptr,
                                                       hidden, steps, batch, params.reverse);
                    break;
            }
        } else {
            if (!launch_recurrent_default(backend, queue, lstm, gates_x.get(), w_hh, b_hh_ptr,
                                          h0_ptr, h0_batched, c0_ptr, c0_batched, out_ptr,
                                          hidden, steps, batch, params.reverse)) {
                return false;
            }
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
