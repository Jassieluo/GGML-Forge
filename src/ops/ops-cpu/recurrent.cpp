#include "ops/cpu.h"
#include "ops/ops.h"
#define GGML_COMMON_DECL_CPP
#include "ggml.h"
#include "ggml-common.h"
#include "f16_convert.h"
#include "matmul_f32.h"
#include "ops_cpu_common.h"
#if defined(__AVX2__) || defined(_M_AVX2)
#include "quantized_block_avx2.h"
#include <immintrin.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ggml_ops_ext::cpu {
namespace {

inline float sigmoidf(float value) {
    return 1.0f / (1.0f + std::exp(-value));
}

enum class WeightDotKind {
    f32,
    f16,
    bf16,
    q4_0,
    q8_0,
    q4_k,
    decoded_f32,
};

WeightDotKind select_weight_dot_kind(ggml_type type, int64_t hidden) {
    if (type == GGML_TYPE_F32) {
        return WeightDotKind::f32;
    }
#if defined(__AVX2__) || defined(_M_AVX2)
    if (type == GGML_TYPE_F16) {
        return WeightDotKind::f16;
    }
    if (type == GGML_TYPE_BF16) {
        return WeightDotKind::bf16;
    }
    if (type == GGML_TYPE_Q4_0 && (hidden % QK4_0) == 0) {
        return WeightDotKind::q4_0;
    }
    if (type == GGML_TYPE_Q8_0 && (hidden % QK8_0) == 0) {
        return WeightDotKind::q8_0;
    }
    if (type == GGML_TYPE_Q4_K && (hidden % QK_K) == 0) {
        return WeightDotKind::q4_k;
    }
#else
    (void)hidden;
#endif
    return WeightDotKind::decoded_f32;
}

#if defined(__AVX2__) || defined(_M_AVX2)
inline void dot_f32_x4_avx2(int64_t n, const float* h,
                            const float* w0, const float* w1,
                            const float* w2, const float* w3,
                            float& d0, float& d1, float& d2, float& d3) {
    const int64_t np = n & ~int64_t(7);
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    for (int64_t j = 0; j < np; j += 8) {
        const __m256 vh = _mm256_loadu_ps(h + j);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j), vh, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + j), vh, s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + j), vh, s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + j), vh, s3);
    }
    float r0 = horizontal_sum_avx2(s0);
    float r1 = horizontal_sum_avx2(s1);
    float r2 = horizontal_sum_avx2(s2);
    float r3 = horizontal_sum_avx2(s3);
    for (int64_t j = np; j < n; ++j) {
        const float hv = h[j];
        r0 += w0[j] * hv;
        r1 += w1[j] * hv;
        r2 += w2[j] * hv;
        r3 += w3[j] * hv;
    }
    d0 = r0;
    d1 = r1;
    d2 = r2;
    d3 = r3;
}

inline float dot_f16_row_avx2(const ggml_fp16_t* w_row, const float* h, int64_t n) {
    const int64_t np = n & ~int64_t(7);
    __m256 sum = _mm256_setzero_ps();
    for (int64_t j = 0; j < np; j += 8) {
        const __m256 vw = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row + j)));
        sum = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h + j), sum);
    }
    float total = horizontal_sum_avx2(sum);
    for (int64_t j = np; j < n; ++j) {
        total += ops_cpu_f16_to_f32(w_row[j]) * h[j];
    }
    return total;
}

inline float dot_bf16_row_avx2(const uint16_t* w_row, const float* h, int64_t n) {
    const int64_t np = n & ~int64_t(7);
    __m256 sum = _mm256_setzero_ps();
    for (int64_t j = 0; j < np; j += 8) {
        const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row + j));
        const __m256 vw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw16), 16));
        sum = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h + j), sum);
    }
    float total = horizontal_sum_avx2(sum);
    for (int64_t j = np; j < n; ++j) {
        const uint32_t bits = static_cast<uint32_t>(w_row[j]) << 16;
        float wf = 0.0f;
        std::memcpy(&wf, &bits, sizeof(wf));
        total += wf * h[j];
    }
    return total;
}
#endif

inline float dot_w_hh_row(WeightDotKind kind, const void* w_data, int64_t row,
                          const float* h, int64_t hidden) {
    switch (kind) {
        case WeightDotKind::f32:
        case WeightDotKind::decoded_f32:
            return ops_vec_dot_f32(static_cast<int>(hidden),
                                   static_cast<const float*>(w_data) + row * hidden, h);
#if defined(__AVX2__) || defined(_M_AVX2)
        case WeightDotKind::f16:
            return dot_f16_row_avx2(static_cast<const ggml_fp16_t*>(w_data) + row * hidden, h, hidden);
        case WeightDotKind::bf16:
            return dot_bf16_row_avx2(static_cast<const uint16_t*>(w_data) + row * hidden, h, hidden);
        case WeightDotKind::q4_0: {
            const int64_t blocks_per_row = hidden / QK4_0;
            const block_q4_0* blocks = static_cast<const block_q4_0*>(w_data) + row * blocks_per_row;
            float total = 0.0f;
            for (int64_t bi = 0; bi < blocks_per_row; ++bi) {
                total += dot_q4_0_block_avx2(blocks[bi], h + bi * QK4_0);
            }
            return total;
        }
        case WeightDotKind::q8_0: {
            const int64_t blocks_per_row = hidden / QK8_0;
            const block_q8_0* blocks = static_cast<const block_q8_0*>(w_data) + row * blocks_per_row;
            float total = 0.0f;
            for (int64_t bi = 0; bi < blocks_per_row; ++bi) {
                total += dot_q8_0_block_avx2(blocks[bi], h + bi * QK8_0);
            }
            return total;
        }
        case WeightDotKind::q4_k: {
            const int64_t blocks_per_row = hidden / QK_K;
            const block_q4_K* blocks = static_cast<const block_q4_K*>(w_data) + row * blocks_per_row;
            float total = 0.0f;
            for (int64_t bi = 0; bi < blocks_per_row; ++bi) {
                total += dot_q4_k_block_avx2(blocks[bi], h + bi * QK_K);
            }
            return total;
        }
#endif
        default:
            return 0.0f;
    }
}

const float* decode_weight_matrix_f32(
    const ggml_tensor* w,
    int64_t cols,
    int64_t rows,
    std::vector<float>& scratch,
    int threads
) {
    if (w->type == GGML_TYPE_F32) {
        return static_cast<const float*>(w->data);
    }
    scratch.resize(static_cast<size_t>(rows * cols));
    if (w->type == GGML_TYPE_F16) {
        const ggml_fp16_t* src = static_cast<const ggml_fp16_t*>(w->data);
#pragma omp parallel for num_threads(threads) schedule(static) if (rows >= 8)
        for (int64_t r = 0; r < rows; ++r) {
            ops_cpu_f16_to_f32_row(src + r * cols, scratch.data() + r * cols, cols);
        }
        return scratch.data();
    }
    if (w->type == GGML_TYPE_BF16) {
        const ggml_bf16_t* src = static_cast<const ggml_bf16_t*>(w->data);
#pragma omp parallel for num_threads(threads) schedule(static) if (rows >= 8)
        for (int64_t r = 0; r < rows; ++r) {
            ops_cpu_bf16_to_f32_row(src + r * cols, scratch.data() + r * cols, cols);
        }
        return scratch.data();
    }
    const ggml_type_traits* traits = ggml_get_type_traits(w->type);
    if (!traits || !traits->to_float) {
        return nullptr;
    }
    const uint8_t* base = static_cast<const uint8_t*>(w->data);
    const size_t row_bytes = ggml_row_size(w->type, cols);
#pragma omp parallel for num_threads(threads) schedule(static) if (rows >= 8)
    for (int64_t r = 0; r < rows; ++r) {
        traits->to_float(base + static_cast<size_t>(r) * row_bytes, scratch.data() + r * cols, cols);
    }
    return scratch.data();
}

// gates_x[t * G*H + row] = bias_ih[row] + sum_i w_ih[row * in + i] * x[t * in + i]
// Computed as one batched GEMM: gates_x[steps, gate_rows] = x[steps, input_dim] * w_ih[gate_rows, input_dim]^T.
void project_inputs(const float* x, const float* w_ih, const float* b_ih,
                    float* gates_x, int64_t input_dim, int64_t steps, int64_t gate_rows,
                    int threads) {
    ops_matmul_f32_nt(steps, gate_rows, input_dim, x, w_ih, gates_x, threads);
    if (b_ih) {
#pragma omp parallel for num_threads(threads) schedule(static) if (steps >= 4)
        for (int64_t t = 0; t < steps; ++t) {
            float* dst = gates_x + t * gate_rows;
#pragma omp simd
            for (int64_t row = 0; row < gate_rows; ++row) {
                dst[row] += b_ih[row];
            }
        }
    }
}

void update_gate_element(bool lstm, const float* gx, const float* rh, const float* b_hh,
                         int64_t hidden, int64_t j, float* h, float* c, float* out_t) {
    if (lstm) {
        const float rh0 = rh[j] + (b_hh ? b_hh[j] : 0.0f);
        const float rh1 = rh[hidden + j] + (b_hh ? b_hh[hidden + j] : 0.0f);
        const float rh2 = rh[2 * hidden + j] + (b_hh ? b_hh[2 * hidden + j] : 0.0f);
        const float rh3 = rh[3 * hidden + j] + (b_hh ? b_hh[3 * hidden + j] : 0.0f);
        const float i = sigmoidf(gx[j] + rh0);
        const float f = sigmoidf(gx[hidden + j] + rh1);
        const float g = std::tanh(gx[2 * hidden + j] + rh2);
        const float o = sigmoidf(gx[3 * hidden + j] + rh3);
        const float c_new = f * c[j] + i * g;
        const float h_new = o * std::tanh(c_new);
        c[j] = c_new;
        h[j] = h_new;
        out_t[j] = h_new;
    } else {
        const float rh0 = rh[j] + (b_hh ? b_hh[j] : 0.0f);
        const float rh1 = rh[hidden + j] + (b_hh ? b_hh[hidden + j] : 0.0f);
        const float rh2 = rh[2 * hidden + j] + (b_hh ? b_hh[2 * hidden + j] : 0.0f);
        const float r = sigmoidf(gx[j] + rh0);
        const float z = sigmoidf(gx[hidden + j] + rh1);
        const float n = std::tanh(gx[2 * hidden + j] + r * rh2);
        const float h_new = (1.0f - z) * n + z * h[j];
        h[j] = h_new;
        out_t[j] = h_new;
    }
}

bool execute_recurrent(ggml_backend_t backend, ggml_tensor* node, bool lstm) {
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
    const int threads = backend_thread_count(backend);
    float* out = static_cast<float*>(node->data);
    const float* b_hh_d = b_hh ? static_cast<const float*>(b_hh->data) : nullptr;
    const float* h0_d = h0 ? static_cast<const float*>(h0->data) : nullptr;
    const float* c0_d = c0 ? static_cast<const float*>(c0->data) : nullptr;

    std::vector<float> w_ih_scratch;
    const float* w_ih_d = decode_weight_matrix_f32(w_ih, input_dim, gate_rows, w_ih_scratch, threads);
    if (!w_ih_d) {
        return false;
    }

    std::vector<float> gates_x(static_cast<size_t>(total_steps * gate_rows));
    project_inputs(static_cast<const float*>(x->data), w_ih_d,
                   b_ih ? static_cast<const float*>(b_ih->data) : nullptr,
                   gates_x.data(), input_dim, total_steps, gate_rows, threads);

    std::vector<float> h(static_cast<size_t>(batch * hidden), 0.0f);
    std::vector<float> c(lstm ? static_cast<size_t>(batch * hidden) : 0, 0.0f);
    std::vector<float> rh(static_cast<size_t>(batch * gate_rows));
    for (int64_t b = 0; b < batch; ++b) {
        if (h0_d) {
            std::memcpy(h.data() + b * hidden, h0_d + (h0_batched ? b * hidden : 0),
                        static_cast<size_t>(hidden) * sizeof(float));
        }
        if (lstm && c0_d) {
            std::memcpy(c.data() + b * hidden, c0_d + (c0_batched ? b * hidden : 0),
                        static_cast<size_t>(hidden) * sizeof(float));
        }
    }

    // Path A (batch >= 4): one batched BLAS SGEMM per timestep across all sequences.
    if (batch >= 4) {
        std::vector<float> w_hh_scratch;
        const float* w_hh_d = decode_weight_matrix_f32(w_hh, hidden, gate_rows, w_hh_scratch, threads);
        if (!w_hh_d) {
            return false;
        }
        for (int64_t step = 0; step < steps; ++step) {
            const int64_t t = params.reverse ? steps - 1 - step : step;
            ops_matmul_f32_nt(batch, gate_rows, hidden, h.data(), w_hh_d, rh.data(), threads);
#pragma omp parallel for num_threads(threads) schedule(static)
            for (int64_t b = 0; b < batch; ++b) {
                const float* gx = gates_x.data() + (b * steps + t) * gate_rows;
                const float* rh_b = rh.data() + b * gate_rows;
                float* h_b = h.data() + b * hidden;
                float* c_b = lstm ? (c.data() + b * hidden) : nullptr;
                float* out_t = out + (b * steps + t) * hidden;
                for (int64_t j = 0; j < hidden; ++j) {
                    update_gate_element(lstm, gx, rh_b, b_hh_d, hidden, j, h_b, c_b, out_t);
                }
            }
        }
        return true;
    }

    // Path B (batch < 4): direct compressed row dots (no full W_hh decode buffer for F16/BF16/Q4_0/Q8_0/Q4_K)
    // inside a single persistent OpenMP region across all timesteps.
    std::vector<float> w_hh_scratch;
    const WeightDotKind dot_kind = select_weight_dot_kind(w_hh->type, hidden);
    const void* w_hh_ptr = w_hh->data;
    if (dot_kind == WeightDotKind::decoded_f32) {
        w_hh_ptr = decode_weight_matrix_f32(w_hh, hidden, gate_rows, w_hh_scratch, threads);
        if (!w_hh_ptr) {
            return false;
        }
    }
#if defined(__AVX2__) || defined(_M_AVX2)
    const bool use_f32_x4 = (dot_kind == WeightDotKind::f32 || dot_kind == WeightDotKind::decoded_f32);
#else
    const bool use_f32_x4 = false;
#endif

#pragma omp parallel num_threads(threads)
    {
        for (int64_t step = 0; step < steps; ++step) {
            const int64_t t = params.reverse ? steps - 1 - step : step;
            for (int64_t b = 0; b < batch; ++b) {
                const float* h_b = h.data() + b * hidden;
                float* rh_b = rh.data() + b * gate_rows;
#if defined(__AVX2__) || defined(_M_AVX2)
                if (use_f32_x4) {
                    const float* w_f32 = static_cast<const float*>(w_hh_ptr);
                    const int64_t n4 = gate_rows / 4;
#pragma omp for schedule(static) nowait
                    for (int64_t r4 = 0; r4 < n4; ++r4) {
                        const int64_t row = r4 * 4;
                        float d0 = 0.0f;
                        float d1 = 0.0f;
                        float d2 = 0.0f;
                        float d3 = 0.0f;
                        dot_f32_x4_avx2(hidden, h_b,
                                        w_f32 + row * hidden,
                                        w_f32 + (row + 1) * hidden,
                                        w_f32 + (row + 2) * hidden,
                                        w_f32 + (row + 3) * hidden,
                                        d0, d1, d2, d3);
                        rh_b[row] = (b_hh_d ? b_hh_d[row] : 0.0f) + d0;
                        rh_b[row + 1] = (b_hh_d ? b_hh_d[row + 1] : 0.0f) + d1;
                        rh_b[row + 2] = (b_hh_d ? b_hh_d[row + 2] : 0.0f) + d2;
                        rh_b[row + 3] = (b_hh_d ? b_hh_d[row + 3] : 0.0f) + d3;
                    }
#pragma omp for schedule(static) nowait
                    for (int64_t row = n4 * 4; row < gate_rows; ++row) {
                        const float dot = ops_vec_dot_f32(static_cast<int>(hidden),
                                                          w_f32 + row * hidden, h_b);
                        rh_b[row] = (b_hh_d ? b_hh_d[row] : 0.0f) + dot;
                    }
                } else
#endif
                {
                    (void)use_f32_x4;
#pragma omp for schedule(static) nowait
                    for (int64_t row = 0; row < gate_rows; ++row) {
                        const float dot = dot_w_hh_row(dot_kind, w_hh_ptr, row, h_b, hidden);
                        rh_b[row] = (b_hh_d ? b_hh_d[row] : 0.0f) + dot;
                    }
                }
            }
#pragma omp barrier
            for (int64_t b = 0; b < batch; ++b) {
                const float* gx = gates_x.data() + (b * steps + t) * gate_rows;
                const float* rh_b = rh.data() + b * gate_rows;
                float* h_b = h.data() + b * hidden;
                float* c_b = lstm ? (c.data() + b * hidden) : nullptr;
                float* out_t = out + (b * steps + t) * hidden;
#pragma omp for schedule(static) nowait
                for (int64_t j = 0; j < hidden; ++j) {
                    update_gate_element(lstm, gx, rh_b, nullptr, hidden, j, h_b, c_b, out_t);
                }
            }
#pragma omp barrier
        }
    }
    return true;
}

} // namespace

bool ops_cpu_op_gru(ggml_backend_t backend, ggml_tensor* node) {
    return execute_recurrent(backend, node, false);
}

bool ops_cpu_op_lstm(ggml_backend_t backend, ggml_tensor* node) {
    return execute_recurrent(backend, node, true);
}

} // namespace ggml_ops_ext::cpu
