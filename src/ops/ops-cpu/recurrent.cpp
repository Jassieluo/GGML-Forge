#include "ops/cpu.h"
#include "ops/ops.h"
#include "f16_convert.h"
#include "matmul_f32.h"
#include "ops_cpu_common.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ggml_ops_ext::cpu {
namespace {

inline float sigmoidf(float value) {
    return 1.0f / (1.0f + std::exp(-value));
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
// The whole-sequence input projection is embarrassingly parallel; only the
// recurrence below is sequential.
void project_inputs(const float* x, const float* w_ih, const float* b_ih,
                    float* gates_x, int64_t input_dim, int64_t steps, int64_t gate_rows,
                    int threads) {
    const int n_in = static_cast<int>(input_dim);
#pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
    for (int64_t t = 0; t < steps; ++t) {
        for (int64_t row = 0; row < gate_rows; ++row) {
            const float* x_t = x + t * input_dim;
            const float* w_row = w_ih + row * input_dim;
            const float bias = b_ih ? b_ih[row] : 0.0f;
            gates_x[t * gate_rows + row] = bias + ops_vec_dot_f32(n_in, w_row, x_t);
        }
    }
}

// rh[row] = bias_hh[row] + sum_j w_hh[row * hidden + j] * h[j]
void project_hidden(const float* h, const float* w_hh, const float* b_hh, float* rh,
                    int64_t hidden, int64_t gate_rows, int threads) {
    const int n_hidden = static_cast<int>(hidden);
    if (threads > 1) {
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int64_t row = 0; row < gate_rows; ++row) {
            const float* w_row = w_hh + row * hidden;
            const float bias = b_hh ? b_hh[row] : 0.0f;
            rh[row] = bias + ops_vec_dot_f32(n_hidden, w_row, h);
        }
    } else {
        for (int64_t row = 0; row < gate_rows; ++row) {
            const float* w_row = w_hh + row * hidden;
            const float bias = b_hh ? b_hh[row] : 0.0f;
            rh[row] = bias + ops_vec_dot_f32(n_hidden, w_row, h);
        }
    }
}

} // namespace

bool ops_cpu_op_gru(ggml_backend_t backend, ggml_tensor* node) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* w_ih = node->src[1];
    const ggml_tensor* w_hh = node->src[2];
    const ggml_tensor* b_ih = node->src[3];
    const ggml_tensor* b_hh = node->src[4];
    const ggml_tensor* h0 = node->src[5];
    ops_recurrent_params params;
    std::memcpy(&params, node->op_params, sizeof(params));

    const int64_t input_dim = x->ne[0];
    const int64_t steps = x->ne[1];
    const int64_t batch = x->ne[2];
    const int64_t total_steps = steps * batch;
    const int64_t hidden = w_hh->ne[0];
    const int64_t gate_rows = 3 * hidden;
    const bool h0_batched = h0 && h0->ne[1] > 1;
    const int threads = backend_thread_count(backend);
    float* out = static_cast<float*>(node->data);
    std::vector<float> w_ih_scratch;
    std::vector<float> w_hh_scratch;
    const float* w_ih_d = decode_weight_matrix_f32(w_ih, input_dim, gate_rows, w_ih_scratch, threads);
    const float* w_hh_d = decode_weight_matrix_f32(w_hh, hidden, gate_rows, w_hh_scratch, threads);
    if (!w_ih_d || !w_hh_d) {
        return false;
    }
    const float* b_hh_d = b_hh ? static_cast<const float*>(b_hh->data) : nullptr;
    const float* h0_d = h0 ? static_cast<const float*>(h0->data) : nullptr;

    std::vector<float> gates_x(static_cast<size_t>(total_steps * gate_rows));
    project_inputs(static_cast<const float*>(x->data), w_ih_d,
                   b_ih ? static_cast<const float*>(b_ih->data) : nullptr,
                   gates_x.data(), input_dim, total_steps, gate_rows, threads);

    const int inner_threads = batch > 1 ? 1 : threads;
#pragma omp parallel for num_threads(threads) schedule(static) if (batch > 1)
    for (int64_t b = 0; b < batch; ++b) {
        std::vector<float> h(static_cast<size_t>(hidden), 0.0f);
        if (h0_d) {
            std::memcpy(h.data(), h0_d + (h0_batched ? b * hidden : 0),
                        static_cast<size_t>(hidden) * sizeof(float));
        }
        std::vector<float> rh(static_cast<size_t>(gate_rows));
        const float* gx_seq = gates_x.data() + b * steps * gate_rows;
        float* out_seq = out + b * steps * hidden;

        for (int64_t step = 0; step < steps; ++step) {
            const int64_t t = params.reverse ? steps - 1 - step : step;
            project_hidden(h.data(), w_hh_d, b_hh_d, rh.data(), hidden, gate_rows, inner_threads);
            const float* gx = gx_seq + t * gate_rows;
            float* out_t = out_seq + t * hidden;
            for (int64_t j = 0; j < hidden; ++j) {
                const float r = sigmoidf(gx[j] + rh[j]);
                const float z = sigmoidf(gx[hidden + j] + rh[hidden + j]);
                const float n = std::tanh(gx[2 * hidden + j] + r * rh[2 * hidden + j]);
                h[j] = (1.0f - z) * n + z * h[j];
                out_t[j] = h[j];
            }
        }
    }
    return true;
}

bool ops_cpu_op_lstm(ggml_backend_t backend, ggml_tensor* node) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* w_ih = node->src[1];
    const ggml_tensor* w_hh = node->src[2];
    const ggml_tensor* b_ih = node->src[3];
    const ggml_tensor* b_hh = node->src[4];
    const ggml_tensor* h0 = node->src[5];
    const ggml_tensor* c0 = node->src[6];
    ops_recurrent_params params;
    std::memcpy(&params, node->op_params, sizeof(params));

    const int64_t input_dim = x->ne[0];
    const int64_t steps = x->ne[1];
    const int64_t batch = x->ne[2];
    const int64_t total_steps = steps * batch;
    const int64_t hidden = w_hh->ne[0];
    const int64_t gate_rows = 4 * hidden;
    const bool h0_batched = h0 && h0->ne[1] > 1;
    const bool c0_batched = c0 && c0->ne[1] > 1;
    const int threads = backend_thread_count(backend);
    float* out = static_cast<float*>(node->data);
    std::vector<float> w_ih_scratch;
    std::vector<float> w_hh_scratch;
    const float* w_ih_d = decode_weight_matrix_f32(w_ih, input_dim, gate_rows, w_ih_scratch, threads);
    const float* w_hh_d = decode_weight_matrix_f32(w_hh, hidden, gate_rows, w_hh_scratch, threads);
    if (!w_ih_d || !w_hh_d) {
        return false;
    }
    const float* b_hh_d = b_hh ? static_cast<const float*>(b_hh->data) : nullptr;
    const float* h0_d = h0 ? static_cast<const float*>(h0->data) : nullptr;
    const float* c0_d = c0 ? static_cast<const float*>(c0->data) : nullptr;

    std::vector<float> gates_x(static_cast<size_t>(total_steps * gate_rows));
    project_inputs(static_cast<const float*>(x->data), w_ih_d,
                   b_ih ? static_cast<const float*>(b_ih->data) : nullptr,
                   gates_x.data(), input_dim, total_steps, gate_rows, threads);

    const int inner_threads = batch > 1 ? 1 : threads;
#pragma omp parallel for num_threads(threads) schedule(static) if (batch > 1)
    for (int64_t b = 0; b < batch; ++b) {
        std::vector<float> h(static_cast<size_t>(hidden), 0.0f);
        std::vector<float> c(static_cast<size_t>(hidden), 0.0f);
        if (h0_d) {
            std::memcpy(h.data(), h0_d + (h0_batched ? b * hidden : 0),
                        static_cast<size_t>(hidden) * sizeof(float));
        }
        if (c0_d) {
            std::memcpy(c.data(), c0_d + (c0_batched ? b * hidden : 0),
                        static_cast<size_t>(hidden) * sizeof(float));
        }
        std::vector<float> rh(static_cast<size_t>(gate_rows));
        const float* gx_seq = gates_x.data() + b * steps * gate_rows;
        float* out_seq = out + b * steps * hidden;

        for (int64_t step = 0; step < steps; ++step) {
            const int64_t t = params.reverse ? steps - 1 - step : step;
            project_hidden(h.data(), w_hh_d, b_hh_d, rh.data(), hidden, gate_rows, inner_threads);
            const float* gx = gx_seq + t * gate_rows;
            float* out_t = out_seq + t * hidden;
            for (int64_t j = 0; j < hidden; ++j) {
                const float i = sigmoidf(gx[j] + rh[j]);
                const float f = sigmoidf(gx[hidden + j] + rh[hidden + j]);
                const float g = std::tanh(gx[2 * hidden + j] + rh[2 * hidden + j]);
                const float o = sigmoidf(gx[3 * hidden + j] + rh[3 * hidden + j]);
                c[j] = f * c[j] + i * g;
                h[j] = o * std::tanh(c[j]);
                out_t[j] = h[j];
            }
        }
    }
    return true;
}

} // namespace ggml_ops_ext::cpu
