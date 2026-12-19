// Tests for GGML_OP_OPS_VIRT_GRU / LSTM against a naive host recurrence with
// torch.nn.GRU / torch.nn.LSTM semantics. Suite selection keeps reruns
// scoped to the edited op:
//   test_recurrent          both
//   test_recurrent gru      GRU only
//   test_recurrent lstm     LSTM only
#include "harness/backend_fixture.h"
#include "ops/ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int64_t kInput = 24;
constexpr int64_t kHidden = 48;
constexpr int64_t kSteps = 32;

bool check_error(const std::string& label, const std::vector<float>& actual,
                 const std::vector<float>& expected, float tolerance) {
    float maximum = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        maximum = std::max(maximum, std::abs(actual[i] - expected[i]));
    }
    const bool passed = maximum <= tolerance;
    std::cout << label << " error=" << maximum << (passed ? " PASSED\n" : " FAILED\n");
    return passed;
}

bool skip_unsupported(const std::string& backend_name, const char* op_name) {
    const bool is_cpu = backend_name.rfind("CPU", 0) == 0;
    std::cout << backend_name << " " << op_name
              << (is_cpu ? " FAILED (missing CPU kernel)\n" : " SKIPPED (no kernel)\n");
    return !is_cpu;
}

std::vector<float> pattern(size_t count, float step, float scale) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = scale * std::sin(float(i) * step + 0.3f);
    }
    return values;
}

float sigmoidf(float value) { return 1.0f / (1.0f + std::exp(-value)); }

// row-major matvec matching the contract weight layout: out[row] =
// bias[row] + sum_i w[row * in + i] * v[i].
void matvec(const float* w, const float* bias, const float* v, float* out,
            int64_t rows, int64_t in) {
    for (int64_t row = 0; row < rows; ++row) {
        float sum = bias ? bias[row] : 0.0f;
        for (int64_t i = 0; i < in; ++i) sum += w[row * in + i] * v[i];
        out[row] = sum;
    }
}

struct Weights {
    std::vector<float> w_ih, w_hh, b_ih, b_hh, h0, c0;
    Weights(int gates, uint32_t salt) {
        // Small magnitudes keep gate activations away from saturation so
        // implementation differences show up in the error metric.
        w_ih = pattern(static_cast<size_t>(gates * kHidden * kInput), 0.013f + salt * 1e-4f, 0.25f);
        w_hh = pattern(static_cast<size_t>(gates * kHidden * kHidden), 0.017f + salt * 1e-4f, 0.25f);
        b_ih = pattern(static_cast<size_t>(gates * kHidden), 0.11f, 0.1f);
        b_hh = pattern(static_cast<size_t>(gates * kHidden), 0.13f, 0.1f);
        h0 = pattern(static_cast<size_t>(kHidden), 0.21f, 0.5f);
        c0 = pattern(static_cast<size_t>(kHidden), 0.27f, 0.5f);
    }
};

std::vector<float> reference_gru(const std::vector<float>& x, const Weights& w,
                                 bool with_bias, bool with_state, bool reverse,
                                 int64_t batch = 1, bool batched_state = false) {
    std::vector<float> out(static_cast<size_t>(kHidden * kSteps * batch));
    std::vector<float> h(static_cast<size_t>(kHidden), 0.0f);
    std::vector<float> gx(static_cast<size_t>(3 * kHidden)), rh(gx.size());
    for (int64_t b = 0; b < batch; ++b) {
        if (with_state) {
            const float* src = w.h0.data() + (batched_state ? b * kHidden : 0);
            std::copy_n(src, kHidden, h.begin());
        } else {
            std::fill(h.begin(), h.end(), 0.0f);
        }
        for (int64_t step = 0; step < kSteps; ++step) {
            const int64_t t = reverse ? kSteps - 1 - step : step;
            matvec(w.w_ih.data(), with_bias ? w.b_ih.data() : nullptr,
                   x.data() + (b * kSteps + t) * kInput, gx.data(), 3 * kHidden, kInput);
            matvec(w.w_hh.data(), with_bias ? w.b_hh.data() : nullptr,
                   h.data(), rh.data(), 3 * kHidden, kHidden);
            for (int64_t j = 0; j < kHidden; ++j) {
                const float r = sigmoidf(gx[j] + rh[j]);
                const float z = sigmoidf(gx[kHidden + j] + rh[kHidden + j]);
                const float n = std::tanh(gx[2 * kHidden + j] + r * rh[2 * kHidden + j]);
                h[j] = (1.0f - z) * n + z * h[j];
                out[(b * kSteps + t) * kHidden + j] = h[j];
            }
        }
    }
    return out;
}

std::vector<float> reference_lstm(const std::vector<float>& x, const Weights& w,
                                  bool with_bias, bool with_state, bool reverse,
                                  int64_t batch = 1, bool batched_state = false) {
    std::vector<float> out(static_cast<size_t>(kHidden * kSteps * batch));
    std::vector<float> h(static_cast<size_t>(kHidden), 0.0f);
    std::vector<float> c(static_cast<size_t>(kHidden), 0.0f);
    std::vector<float> gx(static_cast<size_t>(4 * kHidden)), rh(gx.size());
    for (int64_t b = 0; b < batch; ++b) {
        if (with_state) {
            const float* src_h = w.h0.data() + (batched_state ? b * kHidden : 0);
            const float* src_c = w.c0.data() + (batched_state ? b * kHidden : 0);
            std::copy_n(src_h, kHidden, h.begin());
            std::copy_n(src_c, kHidden, c.begin());
        } else {
            std::fill(h.begin(), h.end(), 0.0f);
            std::fill(c.begin(), c.end(), 0.0f);
        }
        for (int64_t step = 0; step < kSteps; ++step) {
            const int64_t t = reverse ? kSteps - 1 - step : step;
            matvec(w.w_ih.data(), with_bias ? w.b_ih.data() : nullptr,
                   x.data() + (b * kSteps + t) * kInput, gx.data(), 4 * kHidden, kInput);
            matvec(w.w_hh.data(), with_bias ? w.b_hh.data() : nullptr,
                   h.data(), rh.data(), 4 * kHidden, kHidden);
            for (int64_t j = 0; j < kHidden; ++j) {
                const float i = sigmoidf(gx[j] + rh[j]);
                const float f = sigmoidf(gx[kHidden + j] + rh[kHidden + j]);
                const float g = std::tanh(gx[2 * kHidden + j] + rh[2 * kHidden + j]);
                const float o = sigmoidf(gx[3 * kHidden + j] + rh[3 * kHidden + j]);
                c[j] = f * c[j] + i * g;
                h[j] = o * std::tanh(c[j]);
                out[(b * kSteps + t) * kHidden + j] = h[j];
            }
        }
    }
    return out;
}

bool run_case(ggml_backend_t backend, const std::string& name, bool lstm,
              bool with_bias, bool with_state, bool reverse,
              int64_t batch = 1, bool batched_state = false) {
    const int gates = lstm ? 4 : 3;
    Weights weights(gates, lstm ? 7 : 3);
    if (batched_state && batch > 1) {
        weights.h0 = pattern(static_cast<size_t>(kHidden * batch), 0.21f, 0.5f);
        weights.c0 = pattern(static_cast<size_t>(kHidden * batch), 0.27f, 0.5f);
    }
    const auto x_data = pattern(static_cast<size_t>(kInput * kSteps * batch), 0.071f, 1.0f);

    ggml_context* ctx = ggml_init({8 * 1024 * 1024, nullptr, true});
    ggml_tensor* x = batch > 1
        ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kInput, kSteps, batch)
        : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kInput, kSteps);
    ggml_tensor* w_ih = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kInput, gates * kHidden);
    ggml_tensor* w_hh = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, gates * kHidden);
    ggml_tensor* b_ih = with_bias
        ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, gates * kHidden) : nullptr;
    ggml_tensor* b_hh = with_bias
        ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, gates * kHidden) : nullptr;
    ggml_tensor* h0 = (with_state && with_bias)
        ? (batched_state && batch > 1
               ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, batch)
               : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kHidden))
        : nullptr;
    ggml_tensor* c0 = (lstm && with_state && with_bias)
        ? (batched_state && batch > 1
               ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, batch)
               : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kHidden))
        : nullptr;
    ggml_tensor* out = lstm
        ? ggml_ops_lstm(ctx, x, w_ih, w_hh, b_ih, b_hh, h0, c0, reverse, backend)
        : ggml_ops_gru(ctx, x, w_ih, w_hh, b_ih, b_hh, h0, reverse, backend);
    const char* op_name = lstm ? "LSTM" : "GRU";
    if (!out) { ggml_free(ctx); return skip_unsupported(name, op_name); }

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(x, x_data.data(), 0, x_data.size() * sizeof(float));
    ggml_backend_tensor_set(w_ih, weights.w_ih.data(), 0, weights.w_ih.size() * sizeof(float));
    ggml_backend_tensor_set(w_hh, weights.w_hh.data(), 0, weights.w_hh.size() * sizeof(float));
    if (b_ih) ggml_backend_tensor_set(b_ih, weights.b_ih.data(), 0, weights.b_ih.size() * sizeof(float));
    if (b_hh) ggml_backend_tensor_set(b_hh, weights.b_hh.data(), 0, weights.b_hh.size() * sizeof(float));
    if (h0) ggml_backend_tensor_set(h0, weights.h0.data(), 0, weights.h0.size() * sizeof(float));
    if (c0) ggml_backend_tensor_set(c0, weights.c0.data(), 0, weights.c0.size() * sizeof(float));
    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    bool passed = ggml_ops_ext::ops_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;

    std::vector<float> actual(static_cast<size_t>(kHidden * kSteps * batch));
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * sizeof(float));
    const auto expected = lstm
        ? reference_lstm(x_data, weights, with_bias, with_state && with_bias, reverse, batch, batched_state)
        : reference_gru(x_data, weights, with_bias, with_state && with_bias, reverse, batch, batched_state);

    std::string label = name + " " + op_name + " B=" + std::to_string(batch);
    if (with_bias) label += " +bias";
    if (with_state && with_bias) label += batched_state ? " +state[H,B]" : " +state[H]";
    if (reverse) label += " reverse";
    passed &= check_error(label, actual, expected, 2e-4f);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return passed;
}

std::vector<float> reference_gru_dims(const std::vector<float>& x,
                                       const std::vector<float>& w_ih,
                                       const std::vector<float>& w_hh,
                                       const std::vector<float>& b_ih,
                                       const std::vector<float>& b_hh,
                                       const std::vector<float>& h0,
                                       int64_t input_dim, int64_t hidden, int64_t steps,
                                       bool with_bias, bool with_state, bool reverse,
                                       int64_t batch, bool batched_state) {
    std::vector<float> out(static_cast<size_t>(hidden * steps * batch));
    std::vector<float> h(static_cast<size_t>(hidden), 0.0f);
    std::vector<float> gx(static_cast<size_t>(3 * hidden)), rh(gx.size());
    for (int64_t b = 0; b < batch; ++b) {
        if (with_state) {
            const float* src = h0.data() + (batched_state ? b * hidden : 0);
            std::copy_n(src, hidden, h.begin());
        } else {
            std::fill(h.begin(), h.end(), 0.0f);
        }
        for (int64_t step = 0; step < steps; ++step) {
            const int64_t t = reverse ? steps - 1 - step : step;
            matvec(w_ih.data(), with_bias ? b_ih.data() : nullptr,
                   x.data() + (b * steps + t) * input_dim, gx.data(), 3 * hidden, input_dim);
            matvec(w_hh.data(), with_bias ? b_hh.data() : nullptr,
                   h.data(), rh.data(), 3 * hidden, hidden);
            for (int64_t j = 0; j < hidden; ++j) {
                const float r = sigmoidf(gx[j] + rh[j]);
                const float z = sigmoidf(gx[hidden + j] + rh[hidden + j]);
                const float n = std::tanh(gx[2 * hidden + j] + r * rh[2 * hidden + j]);
                h[j] = (1.0f - z) * n + z * h[j];
                out[(b * steps + t) * hidden + j] = h[j];
            }
        }
    }
    return out;
}

std::vector<float> reference_lstm_dims(const std::vector<float>& x,
                                        const std::vector<float>& w_ih,
                                        const std::vector<float>& w_hh,
                                        const std::vector<float>& b_ih,
                                        const std::vector<float>& b_hh,
                                        const std::vector<float>& h0,
                                        const std::vector<float>& c0,
                                        int64_t input_dim, int64_t hidden, int64_t steps,
                                        bool with_bias, bool with_state, bool reverse,
                                        int64_t batch, bool batched_state) {
    std::vector<float> out(static_cast<size_t>(hidden * steps * batch));
    std::vector<float> h(static_cast<size_t>(hidden), 0.0f);
    std::vector<float> c(static_cast<size_t>(hidden), 0.0f);
    std::vector<float> gx(static_cast<size_t>(4 * hidden)), rh(gx.size());
    for (int64_t b = 0; b < batch; ++b) {
        if (with_state) {
            const float* src_h = h0.data() + (batched_state ? b * hidden : 0);
            const float* src_c = c0.data() + (batched_state ? b * hidden : 0);
            std::copy_n(src_h, hidden, h.begin());
            std::copy_n(src_c, hidden, c.begin());
        } else {
            std::fill(h.begin(), h.end(), 0.0f);
            std::fill(c.begin(), c.end(), 0.0f);
        }
        for (int64_t step = 0; step < steps; ++step) {
            const int64_t t = reverse ? steps - 1 - step : step;
            matvec(w_ih.data(), with_bias ? b_ih.data() : nullptr,
                   x.data() + (b * steps + t) * input_dim, gx.data(), 4 * hidden, input_dim);
            matvec(w_hh.data(), with_bias ? b_hh.data() : nullptr,
                   h.data(), rh.data(), 4 * hidden, hidden);
            for (int64_t j = 0; j < hidden; ++j) {
                const float i = sigmoidf(gx[j] + rh[j]);
                const float f = sigmoidf(gx[hidden + j] + rh[hidden + j]);
                const float g = std::tanh(gx[2 * hidden + j] + rh[2 * hidden + j]);
                const float o = sigmoidf(gx[3 * hidden + j] + rh[3 * hidden + j]);
                c[j] = f * c[j] + i * g;
                h[j] = o * std::tanh(c[j]);
                out[(b * steps + t) * hidden + j] = h[j];
            }
        }
    }
    return out;
}

bool encode_and_decode_weight(ggml_type type, const std::vector<float>& src,
                              int64_t rows, int64_t cols,
                              std::vector<uint8_t>& raw_bytes,
                              std::vector<float>& decoded) {
    decoded.resize(src.size());
    if (type == GGML_TYPE_F32) {
        raw_bytes.resize(src.size() * sizeof(float));
        std::memcpy(raw_bytes.data(), src.data(), raw_bytes.size());
        decoded = src;
        return true;
    }
    if (type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> fp16(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            fp16[i] = ggml_fp32_to_fp16(src[i]);
            decoded[i] = ggml_fp16_to_fp32(fp16[i]);
        }
        raw_bytes.resize(fp16.size() * sizeof(ggml_fp16_t));
        std::memcpy(raw_bytes.data(), fp16.data(), raw_bytes.size());
        return true;
    }
    if (type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> bf16(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            bf16[i] = ggml_fp32_to_bf16(src[i]);
            decoded[i] = ggml_bf16_to_fp32(bf16[i]);
        }
        raw_bytes.resize(bf16.size() * sizeof(ggml_bf16_t));
        std::memcpy(raw_bytes.data(), bf16.data(), raw_bytes.size());
        return true;
    }
    const size_t row_bytes = ggml_row_size(type, cols);
    raw_bytes.resize(row_bytes * static_cast<size_t>(rows));
    const size_t written = ggml_quantize_chunk(type, src.data(), raw_bytes.data(), 0, rows, cols, nullptr);
    if (written != raw_bytes.size()) {
        return false;
    }
    const ggml_type_traits* traits = ggml_get_type_traits(type);
    if (!traits || !traits->to_float) {
        return false;
    }
    for (int64_t r = 0; r < rows; ++r) {
        traits->to_float(raw_bytes.data() + static_cast<size_t>(r) * row_bytes,
                         decoded.data() + r * cols, cols);
    }
    return true;
}

bool run_typed_case(ggml_backend_t backend, const std::string& name, bool lstm,
                    ggml_type w_ih_type, ggml_type w_hh_type,
                    int64_t input_dim, int64_t hidden, int64_t steps,
                    int64_t batch, bool reverse) {
    const int gates = lstm ? 4 : 3;
    const int64_t gate_rows = gates * hidden;
    const std::vector<float> w_ih_src = pattern(static_cast<size_t>(gate_rows * input_dim), 0.013f, 0.2f);
    const std::vector<float> w_hh_src = pattern(static_cast<size_t>(gate_rows * hidden), 0.017f, 0.2f);
    const std::vector<float> b_ih = pattern(static_cast<size_t>(gate_rows), 0.11f, 0.1f);
    const std::vector<float> b_hh = pattern(static_cast<size_t>(gate_rows), 0.13f, 0.1f);
    const std::vector<float> h0 = pattern(static_cast<size_t>(hidden * batch), 0.21f, 0.4f);
    const std::vector<float> c0 = pattern(static_cast<size_t>(hidden * batch), 0.27f, 0.4f);
    const std::vector<float> x_data = pattern(static_cast<size_t>(input_dim * steps * batch), 0.071f, 0.8f);

    std::vector<uint8_t> w_ih_bytes;
    std::vector<uint8_t> w_hh_bytes;
    std::vector<float> w_ih_ref;
    std::vector<float> w_hh_ref;
    if (!encode_and_decode_weight(w_ih_type, w_ih_src, gate_rows, input_dim, w_ih_bytes, w_ih_ref) ||
        !encode_and_decode_weight(w_hh_type, w_hh_src, gate_rows, hidden, w_hh_bytes, w_hh_ref)) {
        std::cout << name << " failed to encode recurrent weights\n";
        return false;
    }

    ggml_context* ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    ggml_tensor* x = batch > 1
        ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input_dim, steps, batch)
        : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_dim, steps);
    ggml_tensor* w_ih = ggml_new_tensor_2d(ctx, w_ih_type, input_dim, gate_rows);
    ggml_tensor* w_hh = ggml_new_tensor_2d(ctx, w_hh_type, hidden, gate_rows);
    ggml_tensor* b_ih_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, gate_rows);
    ggml_tensor* b_hh_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, gate_rows);
    ggml_tensor* h0_t = batch > 1
        ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, batch)
        : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
    ggml_tensor* c0_t = lstm
        ? (batch > 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, batch)
                     : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden))
        : nullptr;
    ggml_tensor* out = lstm
        ? ggml_ops_lstm(ctx, x, w_ih, w_hh, b_ih_t, b_hh_t, h0_t, c0_t, reverse, backend)
        : ggml_ops_gru(ctx, x, w_ih, w_hh, b_ih_t, b_hh_t, h0_t, reverse, backend);
    const char* op_name = lstm ? "LSTM" : "GRU";
    if (!out) {
        ggml_free(ctx);
        return skip_unsupported(name, op_name);
    }

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(x, x_data.data(), 0, x_data.size() * sizeof(float));
    ggml_backend_tensor_set(w_ih, w_ih_bytes.data(), 0, w_ih_bytes.size());
    ggml_backend_tensor_set(w_hh, w_hh_bytes.data(), 0, w_hh_bytes.size());
    ggml_backend_tensor_set(b_ih_t, b_ih.data(), 0, b_ih.size() * sizeof(float));
    ggml_backend_tensor_set(b_hh_t, b_hh.data(), 0, b_hh.size() * sizeof(float));
    ggml_backend_tensor_set(h0_t, h0.data(), 0, h0.size() * sizeof(float));
    if (c0_t) ggml_backend_tensor_set(c0_t, c0.data(), 0, c0.size() * sizeof(float));
    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    bool passed = ggml_ops_ext::ops_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;

    std::vector<float> actual(static_cast<size_t>(hidden * steps * batch));
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * sizeof(float));
    const std::vector<float> expected = lstm
        ? reference_lstm_dims(x_data, w_ih_ref, w_hh_ref, b_ih, b_hh, h0, c0,
                              input_dim, hidden, steps, true, true, reverse, batch, batch > 1)
        : reference_gru_dims(x_data, w_ih_ref, w_hh_ref, b_ih, b_hh, h0,
                             input_dim, hidden, steps, true, true, reverse, batch, batch > 1);

    std::string label = name + " " + op_name + " w_ih=" + ggml_type_name(w_ih_type) +
                        " w_hh=" + ggml_type_name(w_hh_type) +
                        " H=" + std::to_string(hidden) + (reverse ? " reverse" : "");
    passed &= check_error(label, actual, expected, 4e-3f);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return passed;
}

} // namespace

int main(int argc, char** argv) {
    const std::string suite = argc > 1 ? argv[1] : "all";
    testing::init_ops_backends();
    testing::OpsHookGuard hook_guard;
    bool passed = true;
    for (size_t index = 0; index < ggml_backend_dev_count(); ++index) {
        ggml_backend_dev_t device = ggml_backend_dev_get(index);
        const std::string name = ggml_backend_dev_name(device);
        if (name.rfind("CPU", 0) && name.rfind("CUDA", 0) && name.rfind("SYCL", 0)) continue;
        ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
        if (!backend) continue;
        if (suite == "all" || suite == "gru") {
            passed &= run_case(backend, name, false, true, true, false);
            passed &= run_case(backend, name, false, true, false, true);
            passed &= run_case(backend, name, false, false, false, false);
            passed &= run_case(backend, name, false, true, true, false, 3, false);
            passed &= run_case(backend, name, false, true, true, true, 3, true);
            passed &= run_typed_case(backend, name, false, GGML_TYPE_F16, GGML_TYPE_F16, 64, 64, 16, 2, false);
            passed &= run_typed_case(backend, name, false, GGML_TYPE_BF16, GGML_TYPE_BF16, 64, 64, 16, 2, true);
            passed &= run_typed_case(backend, name, false, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 64, 64, 16, 2, false);
            passed &= run_typed_case(backend, name, false, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 64, 64, 16, 2, true);
            passed &= run_typed_case(backend, name, false, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, 64, 64, 16, 2, false);
            passed &= run_typed_case(backend, name, false, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, 256, 256, 8, 1, false);
            passed &= run_typed_case(backend, name, false, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, 256, 256, 8, 1, true);
            passed &= run_typed_case(backend, name, false, GGML_TYPE_F32, GGML_TYPE_F32, 64, 1280, 4, 1, false);
            passed &= run_typed_case(backend, name, false, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 64, 1280, 4, 1, false);
        }
        if (suite == "all" || suite == "lstm") {
            passed &= run_case(backend, name, true, true, true, false);
            passed &= run_case(backend, name, true, true, false, true);
            passed &= run_case(backend, name, true, false, false, false);
            passed &= run_case(backend, name, true, true, true, false, 3, false);
            passed &= run_case(backend, name, true, true, true, true, 3, true);
            passed &= run_typed_case(backend, name, true, GGML_TYPE_F16, GGML_TYPE_F16, 64, 64, 16, 2, false);
            passed &= run_typed_case(backend, name, true, GGML_TYPE_BF16, GGML_TYPE_BF16, 64, 64, 16, 2, true);
            passed &= run_typed_case(backend, name, true, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 64, 64, 16, 2, false);
            passed &= run_typed_case(backend, name, true, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 64, 64, 16, 2, true);
            passed &= run_typed_case(backend, name, true, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, 64, 64, 16, 2, false);
            passed &= run_typed_case(backend, name, true, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, 256, 256, 8, 1, false);
            passed &= run_typed_case(backend, name, true, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, 256, 256, 8, 1, true);
            passed &= run_typed_case(backend, name, true, GGML_TYPE_F32, GGML_TYPE_F32, 64, 1280, 4, 1, false);
            passed &= run_typed_case(backend, name, true, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 64, 1280, 4, 1, false);
        }
        ggml_backend_free(backend);
    }
    return passed ? 0 : 1;
}
