#include "harness/backend_fixture.h"
#include "ops/ops.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct GraphCase {
    ggml_context* context = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_cgraph* graph = nullptr;
    ggml_tensor* output = nullptr;

    GraphCase() = default;
    GraphCase(const GraphCase&) = delete;
    GraphCase& operator=(const GraphCase&) = delete;
    GraphCase(GraphCase&& other) noexcept
        : context(std::exchange(other.context, nullptr)),
          buffer(std::exchange(other.buffer, nullptr)),
          graph(std::exchange(other.graph, nullptr)),
          output(std::exchange(other.output, nullptr)) {}

    ~GraphCase() {
        if (buffer) ggml_backend_buffer_free(buffer);
        if (context) ggml_free(context);
    }
};

std::vector<float> make_wave(size_t count, float freq, float scale = 0.25f) {
    std::vector<float> data(count);
    for (size_t i = 0; i < count; ++i) {
        data[i] = scale * std::sin(static_cast<float>(i) * freq + 0.17f);
    }
    return data;
}

void set_tensor_values(ggml_tensor* tensor, const std::vector<float>& values) {
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(float));
        return;
    }
    if (ggml_is_quantized(tensor->type)) {
        const int64_t row_size = tensor->ne[0];
        const int64_t rows = ggml_nelements(tensor) / row_size;
        std::vector<uint8_t> packed(ggml_row_size(tensor->type, row_size) * static_cast<size_t>(rows));
        const size_t written = ggml_quantize_chunk(
            tensor->type, values.data(), packed.data(), 0, rows, row_size, nullptr);
        if (written != packed.size()) throw std::runtime_error("quantization failed");
        ggml_backend_tensor_set(tensor, packed.data(), 0, packed.size());
        return;
    }
    testing::set_tensor_f32(tensor, values);
}

double measure_us(ggml_backend_t backend, GraphCase& graph_case, int warmup, int iterations) {
    for (int i = 0; i < warmup; ++i) {
        if (ggml_ops_ext::ops_backend_graph_compute(backend, graph_case.graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("graph compute failed");
        }
    }
    ggml_backend_synchronize(backend);

    constexpr int samples = 5;
    std::vector<double> sample_us;
    sample_us.reserve(samples);
    for (int s = 0; s < samples; ++s) {
        const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            if (ggml_ops_ext::ops_backend_graph_compute(backend, graph_case.graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("graph compute failed");
            }
            ggml_backend_synchronize(backend);
        }
        const std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
        sample_us.push_back(
            std::chrono::duration<double, std::micro>(end - start).count() / iterations);
    }
    std::sort(sample_us.begin(), sample_us.end());
    return sample_us[samples / 2];
}

void print_result(const std::string& backend_name, const std::string& label, double us) {
    std::cout << backend_name << " " << label << ": " << us << " us\n";
}

void bench_recurrent(ggml_backend_t backend, const std::string& name, bool lstm,
                     int64_t input_dim, int64_t hidden, int64_t steps, ggml_type wtype,
                     int iterations, int64_t batch = 1) {
    const int64_t gates = lstm ? 4 : 3;
    GraphCase gc;
    gc.context = ggml_init({16 * 1024 * 1024, nullptr, true});
    ggml_tensor* x = ggml_new_tensor_3d(gc.context, GGML_TYPE_F32, input_dim, steps, batch);
    ggml_tensor* w_ih = ggml_new_tensor_2d(gc.context, wtype, input_dim, gates * hidden);
    ggml_tensor* w_hh = ggml_new_tensor_2d(gc.context, wtype, hidden, gates * hidden);
    ggml_tensor* b_ih = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, gates * hidden);
    ggml_tensor* b_hh = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, gates * hidden);
    gc.output = lstm
        ? ggml_ops_lstm(gc.context, x, w_ih, w_hh, b_ih, b_hh, nullptr, nullptr, false, backend)
        : ggml_ops_gru(gc.context, x, w_ih, w_hh, b_ih, b_hh, nullptr, false, backend);
    const std::string label = std::string(lstm ? "LSTM" : "GRU") + " in=" +
        std::to_string(input_dim) + " h=" + std::to_string(hidden) + " T=" +
        std::to_string(steps) + (batch > 1 ? (" B=" + std::to_string(batch)) : "") + " " +
        ggml_type_name(wtype);
    if (!gc.output) {
        std::cout << name << " " << label << ": UNSUPPORTED\n";
        return;
    }
    gc.buffer = ggml_backend_alloc_ctx_tensors(gc.context, backend);
    set_tensor_values(x, make_wave(static_cast<size_t>(input_dim * steps * batch), 0.013f));
    set_tensor_values(w_ih, make_wave(static_cast<size_t>(gates * hidden * input_dim), 0.007f));
    set_tensor_values(w_hh, make_wave(static_cast<size_t>(gates * hidden * hidden), 0.009f));
    set_tensor_values(b_ih, make_wave(static_cast<size_t>(gates * hidden), 0.03f, 0.05f));
    set_tensor_values(b_hh, make_wave(static_cast<size_t>(gates * hidden), 0.05f, 0.05f));
    gc.graph = ggml_new_graph(gc.context);
    ggml_build_forward_expand(gc.graph, gc.output);
    print_result(name, label, measure_us(backend, gc, 3, iterations));
}

void bench_stft_istft(ggml_backend_t backend, const std::string& name, int32_t n_fft,
                      int32_t hop, int64_t samples, int64_t batch, int iterations) {
    // STFT
    {
        GraphCase gc;
        gc.context = ggml_init({16 * 1024 * 1024, nullptr, true});
        ggml_tensor* signal = ggml_new_tensor_2d(gc.context, GGML_TYPE_F32, samples, batch);
        ggml_tensor* window = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, n_fft);
        gc.output = ggml_ops_stft(gc.context, signal, window, n_fft, hop, backend);
        const std::string label = "STFT n=" + std::to_string(n_fft) + " hop=" +
            std::to_string(hop) + " S=" + std::to_string(samples) + " B=" + std::to_string(batch);
        if (!gc.output) {
            std::cout << name << " " << label << ": UNSUPPORTED\n";
        } else {
            gc.buffer = ggml_backend_alloc_ctx_tensors(gc.context, backend);
            set_tensor_values(signal, make_wave(static_cast<size_t>(samples * batch), 0.021f, 0.5f));
            std::vector<float> win(static_cast<size_t>(n_fft), 0.5f);
            set_tensor_values(window, win);
            gc.graph = ggml_new_graph(gc.context);
            ggml_build_forward_expand(gc.graph, gc.output);
            print_result(name, label, measure_us(backend, gc, 3, iterations));
        }
    }
    // iSTFT
    {
        const int64_t bins = n_fft / 2 + 1;
        const int64_t frames = (samples - n_fft) / hop + 1;
        GraphCase gc;
        gc.context = ggml_init({16 * 1024 * 1024, nullptr, true});
        ggml_tensor* spec = ggml_new_tensor_4d(gc.context, GGML_TYPE_F32, bins, frames, 2, batch);
        ggml_tensor* window = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, n_fft);
        gc.output = ggml_ops_istft(gc.context, spec, window, n_fft, hop, backend);
        const std::string label = "iSTFT n=" + std::to_string(n_fft) + " hop=" +
            std::to_string(hop) + " F=" + std::to_string(frames) + " B=" + std::to_string(batch);
        if (!gc.output) {
            std::cout << name << " " << label << ": UNSUPPORTED\n";
        } else {
            gc.buffer = ggml_backend_alloc_ctx_tensors(gc.context, backend);
            set_tensor_values(spec, make_wave(static_cast<size_t>(bins * frames * 2 * batch), 0.017f, 0.25f));
            std::vector<float> win(static_cast<size_t>(n_fft), 0.5f);
            set_tensor_values(window, win);
            gc.graph = ggml_new_graph(gc.context);
            ggml_build_forward_expand(gc.graph, gc.output);
            print_result(name, label, measure_us(backend, gc, 3, iterations));
        }
    }
}

void bench_norms(ggml_backend_t backend, const std::string& name, int64_t dim,
                 int64_t tokens, int64_t batch, int iterations) {
    // LayerNorm
    {
        GraphCase gc;
        gc.context = ggml_init({16 * 1024 * 1024, nullptr, true});
        ggml_tensor* x = ggml_new_tensor_3d(gc.context, GGML_TYPE_F32, dim, tokens, batch);
        ggml_tensor* gamma = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, dim);
        ggml_tensor* beta = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, dim);
        gc.output = ggml_ops_layer_norm(gc.context, x, gamma, beta, 1e-5f, backend);
        const std::string label = "LayerNorm d=" + std::to_string(dim) + " T=" +
            std::to_string(tokens) + " B=" + std::to_string(batch);
        gc.buffer = ggml_backend_alloc_ctx_tensors(gc.context, backend);
        set_tensor_values(x, make_wave(static_cast<size_t>(dim * tokens * batch), 0.011f, 1.0f));
        set_tensor_values(gamma, std::vector<float>(static_cast<size_t>(dim), 1.0f));
        set_tensor_values(beta, std::vector<float>(static_cast<size_t>(dim), 0.0f));
        gc.graph = ggml_new_graph(gc.context);
        ggml_build_forward_expand(gc.graph, gc.output);
        print_result(name, label, measure_us(backend, gc, 5, iterations));
    }
    // AdaLN
    {
        GraphCase gc;
        gc.context = ggml_init({16 * 1024 * 1024, nullptr, true});
        ggml_tensor* x = ggml_new_tensor_3d(gc.context, GGML_TYPE_F32, dim, tokens, batch);
        ggml_tensor* scale = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, dim);
        ggml_tensor* shift = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, dim);
        gc.output = ggml_ops_ada_ln(gc.context, x, scale, shift, 1e-5f, backend);
        const std::string label = "AdaLN d=" + std::to_string(dim) + " T=" +
            std::to_string(tokens) + " B=" + std::to_string(batch);
        gc.buffer = ggml_backend_alloc_ctx_tensors(gc.context, backend);
        set_tensor_values(x, make_wave(static_cast<size_t>(dim * tokens * batch), 0.011f, 1.0f));
        set_tensor_values(scale, std::vector<float>(static_cast<size_t>(dim), 1.0f));
        set_tensor_values(shift, std::vector<float>(static_cast<size_t>(dim), 0.1f));
        gc.graph = ggml_new_graph(gc.context);
        ggml_build_forward_expand(gc.graph, gc.output);
        print_result(name, label, measure_us(backend, gc, 5, iterations));
    }
    // FusedNormAct (residual + silu)
    {
        GraphCase gc;
        gc.context = ggml_init({16 * 1024 * 1024, nullptr, true});
        ggml_tensor* x = ggml_new_tensor_3d(gc.context, GGML_TYPE_F32, dim, tokens, batch);
        ggml_tensor* residual = ggml_new_tensor_3d(gc.context, GGML_TYPE_F32, dim, tokens, batch);
        ggml_tensor* gamma = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, dim);
        ggml_tensor* beta = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, dim);
        gc.output = ggml_ops_fused_norm_act(
            gc.context, x, gamma, beta, residual, 1e-5f, ggml_ops_gate_activation::silu, backend);
        const std::string label = "FusedNormAct d=" + std::to_string(dim) + " T=" +
            std::to_string(tokens) + " B=" + std::to_string(batch);
        gc.buffer = ggml_backend_alloc_ctx_tensors(gc.context, backend);
        set_tensor_values(x, make_wave(static_cast<size_t>(dim * tokens * batch), 0.011f, 1.0f));
        set_tensor_values(residual, make_wave(static_cast<size_t>(dim * tokens * batch), 0.019f, 0.5f));
        set_tensor_values(gamma, std::vector<float>(static_cast<size_t>(dim), 1.0f));
        set_tensor_values(beta, std::vector<float>(static_cast<size_t>(dim), 0.0f));
        gc.graph = ggml_new_graph(gc.context);
        ggml_build_forward_expand(gc.graph, gc.output);
        print_result(name, label, measure_us(backend, gc, 5, iterations));
    }
}

void bench_sample_dist(ggml_backend_t backend, const std::string& name, int64_t vocab,
                       int64_t batch, int32_t top_k, float top_p, int iterations) {
    GraphCase gc;
    gc.context = ggml_init({16 * 1024 * 1024, nullptr, true});
    ggml_tensor* logits = batch > 1
        ? ggml_new_tensor_2d(gc.context, GGML_TYPE_F32, vocab, batch)
        : ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, vocab);
    ggml_tensor* uniform = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, batch);
    gc.output = ggml_ops_sample_dist(gc.context, logits, uniform, top_k, top_p, 1.0f, backend);
    const std::string label = "SampleDist V=" + std::to_string(vocab) + " B=" +
        std::to_string(batch) + " k=" + std::to_string(top_k);
    if (!gc.output) {
        std::cout << name << " " << label << ": UNSUPPORTED\n";
        return;
    }
    gc.buffer = ggml_backend_alloc_ctx_tensors(gc.context, backend);
    set_tensor_values(logits, make_wave(static_cast<size_t>(vocab * batch), 0.031f, 3.0f));
    std::vector<float> u(static_cast<size_t>(batch), 0.42f);
    set_tensor_values(uniform, u);
    gc.graph = ggml_new_graph(gc.context);
    ggml_build_forward_expand(gc.graph, gc.output);
    print_result(name, label, measure_us(backend, gc, 3, iterations));
}

void bench_snake_beta(ggml_backend_t backend, const std::string& name, int64_t channels,
                      int64_t length, int64_t batch, int iterations) {
    GraphCase gc;
    gc.context = ggml_init({16 * 1024 * 1024, nullptr, true});
    ggml_tensor* x = ggml_new_tensor_3d(gc.context, GGML_TYPE_F32, length, channels, batch);
    ggml_tensor* alpha = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, channels);
    ggml_tensor* beta = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, channels);
    gc.output = ggml_ops_snake_beta(gc.context, x, alpha, beta, backend);
    const std::string label = "SnakeBeta C=" + std::to_string(channels) +
        " L=" + std::to_string(length) + " B=" + std::to_string(batch);
    if (!gc.output) {
        std::cout << name << " " << label << ": UNSUPPORTED\n";
        return;
    }
    gc.buffer = ggml_backend_alloc_ctx_tensors(gc.context, backend);
    set_tensor_values(x, make_wave(static_cast<size_t>(length * channels * batch), 0.017f, 1.0f));
    set_tensor_values(alpha, std::vector<float>(static_cast<size_t>(channels), 0.8f));
    set_tensor_values(beta, std::vector<float>(static_cast<size_t>(channels), 1.2f));
    gc.graph = ggml_new_graph(gc.context);
    ggml_build_forward_expand(gc.graph, gc.output);
    print_result(name, label, measure_us(backend, gc, 3, iterations));
}

void bench_alias_free(ggml_backend_t backend, const std::string& name, int64_t channels,
                      int64_t length, int64_t batch, int iterations) {
    constexpr int64_t kFilterSize = 12;
    GraphCase gc;
    gc.context = ggml_init({16 * 1024 * 1024, nullptr, true});
    ggml_tensor* x = ggml_new_tensor_3d(gc.context, GGML_TYPE_F32, length, channels, batch);
    ggml_tensor* up = ggml_new_tensor_3d(gc.context, GGML_TYPE_F32, kFilterSize, 1, channels);
    ggml_tensor* down = ggml_new_tensor_3d(gc.context, GGML_TYPE_F32, kFilterSize, 1, channels);
    ggml_tensor* alpha = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, channels);
    ggml_tensor* beta = ggml_new_tensor_1d(gc.context, GGML_TYPE_F32, channels);
    gc.output = ggml_ops_alias_free_activation(gc.context, x, up, down, alpha, beta, backend);
    const std::string label = "AliasFree C=" + std::to_string(channels) +
        " L=" + std::to_string(length) + " B=" + std::to_string(batch);
    if (!gc.output) {
        std::cout << name << " " << label << ": UNSUPPORTED\n";
        return;
    }
    gc.buffer = ggml_backend_alloc_ctx_tensors(gc.context, backend);
    set_tensor_values(x, make_wave(static_cast<size_t>(length * channels * batch), 0.019f, 0.5f));
    set_tensor_values(up, make_wave(static_cast<size_t>(kFilterSize * channels), 0.17f, 0.1f));
    set_tensor_values(down, make_wave(static_cast<size_t>(kFilterSize * channels), 0.13f, 0.1f));
    set_tensor_values(alpha, std::vector<float>(static_cast<size_t>(channels), 0.8f));
    set_tensor_values(beta, std::vector<float>(static_cast<size_t>(channels), 1.2f));
    gc.graph = ggml_new_graph(gc.context);
    ggml_build_forward_expand(gc.graph, gc.output);
    print_result(name, label, measure_us(backend, gc, 3, iterations));
}

void bench_vision_nd(ggml_backend_t backend, const std::string& name) {
    // GridSample2D: 64x64 C=64 B=2
    {
        constexpr int64_t W = 64, H = 64, C = 64, B = 2;
        GraphCase gc;
        gc.context = ggml_init({16 * 1024 * 1024, nullptr, true});
        ggml_tensor* input = ggml_new_tensor_4d(gc.context, GGML_TYPE_F32, W, H, C, B);
        ggml_tensor* grid = ggml_new_tensor_4d(gc.context, GGML_TYPE_F32, 2, W, H, B);
        ggml_ops_ext::ops_grid_sample_2d_config cfg;
        cfg.mode = ggml_ops_ext::ops_grid_sample_mode::bilinear;
        cfg.padding = ggml_ops_ext::ops_grid_padding_mode::border;
        cfg.align_corners = false;
        gc.output = ggml_ops_grid_sample_2d(gc.context, input, grid, cfg, backend);
        const std::string label = "GridSample2D 64x64 C=64 B=2";
        if (!gc.output) {
            std::cout << name << " " << label << ": UNSUPPORTED\n";
        } else {
            gc.buffer = ggml_backend_alloc_ctx_tensors(gc.context, backend);
            set_tensor_values(input, make_wave(static_cast<size_t>(W * H * C * B), 0.011f, 1.0f));
            set_tensor_values(grid, make_wave(static_cast<size_t>(2 * W * H * B), 0.007f, 0.9f));
            gc.graph = ggml_new_graph(gc.context);
            ggml_build_forward_expand(gc.graph, gc.output);
            print_result(name, label, measure_us(backend, gc, 3, 20));
        }
    }
    // Resize2D bilinear: 64x64 -> 128x128 C=64 B=2
    {
        constexpr int64_t W = 64, H = 64, OW = 128, OH = 128, C = 64, B = 2;
        GraphCase gc;
        gc.context = ggml_init({16 * 1024 * 1024, nullptr, true});
        ggml_tensor* input = ggml_new_tensor_4d(gc.context, GGML_TYPE_F32, W, H, C, B);
        ggml_ops_ext::ops_resize_nd_config cfg;
        cfg.spatial_dims = 2;
        cfg.input_size[0] = static_cast<int32_t>(W);
        cfg.input_size[1] = static_cast<int32_t>(H);
        cfg.output_size[0] = static_cast<int32_t>(OW);
        cfg.output_size[1] = static_cast<int32_t>(OH);
        cfg.mode = ggml_ops_ext::ops_resize_mode::linear;
        cfg.align_corners = false;
        gc.output = ggml_ops_resize_2d(gc.context, input, cfg, backend);
        const std::string label = "Resize2D 64->128 C=64 B=2";
        if (!gc.output) {
            std::cout << name << " " << label << ": UNSUPPORTED\n";
        } else {
            gc.buffer = ggml_backend_alloc_ctx_tensors(gc.context, backend);
            set_tensor_values(input, make_wave(static_cast<size_t>(W * H * C * B), 0.013f, 1.0f));
            gc.graph = ggml_new_graph(gc.context);
            ggml_build_forward_expand(gc.graph, gc.output);
            print_result(name, label, measure_us(backend, gc, 3, 20));
        }
    }
    // Pool2D max k=3 s=2 p=1: 64x64 C=64 B=2
    {
        constexpr int64_t W = 64, H = 64, C = 64, B = 2;
        GraphCase gc;
        gc.context = ggml_init({16 * 1024 * 1024, nullptr, true});
        ggml_tensor* input = ggml_new_tensor_4d(gc.context, GGML_TYPE_F32, W, H, C, B);
        ggml_ops_ext::ops_pool_nd_config cfg;
        cfg.spatial_dims = 2;
        cfg.input_size[0] = static_cast<int32_t>(W);
        cfg.input_size[1] = static_cast<int32_t>(H);
        cfg.kernel_size[0] = 3;
        cfg.kernel_size[1] = 3;
        cfg.stride[0] = 2;
        cfg.stride[1] = 2;
        cfg.padding_before[0] = 1;
        cfg.padding_before[1] = 1;
        cfg.padding_after[0] = 1;
        cfg.padding_after[1] = 1;
        cfg.mode = ggml_ops_ext::ops_pool_mode::maximum;
        gc.output = ggml_ops_pool_2d(gc.context, input, cfg, backend);
        const std::string label = "Pool2D 64x64 k3s2 C=64 B=2";
        if (!gc.output) {
            std::cout << name << " " << label << ": UNSUPPORTED\n";
        } else {
            gc.buffer = ggml_backend_alloc_ctx_tensors(gc.context, backend);
            set_tensor_values(input, make_wave(static_cast<size_t>(W * H * C * B), 0.015f, 1.0f));
            gc.graph = ggml_new_graph(gc.context);
            ggml_build_forward_expand(gc.graph, gc.output);
            print_result(name, label, measure_us(backend, gc, 3, 20));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string device_filter = argc > 1 ? argv[1] : "";
    testing::init_ops_backends();
    testing::OpsHookGuard hook_guard;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        const std::string name = ggml_backend_dev_name(device) ? ggml_backend_dev_name(device) : "unknown";
        if (name.find("BLAS") != std::string::npos) continue;
        if (!device_filter.empty() && name.rfind(device_filter, 0) != 0) continue;
        ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
        if (!backend) continue;

        bench_recurrent(backend, name, false, 256, 256, 32, GGML_TYPE_F32, 10);
        bench_recurrent(backend, name, false, 256, 256, 32, GGML_TYPE_Q4_0, 10);
        bench_recurrent(backend, name, false, 256, 1024, 32, GGML_TYPE_F32, 5);
        bench_recurrent(backend, name, false, 256, 1024, 32, GGML_TYPE_Q4_0, 5);
        bench_recurrent(backend, name, true, 256, 256, 32, GGML_TYPE_F32, 10);
        bench_recurrent(backend, name, true, 256, 256, 32, GGML_TYPE_Q4_0, 10);
        bench_recurrent(backend, name, true, 256, 1024, 32, GGML_TYPE_F32, 5);
        bench_recurrent(backend, name, true, 256, 1024, 32, GGML_TYPE_Q4_0, 5);
        bench_recurrent(backend, name, false, 256, 1024, 32, GGML_TYPE_Q4_K, 5, 1);
        bench_recurrent(backend, name, false, 256, 1024, 32, GGML_TYPE_F32, 5, 4);
        bench_recurrent(backend, name, false, 256, 1024, 32, GGML_TYPE_Q4_K, 5, 8);
        bench_stft_istft(backend, name, 1024, 256, 16384, 2, 10);
        bench_norms(backend, name, 512, 256, 2, 30);
        bench_sample_dist(backend, name, 1024, 1, 50, 0.9f, 10);
        bench_sample_dist(backend, name, 16384, 1, 50, 0.9f, 5);
        bench_sample_dist(backend, name, 16384, 4, 50, 0.9f, 5);
        bench_snake_beta(backend, name, 256, 2048, 2, 30);
        bench_alias_free(backend, name, 256, 2048, 2, 10);
        bench_vision_nd(backend, name);

        ggml_backend_free(backend);
    }
    return 0;
}
