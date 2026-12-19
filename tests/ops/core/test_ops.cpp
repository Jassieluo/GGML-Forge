#include "harness/backend_fixture.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ops/ops.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>
#include <string>
#include <cstring>
#include <algorithm>

namespace gpt_sovits {
    thread_local ggml_backend_t current_vits_backend = nullptr;
}

// Any verify_results failure flips this so main() can report a real exit code.
static bool g_all_passed = true;

// Tolerance checker
bool verify_results(const std::string& op_name, const float* ref, const float* test, size_t count, float tolerance = 1e-4f) {
    float max_diff = 0.0f;
    double sum_sq_err = 0.0;
    size_t err_count = 0;

    float min_val = ref[0];
    float max_val = ref[0];
    double sum_abs_val = 0.0;

    for (size_t i = 0; i < count; ++i) {
        float r = ref[i];
        float t = test[i];
        float diff = std::abs(r - t);
        if (diff > max_diff) {
            max_diff = diff;
        }
        sum_sq_err += diff * diff;
        if (diff > tolerance) {
            err_count++;
        }
        min_val = std::min(min_val, r);
        max_val = std::max(max_val, r);
        sum_abs_val += std::abs(r);
    }
    double rmse = std::sqrt(sum_sq_err / count);
    double mean_abs_val = sum_abs_val / count;
    double rel_max_diff = (mean_abs_val > 1e-8) ? (max_diff / mean_abs_val) : 0.0;

    std::cout << "  [" << op_name << "]\n"
              << "    Val Range: [" << min_val << ", " << max_val << "], MeanAbs: " << mean_abs_val << "\n"
              << "    Max Diff: " << max_diff << ", Rel Max Diff: " << rel_max_diff << ", RMSE: " << rmse << "\n"
              << "    Errors (> " << tolerance << "): " << err_count << "/" << count;
    
    if (err_count == 0) {
        std::cout << " -> PASSED" << std::endl;
        return true;
    } else {
        std::cout << " -> FAILED" << std::endl;
        g_all_passed = false;
        return false;
    }
}

// Random tensor filler
void fill_random(float* data, size_t count, float min_val = -2.0f, float max_val = 2.0f) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(min_val, max_val);
    for (size_t i = 0; i < count; ++i) {
        data[i] = dist(rng);
    }
}

// Helpers to get/set tensors supporting F16
void set_tensor_data(struct ggml_tensor* tensor, const float* data, size_t count) {
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, data, 0, count * sizeof(float));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> temp(count);
        for (size_t i = 0; i < count; ++i) {
            temp[i] = ggml_fp32_to_fp16(data[i]);
        }
        ggml_backend_tensor_set(tensor, temp.data(), 0, count * sizeof(ggml_fp16_t));
    } else {
        std::cerr << "set_tensor_data: unsupported type " << tensor->type << std::endl;
    }
}

void get_tensor_data(struct ggml_tensor* tensor, float* data, size_t count) {
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, data, 0, count * sizeof(float));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> temp(count);
        ggml_backend_tensor_get(tensor, temp.data(), 0, count * sizeof(ggml_fp16_t));
        for (size_t i = 0; i < count; ++i) {
            data[i] = ggml_fp16_to_fp32(temp[i]);
        }
    } else {
        std::cerr << "get_tensor_data: unsupported type " << tensor->type << std::endl;
    }
}

// 1. Mish Test
void run_mish_test(ggml_backend_t backend, ggml_backend_t cpu_backend, const std::string& backend_name, ggml_type type) {
    int64_t ne0 = 512;
    int64_t ne1 = 2048;
    int64_t ne2 = 1;
    size_t count = ne0 * ne1 * ne2;

    std::vector<float> input_host(count);
    fill_random(input_host.data(), count);

    std::string prec_name = (type == GGML_TYPE_F32) ? "F32" : "F16";

    // Context for Reference execution
    struct ggml_init_params ref_params = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_ref = ggml_init(ref_params);
    struct ggml_tensor* x_ref = ggml_new_tensor_3d(ctx_ref, type, ne0, ne1, ne2);
    struct ggml_tensor* dst_ref = ggml_ops_mish(ctx_ref, x_ref, nullptr); // runs CPU fallback

    ggml_backend_buffer_t ref_buffer = ggml_backend_alloc_ctx_tensors(ctx_ref, cpu_backend);
    set_tensor_data(x_ref, input_host.data(), count);

    struct ggml_cgraph* graph_ref = ggml_new_graph(ctx_ref);
    ggml_build_forward_expand(graph_ref, dst_ref);
    ggml_backend_graph_compute(cpu_backend, graph_ref);

    std::vector<float> output_ref(count);
    get_tensor_data(dst_ref, output_ref.data(), count);

    // Baseline (Target backend standard ops)
    struct ggml_init_params base_params = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_base = ggml_init(base_params);
    struct ggml_tensor* x_base = ggml_new_tensor_3d(ctx_base, type, ne0, ne1, ne2);
    struct ggml_tensor* dst_base = ggml_ops_mish(ctx_base, x_base, nullptr);

    ggml_backend_buffer_t base_buffer = ggml_backend_alloc_ctx_tensors(ctx_base, backend);
    set_tensor_data(x_base, input_host.data(), count);

    struct ggml_cgraph* graph_base = ggml_new_graph(ctx_base);
    ggml_build_forward_expand(graph_base, dst_base);
    ggml_backend_graph_compute(backend, graph_base); // Warmup

    auto start_base = std::chrono::high_resolution_clock::now();
    int iterations = 50;
    for (int i = 0; i < iterations; ++i) {
        ggml_backend_graph_compute(backend, graph_base);
    }
    auto end_base = std::chrono::high_resolution_clock::now();
    double base_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_base - start_base).count() / (double)iterations;

    // Test (Optimized target backend custom op)
    struct ggml_init_params test_params = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_test = ggml_init(test_params);
    struct ggml_tensor* x_test = ggml_new_tensor_3d(ctx_test, type, ne0, ne1, ne2);

    ggml_ops_ext::acquire_ops_hook();
    struct ggml_tensor* dst_test = ggml_ops_mish(ctx_test, x_test, backend);

    ggml_backend_buffer_t test_buffer = ggml_backend_alloc_ctx_tensors(ctx_test, backend);
    set_tensor_data(x_test, input_host.data(), count);

    struct ggml_cgraph* graph_test = ggml_new_graph(ctx_test);
    ggml_build_forward_expand(graph_test, dst_test);
    ggml_backend_graph_compute(backend, graph_test); // Warmup

    auto start_opt = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        ggml_backend_graph_compute(backend, graph_test);
    }
    auto end_opt = std::chrono::high_resolution_clock::now();
    double opt_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_opt - start_opt).count() / (double)iterations;

    std::vector<float> output_test(count);
    get_tensor_data(dst_test, output_test.data(), count);

    // Check correctness
    float tolerance = (type == GGML_TYPE_F32) ? 1e-4f : 1e-2f;
    verify_results("Mish (" + prec_name + ") (" + backend_name + ")", output_ref.data(), output_test.data(), count, tolerance);
    std::cout << "    Baseline Exec Time:  " << base_avg_time_us << " us\n"
              << "    Optimized Exec Time: " << opt_avg_time_us << " us\n"
              << "    Speedup:             " << (base_avg_time_us / std::max(opt_avg_time_us, 0.001)) << "x" << std::endl;

    ggml_backend_buffer_free(ref_buffer);
    ggml_free(ctx_ref);
    ggml_backend_buffer_free(base_buffer);
    ggml_free(ctx_base);
    ggml_backend_buffer_free(test_buffer);
    ggml_free(ctx_test);
    ggml_ops_ext::release_ops_hook();
}

// 2. Gated Tanh Sigmoid Test
void run_gated_test(ggml_backend_t backend, ggml_backend_t cpu_backend, const std::string& backend_name, ggml_type type) {
    int64_t ne0 = 2048;
    int64_t ne1 = 2048;
    int64_t ne2 = 1;
    int hidden_channels = 1024;
    size_t count = ne0 * ne1 * ne2;
    size_t out_count = hidden_channels * ne1 * ne2;

    std::vector<float> input_host(count);
    fill_random(input_host.data(), count);

    std::string prec_name = (type == GGML_TYPE_F32) ? "F32" : "F16";

    // Reference
    struct ggml_init_params ref_params = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_ref = ggml_init(ref_params);
    struct ggml_tensor* x_ref = ggml_new_tensor_3d(ctx_ref, type, ne0, ne1, ne2);
    struct ggml_tensor* dst_ref = ggml_ops_gated_tanh_sigmoid(ctx_ref, x_ref, hidden_channels, nullptr);

    ggml_backend_buffer_t ref_buffer = ggml_backend_alloc_ctx_tensors(ctx_ref, cpu_backend);
    set_tensor_data(x_ref, input_host.data(), count);

    struct ggml_cgraph* graph_ref = ggml_new_graph(ctx_ref);
    ggml_build_forward_expand(graph_ref, dst_ref);
    ggml_backend_graph_compute(cpu_backend, graph_ref);

    std::vector<float> output_ref(out_count);
    get_tensor_data(dst_ref, output_ref.data(), out_count);

    // Baseline (Target backend standard ops)
    struct ggml_init_params base_params = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_base = ggml_init(base_params);
    struct ggml_tensor* x_base = ggml_new_tensor_3d(ctx_base, type, ne0, ne1, ne2);
    struct ggml_tensor* dst_base = ggml_ops_gated_tanh_sigmoid(ctx_base, x_base, hidden_channels, nullptr);

    ggml_backend_buffer_t base_buffer = ggml_backend_alloc_ctx_tensors(ctx_base, backend);
    set_tensor_data(x_base, input_host.data(), count);

    struct ggml_cgraph* graph_base = ggml_new_graph(ctx_base);
    ggml_build_forward_expand(graph_base, dst_base);
    ggml_backend_graph_compute(backend, graph_base); // Warmup

    auto start_base = std::chrono::high_resolution_clock::now();
    int iterations = 50;
    for (int i = 0; i < iterations; ++i) {
        ggml_backend_graph_compute(backend, graph_base);
    }
    auto end_base = std::chrono::high_resolution_clock::now();
    double base_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_base - start_base).count() / (double)iterations;

    // Test (Optimized target backend custom op)
    struct ggml_init_params test_params = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_test = ggml_init(test_params);
    struct ggml_tensor* x_test = ggml_new_tensor_3d(ctx_test, type, ne0, ne1, ne2);

    ggml_ops_ext::acquire_ops_hook();
    struct ggml_tensor* dst_test = ggml_ops_gated_tanh_sigmoid(ctx_test, x_test, hidden_channels, backend);

    ggml_backend_buffer_t test_buffer = ggml_backend_alloc_ctx_tensors(ctx_test, backend);
    set_tensor_data(x_test, input_host.data(), count);

    struct ggml_cgraph* graph_test = ggml_new_graph(ctx_test);
    ggml_build_forward_expand(graph_test, dst_test);
    ggml_backend_graph_compute(backend, graph_test); // Warmup

    auto start_opt = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        ggml_backend_graph_compute(backend, graph_test);
    }
    auto end_opt = std::chrono::high_resolution_clock::now();
    double opt_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_opt - start_opt).count() / (double)iterations;

    std::vector<float> output_test(out_count);
    get_tensor_data(dst_test, output_test.data(), out_count);

    float tolerance = (type == GGML_TYPE_F32) ? 1e-4f : 1e-2f;
    verify_results("Gated Tanh Sigmoid (" + prec_name + ") (" + backend_name + ")", output_ref.data(), output_test.data(), out_count, tolerance);
    std::cout << "    Baseline Exec Time:  " << base_avg_time_us << " us\n"
              << "    Optimized Exec Time: " << opt_avg_time_us << " us\n"
              << "    Speedup:             " << (base_avg_time_us / std::max(opt_avg_time_us, 0.001)) << "x" << std::endl;

    ggml_backend_buffer_free(ref_buffer);
    ggml_free(ctx_ref);
    ggml_backend_buffer_free(base_buffer);
    ggml_free(ctx_base);
    ggml_backend_buffer_free(test_buffer);
    ggml_free(ctx_test);
    ggml_ops_ext::release_ops_hook();
}

// 3. Conv Transpose 1D Test
void run_conv_t_test(ggml_backend_t backend, ggml_backend_t cpu_backend, const std::string& backend_name, ggml_type w_type, ggml_type x_type) {
    int64_t kW = 16;
    int64_t C_in = 512;
    int64_t C_out = 256;
    int64_t L_in = 100;
    int64_t batch = 1;
    int stride = 10;
    int padding = 3;
    int dilation = 1;

    int64_t L_out = (L_in - 1) * stride - 2 * padding + dilation * (kW - 1) + 1; // 199

    size_t w_count = kW * C_in * C_out;
    size_t x_count = L_in * C_in * batch;
    size_t dst_count = L_out * C_out * batch;

    std::vector<float> w_host(w_count);
    std::vector<float> x_host(x_count);
    std::vector<float> bias_host(C_out);
    fill_random(w_host.data(), w_count);
    fill_random(x_host.data(), x_count);
    fill_random(bias_host.data(), C_out);

    std::string w_prec = (w_type == GGML_TYPE_F32) ? "w:F32" : "w:F16";
    std::string x_prec = (x_type == GGML_TYPE_F32) ? "x:F32" : "x:F16";

    // 1. Reference (always F32 on CPU backend for correctness check)
    struct ggml_init_params ref_params = { 64 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_ref = ggml_init(ref_params);
    struct ggml_tensor* w_ref = ggml_new_tensor_3d(ctx_ref, GGML_TYPE_F32, kW, C_out, C_in);
    struct ggml_tensor* x_ref = ggml_new_tensor_3d(ctx_ref, GGML_TYPE_F32, L_in, C_in, batch);
    struct ggml_tensor* bias_ref = ggml_new_tensor_1d(ctx_ref, GGML_TYPE_F32, C_out);
    struct ggml_tensor* dst_ref = ggml_ops_conv_transpose_1d(ctx_ref, w_ref, x_ref, stride, padding, dilation, 1, nullptr, bias_ref);

    ggml_backend_buffer_t ref_buffer = ggml_backend_alloc_ctx_tensors(ctx_ref, cpu_backend);
    set_tensor_data(w_ref, w_host.data(), w_count);
    set_tensor_data(x_ref, x_host.data(), x_count);
    set_tensor_data(bias_ref, bias_host.data(), C_out);

    struct ggml_cgraph* graph_ref = ggml_new_graph(ctx_ref);
    ggml_build_forward_expand(graph_ref, dst_ref);
    ggml_backend_graph_compute(cpu_backend, graph_ref);

    std::vector<float> output_ref(dst_count);
    get_tensor_data(dst_ref, output_ref.data(), dst_count);

    ggml_backend_buffer_free(ref_buffer);
    ggml_free(ctx_ref);

    // 2. Baseline (Target backend standard ops) - only run if supported (x_type == F32)
    bool run_baseline = (x_type == GGML_TYPE_F32);
    double base_avg_time_us = 0.0;
    std::vector<float> output_base(dst_count);

    if (run_baseline) {
        struct ggml_init_params base_params = { 64 * 1024 * 1024, nullptr, true };
        struct ggml_context* ctx_base = ggml_init(base_params);
        struct ggml_tensor* w_base = ggml_new_tensor_3d(ctx_base, w_type, kW, C_out, C_in);
        struct ggml_tensor* x_base = ggml_new_tensor_3d(ctx_base, x_type, L_in, C_in, batch);
        struct ggml_tensor* bias_base = ggml_new_tensor_1d(ctx_base, GGML_TYPE_F32, C_out);
        struct ggml_tensor* dst_base = ggml_ops_conv_transpose_1d(ctx_base, w_base, x_base, stride, padding, dilation, 1, nullptr, bias_base);

        ggml_backend_buffer_t base_buffer = ggml_backend_alloc_ctx_tensors(ctx_base, backend);
        set_tensor_data(w_base, w_host.data(), w_count);
        set_tensor_data(x_base, x_host.data(), x_count);
        set_tensor_data(bias_base, bias_host.data(), C_out);

        struct ggml_cgraph* graph_base = ggml_new_graph(ctx_base);
        ggml_build_forward_expand(graph_base, dst_base);
        ggml_backend_graph_compute(backend, graph_base); // Warmup

        auto start_base = std::chrono::high_resolution_clock::now();
        int iterations = 50;
        for (int i = 0; i < iterations; ++i) {
            ggml_backend_graph_compute(backend, graph_base);
        }
        auto end_base = std::chrono::high_resolution_clock::now();
        base_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_base - start_base).count() / (double)iterations;

        get_tensor_data(dst_base, output_base.data(), dst_count);

        ggml_backend_buffer_free(base_buffer);
        ggml_free(ctx_base);
    }

    // 3. Test (Optimized target backend custom op)
    struct ggml_init_params test_params = { 64 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_test = ggml_init(test_params);
    struct ggml_tensor* w_test = ggml_new_tensor_3d(ctx_test, w_type, kW, C_out, C_in);
    struct ggml_tensor* x_test = ggml_new_tensor_3d(ctx_test, x_type, L_in, C_in, batch);
    struct ggml_tensor* bias_test = ggml_new_tensor_1d(ctx_test, GGML_TYPE_F32, C_out);

    ggml_ops_ext::acquire_ops_hook();
    struct ggml_tensor* dst_test = ggml_ops_conv_transpose_1d(ctx_test, w_test, x_test, stride, padding, dilation, 1, backend, bias_test);

    ggml_backend_buffer_t test_buffer = ggml_backend_alloc_ctx_tensors(ctx_test, backend);
    set_tensor_data(w_test, w_host.data(), w_count);
    set_tensor_data(x_test, x_host.data(), x_count);
    set_tensor_data(bias_test, bias_host.data(), C_out);

    struct ggml_cgraph* graph_test = ggml_new_graph(ctx_test);
    ggml_build_forward_expand(graph_test, dst_test);
    ggml_backend_graph_compute(backend, graph_test); // Warmup

    auto start_opt = std::chrono::high_resolution_clock::now();
    int iterations = 50;
    for (int i = 0; i < iterations; ++i) {
        ggml_backend_graph_compute(backend, graph_test);
    }
    auto end_opt = std::chrono::high_resolution_clock::now();
    double opt_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_opt - start_opt).count() / (double)iterations;

    std::vector<float> output_test(dst_count);
    get_tensor_data(dst_test, output_test.data(), dst_count);

    // Verify directly against reference
    float tolerance = 6e-2f;
    if (w_type == GGML_TYPE_F16 && x_type == GGML_TYPE_F16) {
        tolerance = 3e-1f;
    } else if (w_type == GGML_TYPE_F16 || x_type == GGML_TYPE_F16) {
        tolerance = 1e-1f;
    }
    verify_results("Conv Transpose 1D (" + w_prec + "," + x_prec + ") (" + backend_name + ")", output_ref.data(), output_test.data(), dst_count, tolerance);
    
    if (run_baseline) {
        std::cout << "    Baseline Exec Time:  " << base_avg_time_us << " us\n"
                  << "    Optimized Exec Time: " << opt_avg_time_us << " us\n"
                  << "    Speedup:             " << (base_avg_time_us / std::max(opt_avg_time_us, 0.001)) << "x" << std::endl;
    } else {
        std::cout << "    Baseline Exec Time:  N/A (unsupported by native GGML)\n"
                  << "    Optimized Exec Time: " << opt_avg_time_us << " us\n"
                  << "    Speedup:             N/A" << std::endl;
    }

    ggml_backend_buffer_free(test_buffer);
    ggml_free(ctx_test);
    ggml_ops_ext::release_ops_hook();
}

// 3b. Conv 1D Test
void run_depthwise_conv_1d_test(ggml_backend_t backend, const std::string& backend_name) {
    constexpr int64_t channels = 24;
    constexpr int64_t kernel = 12;
    constexpr int64_t input_length = 37;
    constexpr int stride = 2;
    constexpr int padding = 5;
    constexpr int64_t output_length = (input_length + 2 * padding - (kernel - 1) - 1) / stride + 1;

    std::vector<float> weights(kernel * channels);
    std::vector<float> input(input_length * channels);
    fill_random(weights.data(), weights.size());
    fill_random(input.data(), input.size());

    std::vector<float> reference(output_length * channels, 0.0f);
    for (int64_t channel = 0; channel < channels; ++channel) {
        for (int64_t ow = 0; ow < output_length; ++ow) {
            float sum = 0.0f;
            for (int64_t kw = 0; kw < kernel; ++kw) {
                const int64_t iw = ow * stride - padding + kw;
                if (iw >= 0 && iw < input_length) {
                    sum += input[iw + input_length * channel] * weights[kw + kernel * channel];
                }
            }
            reference[ow + output_length * channel] = sum;
        }
    }

    ggml_context* ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kernel, 1, channels);
    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input_length, channels, 1);
    ggml_ops_ext::acquire_ops_hook();
    ggml_tensor* dst = ggml_ops_conv_1d(ctx, w, x, stride, padding, 1, channels, backend, nullptr);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    set_tensor_data(w, weights.data(), weights.size());
    set_tensor_data(x, input.data(), input.size());

    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    ggml_ops_ext::ops_backend_graph_compute(backend, graph);

    std::vector<float> output(reference.size());
    get_tensor_data(dst, output.data(), output.size());
    verify_results("Depthwise Conv1D F32 (" + backend_name + ")", reference.data(), output.data(), output.size(), 1e-4f);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_ops_ext::release_ops_hook();

    // Large-group depthwise Conv1D F32 (matches w2v_bert groups=1024, kernel=31) with batch=2 and bias.
    {
        constexpr int64_t large_channels = 1024;
        constexpr int64_t large_kernel = 31;
        constexpr int64_t large_input_length = 64;
        constexpr int64_t large_batch = 2;
        constexpr int large_stride = 1;
        constexpr int large_padding = 15;
        constexpr int64_t large_output_length =
            (large_input_length + 2 * large_padding - (large_kernel - 1) - 1) / large_stride + 1;

        std::vector<float> large_weights(static_cast<size_t>(large_kernel * large_channels));
        std::vector<float> large_input(static_cast<size_t>(large_input_length * large_channels * large_batch));
        std::vector<float> large_bias(static_cast<size_t>(large_channels));
        fill_random(large_weights.data(), large_weights.size(), -0.5f, 0.5f);
        fill_random(large_input.data(), large_input.size(), -1.0f, 1.0f);
        fill_random(large_bias.data(), large_bias.size(), -0.5f, 0.5f);

        std::vector<float> large_ref(static_cast<size_t>(large_output_length * large_channels * large_batch), 0.0f);
        for (int64_t n = 0; n < large_batch; ++n) {
            for (int64_t c = 0; c < large_channels; ++c) {
                for (int64_t ow = 0; ow < large_output_length; ++ow) {
                    float sum = large_bias[static_cast<size_t>(c)];
                    for (int64_t kw = 0; kw < large_kernel; ++kw) {
                        const int64_t iw = ow * large_stride - large_padding + kw;
                        if (iw >= 0 && iw < large_input_length) {
                            const size_t x_idx = static_cast<size_t>(
                                iw + large_input_length * (c + large_channels * n));
                            const size_t w_idx = static_cast<size_t>(kw + large_kernel * c);
                            sum += large_input[x_idx] * large_weights[w_idx];
                        }
                    }
                    const size_t dst_idx = static_cast<size_t>(
                        ow + large_output_length * (c + large_channels * n));
                    large_ref[dst_idx] = sum;
                }
            }
        }

        ggml_context* large_ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
        ggml_tensor* lw = ggml_new_tensor_3d(large_ctx, GGML_TYPE_F32, large_kernel, 1, large_channels);
        ggml_tensor* lx = ggml_new_tensor_3d(large_ctx, GGML_TYPE_F32, large_input_length, large_channels, large_batch);
        ggml_tensor* lb = ggml_new_tensor_1d(large_ctx, GGML_TYPE_F32, large_channels);
        ggml_ops_ext::acquire_ops_hook();
        ggml_tensor* ldst = ggml_ops_conv_1d(
            large_ctx, lw, lx, large_stride, large_padding, 1, large_channels, backend, lb);
        ggml_backend_buffer_t large_buffer = ggml_backend_alloc_ctx_tensors(large_ctx, backend);
        set_tensor_data(lw, large_weights.data(), large_weights.size());
        set_tensor_data(lx, large_input.data(), large_input.size());
        set_tensor_data(lb, large_bias.data(), large_bias.size());

        ggml_cgraph* large_graph = ggml_new_graph(large_ctx);
        ggml_build_forward_expand(large_graph, ldst);
        ggml_ops_ext::ops_backend_graph_compute(backend, large_graph);

        std::vector<float> large_out(large_ref.size());
        get_tensor_data(ldst, large_out.data(), large_out.size());
        verify_results(
            "Depthwise Conv1D Large (1024ch k31 B2 Bias) F32 (" + backend_name + ")",
            large_ref.data(), large_out.data(), large_out.size(), 1e-4f);

        ggml_backend_buffer_free(large_buffer);
        ggml_free(large_ctx);
        ggml_ops_ext::release_ops_hook();
    }

    // Depthwise Conv1D F16 (weight + input + bias).
    {
        constexpr int64_t f16_channels = 64;
        constexpr int64_t f16_kernel = 7;
        constexpr int64_t f16_input_length = 33;
        constexpr int f16_stride = 1;
        constexpr int f16_padding = 3;
        constexpr int64_t f16_output_length =
            (f16_input_length + 2 * f16_padding - (f16_kernel - 1) - 1) / f16_stride + 1;

        std::vector<float> f16_weights(static_cast<size_t>(f16_kernel * f16_channels));
        std::vector<float> f16_input(static_cast<size_t>(f16_input_length * f16_channels));
        std::vector<float> f16_bias(static_cast<size_t>(f16_channels));
        fill_random(f16_weights.data(), f16_weights.size(), -1.0f, 1.0f);
        fill_random(f16_input.data(), f16_input.size(), -1.0f, 1.0f);
        fill_random(f16_bias.data(), f16_bias.size(), -0.5f, 0.5f);

        for (float& v : f16_weights) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
        for (float& v : f16_input) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
        for (float& v : f16_bias) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));

        std::vector<float> f16_ref(static_cast<size_t>(f16_output_length * f16_channels), 0.0f);
        for (int64_t c = 0; c < f16_channels; ++c) {
            for (int64_t ow = 0; ow < f16_output_length; ++ow) {
                float sum = f16_bias[static_cast<size_t>(c)];
                for (int64_t kw = 0; kw < f16_kernel; ++kw) {
                    const int64_t iw = ow * f16_stride - f16_padding + kw;
                    if (iw >= 0 && iw < f16_input_length) {
                        sum += f16_input[static_cast<size_t>(iw + f16_input_length * c)] *
                               f16_weights[static_cast<size_t>(kw + f16_kernel * c)];
                    }
                }
                f16_ref[static_cast<size_t>(ow + f16_output_length * c)] = sum;
            }
        }

        ggml_context* f16_ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
        ggml_tensor* fw = ggml_new_tensor_3d(f16_ctx, GGML_TYPE_F16, f16_kernel, 1, f16_channels);
        ggml_tensor* fx = ggml_new_tensor_3d(f16_ctx, GGML_TYPE_F16, f16_input_length, f16_channels, 1);
        ggml_tensor* fb = ggml_new_tensor_1d(f16_ctx, GGML_TYPE_F16, f16_channels);
        ggml_ops_ext::acquire_ops_hook();
        ggml_tensor* fdst = ggml_ops_conv_1d(
            f16_ctx, fw, fx, f16_stride, f16_padding, 1, f16_channels, backend, fb);
        ggml_backend_buffer_t f16_buffer = ggml_backend_alloc_ctx_tensors(f16_ctx, backend);
        set_tensor_data(fw, f16_weights.data(), f16_weights.size());
        set_tensor_data(fx, f16_input.data(), f16_input.size());
        set_tensor_data(fb, f16_bias.data(), f16_bias.size());

        ggml_cgraph* f16_graph = ggml_new_graph(f16_ctx);
        ggml_build_forward_expand(f16_graph, fdst);
        ggml_ops_ext::ops_backend_graph_compute(backend, f16_graph);

        std::vector<float> f16_out(f16_ref.size());
        get_tensor_data(fdst, f16_out.data(), f16_out.size());
        verify_results(
            "Depthwise Conv1D F16 (" + backend_name + ")",
            f16_ref.data(), f16_out.data(), f16_out.size(), 1e-2f);

        ggml_backend_buffer_free(f16_buffer);
        ggml_free(f16_ctx);
        ggml_ops_ext::release_ops_hook();
    }

    // 1x1 Conv1D F32 shortcut path (batch=2, bias).
    {
        constexpr int64_t in_c = 64;
        constexpr int64_t out_c = 128;
        constexpr int64_t len = 32;
        constexpr int64_t batch = 2;

        std::vector<float> w_1x1(static_cast<size_t>(in_c * out_c));
        std::vector<float> x_1x1(static_cast<size_t>(len * in_c * batch));
        std::vector<float> b_1x1(static_cast<size_t>(out_c));
        fill_random(w_1x1.data(), w_1x1.size(), -0.5f, 0.5f);
        fill_random(x_1x1.data(), x_1x1.size(), -1.0f, 1.0f);
        fill_random(b_1x1.data(), b_1x1.size(), -0.5f, 0.5f);

        std::vector<float> ref_1x1(static_cast<size_t>(len * out_c * batch), 0.0f);
        for (int64_t n = 0; n < batch; ++n) {
            for (int64_t oc = 0; oc < out_c; ++oc) {
                const float bias_val = b_1x1[static_cast<size_t>(oc)];
                for (int64_t t = 0; t < len; ++t) {
                    float sum = bias_val;
                    for (int64_t ic = 0; ic < in_c; ++ic) {
                        const size_t x_idx = static_cast<size_t>(t + len * (ic + in_c * n));
                        const size_t w_idx = static_cast<size_t>(ic + in_c * oc);
                        sum += x_1x1[x_idx] * w_1x1[w_idx];
                    }
                    const size_t dst_idx = static_cast<size_t>(t + len * (oc + out_c * n));
                    ref_1x1[dst_idx] = sum;
                }
            }
        }

        ggml_context* c1_ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
        ggml_tensor* c1w = ggml_new_tensor_3d(c1_ctx, GGML_TYPE_F32, 1, in_c, out_c);
        ggml_tensor* c1x = ggml_new_tensor_3d(c1_ctx, GGML_TYPE_F32, len, in_c, batch);
        ggml_tensor* c1b = ggml_new_tensor_1d(c1_ctx, GGML_TYPE_F32, out_c);
        ggml_ops_ext::acquire_ops_hook();
        ggml_tensor* c1dst = ggml_ops_conv_1d(c1_ctx, c1w, c1x, 1, 0, 1, 1, backend, c1b);
        ggml_backend_buffer_t c1_buffer = ggml_backend_alloc_ctx_tensors(c1_ctx, backend);
        set_tensor_data(c1w, w_1x1.data(), w_1x1.size());
        set_tensor_data(c1x, x_1x1.data(), x_1x1.size());
        set_tensor_data(c1b, b_1x1.data(), b_1x1.size());

        ggml_cgraph* c1_graph = ggml_new_graph(c1_ctx);
        ggml_build_forward_expand(c1_graph, c1dst);
        ggml_ops_ext::ops_backend_graph_compute(backend, c1_graph);

        std::vector<float> out_1x1(ref_1x1.size());
        get_tensor_data(c1dst, out_1x1.data(), out_1x1.size());
        verify_results(
            "Conv1D 1x1 Shortcut (C64 K128 W32 B2 Bias) F32 (" + backend_name + ")",
            ref_1x1.data(), out_1x1.data(), out_1x1.size(), 2e-3f);

        ggml_backend_buffer_free(c1_buffer);
        ggml_free(c1_ctx);
        ggml_ops_ext::release_ops_hook();
    }
}

void run_grouped_conv_transpose_1d_test(ggml_backend_t backend, const std::string& backend_name) {
    struct test_case {
        const char* name;
        int64_t input_channels;
        int64_t groups;
        int64_t output_channels_per_group;
        int64_t batch;
    };

    constexpr int64_t kernel = 5;
    constexpr int64_t input_length = 17;
    constexpr int stride = 2;
    constexpr int padding = 2;
    constexpr int dilation = 2;
    constexpr int64_t output_length =
        (input_length - 1) * stride - 2 * padding + dilation * (kernel - 1) + 1;

    for (const test_case& tc : {
            test_case{"Depthwise", 12, 12, 1, 1},
            test_case{"Grouped", 8, 4, 3, 1},
            // Large depthwise transposed conv (groups=512, k=5, B=2, bias):
            // must use the single-kernel depthwise path, not 512 per-group submits.
            test_case{"Depthwise groups512 k5 B2 bias", 512, 512, 1, 2},
            // Depthwise multiplier (K == m * C): two output channels per group.
            test_case{"Depthwise multiplier x2 B2 bias", 16, 16, 2, 2},
        }) {
        const int64_t input_channels_per_group = tc.input_channels / tc.groups;
        const int64_t output_channels = tc.output_channels_per_group * tc.groups;
        std::vector<float> weights(kernel * tc.output_channels_per_group * tc.input_channels);
        std::vector<float> input(input_length * tc.input_channels * tc.batch);
        std::vector<float> bias(output_channels);
        fill_random(weights.data(), weights.size());
        fill_random(input.data(), input.size());
        fill_random(bias.data(), bias.size());

        std::vector<float> reference(output_length * output_channels * tc.batch, 0.0f);
        for (int64_t b = 0; b < tc.batch; ++b) {
            for (int64_t group = 0; group < tc.groups; ++group) {
                for (int64_t local_oc = 0; local_oc < tc.output_channels_per_group; ++local_oc) {
                    const int64_t oc = group * tc.output_channels_per_group + local_oc;
                    for (int64_t ow = 0; ow < output_length; ++ow) {
                        float sum = bias[oc];
                        for (int64_t local_ic = 0; local_ic < input_channels_per_group; ++local_ic) {
                            const int64_t ic = group * input_channels_per_group + local_ic;
                            for (int64_t kw = 0; kw < kernel; ++kw) {
                                const int64_t iw_stride = ow + padding - kw * dilation;
                                if (iw_stride >= 0 && iw_stride % stride == 0) {
                                    const int64_t iw = iw_stride / stride;
                                    if (iw < input_length) {
                                        const size_t weight_index = kw + kernel * (local_oc + tc.output_channels_per_group * ic);
                                        const size_t input_index = iw + input_length * (ic + tc.input_channels * b);
                                        sum += input[input_index] * weights[weight_index];
                                    }
                                }
                            }
                        }
                        reference[ow + output_length * (oc + output_channels * b)] = sum;
                    }
                }
            }
        }

        ggml_context* ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
        ggml_tensor* w = ggml_new_tensor_3d(
            ctx, GGML_TYPE_F32, kernel, tc.output_channels_per_group, tc.input_channels);
        ggml_tensor* x = ggml_new_tensor_3d(
            ctx, GGML_TYPE_F32, input_length, tc.input_channels, tc.batch);
        ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, output_channels);
        ggml_ops_ext::acquire_ops_hook();
        ggml_tensor* dst = ggml_ops_conv_transpose_1d(
            ctx, w, x, stride, padding, dilation, tc.groups, backend, b);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        set_tensor_data(w, weights.data(), weights.size());
        set_tensor_data(x, input.data(), input.size());
        set_tensor_data(b, bias.data(), bias.size());

        ggml_cgraph* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, dst);
        ggml_ops_ext::ops_backend_graph_compute(backend, graph);

        std::vector<float> output(reference.size());
        get_tensor_data(dst, output.data(), output.size());
        verify_results(
            std::string(tc.name) + " ConvTranspose1D F32 (" + backend_name + ")",
            reference.data(), output.data(), output.size(), 1e-4f);

        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_ops_ext::release_ops_hook();
    }
}

// Grouped (non-depthwise) Conv1d: groups=32, C_in=64, C_out=96, k=3, B=2, bias.
// The per-group channel counts are tiny (2 in, 3 out) so this also covers the
// small-shape grouped GEMM fallback; the larger g4/g32 cases cover the
// strided batched GEMM path.
void run_grouped_conv_1d_test(ggml_backend_t backend, const std::string& backend_name) {
    struct test_case {
        const char* name;
        int64_t input_channels;
        int64_t groups;
        int64_t output_channels_per_group;
        int64_t kernel;
        int64_t batch;
    };
    constexpr int64_t input_length = 16;
    constexpr int stride = 1;
    constexpr int padding = 1;
    constexpr int dilation = 1;

    for (const test_case& tc : {
            test_case{"Grouped g32 c64->96 k3 B2 bias", 64, 32, 3, 3, 2},
            test_case{"Grouped g4 c64->64 k3 B2 bias", 64, 4, 16, 3, 2},
            test_case{"Grouped g32 c2048->3072 k3 B2 bias", 2048, 32, 96, 3, 2},
        }) {
        const int64_t C_in_group = tc.input_channels / tc.groups;
        const int64_t output_channels = tc.output_channels_per_group * tc.groups;
        const int64_t output_length =
            (input_length + 2 * padding - dilation * (tc.kernel - 1) - 1) / stride + 1;

        std::vector<float> weights(static_cast<size_t>(tc.kernel) * C_in_group * output_channels);
        std::vector<float> input(static_cast<size_t>(input_length) * tc.input_channels * tc.batch);
        std::vector<float> bias(static_cast<size_t>(output_channels));
        fill_random(weights.data(), weights.size());
        fill_random(input.data(), input.size());
        fill_random(bias.data(), bias.size());

        std::vector<float> reference(static_cast<size_t>(output_length) * output_channels * tc.batch, 0.0f);
        for (int64_t b = 0; b < tc.batch; ++b) {
            for (int64_t oc = 0; oc < output_channels; ++oc) {
                const int64_t group = oc / tc.output_channels_per_group;
                for (int64_t ow = 0; ow < output_length; ++ow) {
                    float sum = bias[static_cast<size_t>(oc)];
                    for (int64_t local_ic = 0; local_ic < C_in_group; ++local_ic) {
                        const int64_t ic = group * C_in_group + local_ic;
                        for (int64_t kw = 0; kw < tc.kernel; ++kw) {
                            const int64_t iw = ow * stride - padding + kw * dilation;
                            if (iw >= 0 && iw < input_length) {
                                const size_t weight_index =
                                    static_cast<size_t>(kw) + tc.kernel * (local_ic + C_in_group * oc);
                                const size_t input_index =
                                    static_cast<size_t>(iw) + input_length * (ic + tc.input_channels * b);
                                sum += input[input_index] * weights[weight_index];
                            }
                        }
                    }
                    reference[static_cast<size_t>(ow) + output_length * (oc + output_channels * b)] = sum;
                }
            }
        }

        ggml_context* ctx = ggml_init({32 * 1024 * 1024, nullptr, true});
        ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.kernel, C_in_group, output_channels);
        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input_length, tc.input_channels, tc.batch);
        ggml_tensor* b_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, output_channels);
        ggml_ops_ext::acquire_ops_hook();
        ggml_tensor* dst = ggml_ops_conv_1d(ctx, w, x, stride, padding, dilation, tc.groups, backend, b_t);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        set_tensor_data(w, weights.data(), weights.size());
        set_tensor_data(x, input.data(), input.size());
        set_tensor_data(b_t, bias.data(), bias.size());

        ggml_cgraph* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, dst);
        ggml_ops_ext::ops_backend_graph_compute(backend, graph);

        std::vector<float> output(reference.size());
        get_tensor_data(dst, output.data(), output.size());
        verify_results(std::string(tc.name) + " Conv1D F32 (" + backend_name + ")",
                       reference.data(), output.data(), output.size(), 1e-4f);

        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_ops_ext::release_ops_hook();
    }
}

// Grouped ConvTranspose1d k=3 cases: groups=32, C_in=64, C_out=96, B=2, bias.
void run_grouped_conv_transpose_1d_k3_test(ggml_backend_t backend, const std::string& backend_name) {
    struct test_case {
        const char* name;
        int64_t input_channels;
        int64_t groups;
        int64_t output_channels_per_group;
        int64_t kernel;
        int64_t batch;
    };
    constexpr int64_t input_length = 8;
    constexpr int stride = 1;
    constexpr int padding = 1;
    constexpr int dilation = 1;

    for (const test_case& tc : {
            test_case{"Grouped g32 c64->96 k3 B2 bias", 64, 32, 3, 3, 2},
            test_case{"Grouped g4 c64->64 k3 B2 bias", 64, 4, 16, 3, 2},
            test_case{"Grouped g32 c2048->3072 k3 B2 bias", 2048, 32, 96, 3, 2},
        }) {
        const int64_t input_channels_per_group = tc.input_channels / tc.groups;
        const int64_t output_channels = tc.output_channels_per_group * tc.groups;
        const int64_t output_length =
            (input_length - 1) * stride - 2 * padding + dilation * (tc.kernel - 1) + 1;

        std::vector<float> weights(static_cast<size_t>(tc.kernel) * tc.output_channels_per_group * tc.input_channels);
        std::vector<float> input(static_cast<size_t>(input_length) * tc.input_channels * tc.batch);
        std::vector<float> bias(static_cast<size_t>(output_channels));
        fill_random(weights.data(), weights.size());
        fill_random(input.data(), input.size());
        fill_random(bias.data(), bias.size());

        std::vector<float> reference(static_cast<size_t>(output_length) * output_channels * tc.batch, 0.0f);
        for (int64_t b = 0; b < tc.batch; ++b) {
            for (int64_t group = 0; group < tc.groups; ++group) {
                for (int64_t local_oc = 0; local_oc < tc.output_channels_per_group; ++local_oc) {
                    const int64_t oc = group * tc.output_channels_per_group + local_oc;
                    for (int64_t ow = 0; ow < output_length; ++ow) {
                        float sum = bias[static_cast<size_t>(oc)];
                        for (int64_t local_ic = 0; local_ic < input_channels_per_group; ++local_ic) {
                            const int64_t ic = group * input_channels_per_group + local_ic;
                            for (int64_t kw = 0; kw < tc.kernel; ++kw) {
                                const int64_t iw_stride = ow + padding - kw * dilation;
                                if (iw_stride >= 0 && iw_stride % stride == 0) {
                                    const int64_t iw = iw_stride / stride;
                                    if (iw < input_length) {
                                        const size_t weight_index =
                                            static_cast<size_t>(kw) + tc.kernel * (local_oc + tc.output_channels_per_group * ic);
                                        const size_t input_index =
                                            static_cast<size_t>(iw) + input_length * (ic + tc.input_channels * b);
                                        sum += input[input_index] * weights[weight_index];
                                    }
                                }
                            }
                        }
                        reference[static_cast<size_t>(ow) + output_length * (oc + output_channels * b)] = sum;
                    }
                }
            }
        }

        ggml_context* ctx = ggml_init({32 * 1024 * 1024, nullptr, true});
        ggml_tensor* w = ggml_new_tensor_3d(
            ctx, GGML_TYPE_F32, tc.kernel, tc.output_channels_per_group, tc.input_channels);
        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input_length, tc.input_channels, tc.batch);
        ggml_tensor* b_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, output_channels);
        ggml_ops_ext::acquire_ops_hook();
        ggml_tensor* dst = ggml_ops_conv_transpose_1d(
            ctx, w, x, stride, padding, dilation, tc.groups, backend, b_t);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        set_tensor_data(w, weights.data(), weights.size());
        set_tensor_data(x, input.data(), input.size());
        set_tensor_data(b_t, bias.data(), bias.size());

        ggml_cgraph* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, dst);
        ggml_ops_ext::ops_backend_graph_compute(backend, graph);

        std::vector<float> output(reference.size());
        get_tensor_data(dst, output.data(), output.size());
        verify_results(std::string(tc.name) + " ConvTranspose1D F32 (" + backend_name + ")",
                       reference.data(), output.data(), output.size(), 1e-4f);

        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_ops_ext::release_ops_hook();
    }
}

// Quantized grouped Conv1d (Q4_0 / Q8_0): groups=32, C_in_group=64,
// C_out_group=96, k=3, B=2, bias.
void run_grouped_conv_1d_quantized_test(ggml_backend_t backend, const std::string& backend_name) {
    constexpr int64_t groups = 32;
    constexpr int64_t C_in_group = 64;
    constexpr int64_t C_out_group = 96;
    constexpr int64_t kernel = 3;
    constexpr int64_t batch = 2;
    constexpr int64_t input_length = 16;
    constexpr int stride = 1;
    constexpr int padding = 1;
    constexpr int dilation = 1;
    const int64_t input_channels = groups * C_in_group;
    const int64_t output_channels = groups * C_out_group;
    const int64_t output_length =
        (input_length + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1;

    for (ggml_type qtype : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        std::vector<float> weights(static_cast<size_t>(C_in_group) * kernel * output_channels);
        std::vector<float> input(static_cast<size_t>(input_length) * input_channels * batch);
        std::vector<float> bias(static_cast<size_t>(output_channels));
        fill_random(weights.data(), weights.size());
        fill_random(input.data(), input.size());
        fill_random(bias.data(), bias.size());

        const int64_t rows = kernel * output_channels;
        const size_t row_bytes = ggml_row_size(qtype, C_in_group);
        std::vector<uint8_t> quantized(row_bytes * static_cast<size_t>(rows));
        const size_t written = ggml_quantize_chunk(qtype, weights.data(), quantized.data(), 0, rows,
                                                   C_in_group, nullptr);
        if (written != quantized.size()) {
            std::cout << "  quantize failed for " << ggml_type_name(qtype) << "\n";
            g_all_passed = false;
            continue;
        }
        std::vector<float> decoded(weights.size());
        const ggml_type_traits* traits = ggml_get_type_traits(qtype);
        for (int64_t r = 0; r < rows; ++r) {
            traits->to_float(quantized.data() + static_cast<size_t>(r) * row_bytes,
                             decoded.data() + static_cast<size_t>(r) * C_in_group, C_in_group);
        }

        std::vector<float> reference(static_cast<size_t>(output_length) * output_channels * batch, 0.0f);
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t oc = 0; oc < output_channels; ++oc) {
                const int64_t group = oc / C_out_group;
                for (int64_t ow = 0; ow < output_length; ++ow) {
                    float sum = bias[static_cast<size_t>(oc)];
                    for (int64_t local_ic = 0; local_ic < C_in_group; ++local_ic) {
                        const int64_t ic = group * C_in_group + local_ic;
                        for (int64_t kw = 0; kw < kernel; ++kw) {
                            const int64_t iw = ow * stride - padding + kw * dilation;
                            if (iw >= 0 && iw < input_length) {
                                const size_t weight_index =
                                    static_cast<size_t>(local_ic) +
                                    static_cast<size_t>(C_in_group) * (kw + kernel * oc);
                                const size_t input_index =
                                    static_cast<size_t>(iw) + input_length * (ic + input_channels * b);
                                sum += input[input_index] * decoded[weight_index];
                            }
                        }
                    }
                    reference[static_cast<size_t>(ow) + output_length * (oc + output_channels * b)] = sum;
                }
            }
        }

        ggml_context* ctx = ggml_init({32 * 1024 * 1024, nullptr, true});
        ggml_tensor* w = ggml_new_tensor_3d(ctx, qtype, C_in_group, kernel, output_channels);
        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input_length, input_channels, batch);
        ggml_tensor* b_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, output_channels);
        ggml_ops_ext::acquire_ops_hook();
        ggml_tensor* dst = ggml_ops_conv_1d(ctx, w, x, stride, padding, dilation, groups, backend, b_t);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(w, quantized.data(), 0, quantized.size());
        set_tensor_data(x, input.data(), input.size());
        set_tensor_data(b_t, bias.data(), bias.size());

        ggml_cgraph* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, dst);
        ggml_ops_ext::ops_backend_graph_compute(backend, graph);

        std::vector<float> output(reference.size());
        get_tensor_data(dst, output.data(), output.size());
        verify_results(std::string("Grouped g32 quant ") + ggml_type_name(qtype) +
                           " Conv1D F32 (" + backend_name + ")",
                       reference.data(), output.data(), output.size(), 5e-2f);

        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_ops_ext::release_ops_hook();
    }
}

void run_conv_1d_test(ggml_backend_t backend, ggml_backend_t cpu_backend, const std::string& backend_name, ggml_type w_type, ggml_type x_type) {
    for (int64_t C_out : {1, 3, 4, 15, 512}) {
        for (int stride : {1, 2}) {
            for (int dilation : {1, 2}) {
                for (int padding : {0, 1, 2}) {
                    for (int64_t batch : {1, 2}) {
                        int64_t kW = 5;
                        int64_t C_in = 128; // Smaller C_in for faster verification
                        int64_t L_in = 100;

                        int64_t L_out = (L_in + 2 * padding - dilation * (kW - 1) - 1) / stride + 1;
                        if (L_out <= 0) continue;

                        size_t w_count = kW * C_in * C_out;
                        size_t x_count = L_in * C_in * batch;
                        size_t dst_count = L_out * C_out * batch;

                    std::vector<float> w_host(w_count);
                    std::vector<float> x_host(x_count);
                    std::vector<float> bias_host(C_out);
                    fill_random(w_host.data(), w_count);
                    fill_random(x_host.data(), x_count);
                    fill_random(bias_host.data(), C_out);

                    std::string w_prec = (w_type == GGML_TYPE_F32) ? "w:F32" : "w:F16";
                    std::string x_prec = (x_type == GGML_TYPE_F32) ? "x:F32" : "x:F16";

                    // 1. Reference (always computed on CPU backend; w_ref must be F16 for CPU ggml_conv_1d compatibility)
                    struct ggml_init_params ref_params = { 128 * 1024 * 1024, nullptr, true };
                    struct ggml_context* ctx_ref = ggml_init(ref_params);
                    struct ggml_tensor* w_ref = ggml_new_tensor_3d(ctx_ref, GGML_TYPE_F16, kW, C_in, C_out);
                    struct ggml_tensor* x_ref = ggml_new_tensor_3d(ctx_ref, GGML_TYPE_F32, L_in, C_in, batch);
                    struct ggml_tensor* bias_ref = ggml_new_tensor_1d(ctx_ref, GGML_TYPE_F32, C_out);
                    struct ggml_tensor* dst_ref = ggml_ops_conv_1d(ctx_ref, w_ref, x_ref, stride, padding, dilation, 1, nullptr, bias_ref);

                    ggml_backend_buffer_t ref_buffer = ggml_backend_alloc_ctx_tensors(ctx_ref, cpu_backend);
                    set_tensor_data(w_ref, w_host.data(), w_count);
                    set_tensor_data(x_ref, x_host.data(), x_count);
                    set_tensor_data(bias_ref, bias_host.data(), C_out);

                    struct ggml_cgraph* graph_ref = ggml_new_graph(ctx_ref);
                    ggml_build_forward_expand(graph_ref, dst_ref);
                    ggml_backend_graph_compute(cpu_backend, graph_ref);

                    std::vector<float> output_ref(dst_count);
                    get_tensor_data(dst_ref, output_ref.data(), dst_count);

                    ggml_backend_buffer_free(ref_buffer);
                    ggml_free(ctx_ref);

                    // 2. Test (Optimized target backend custom op)
                    struct ggml_init_params test_params = { 128 * 1024 * 1024, nullptr, true };
                    struct ggml_context* ctx_test = ggml_init(test_params);
                    struct ggml_tensor* w_test = ggml_new_tensor_3d(ctx_test, w_type, kW, C_in, C_out);
                    struct ggml_tensor* x_test = ggml_new_tensor_3d(ctx_test, x_type, L_in, C_in, batch);
                    struct ggml_tensor* bias_test = ggml_new_tensor_1d(ctx_test, GGML_TYPE_F32, C_out);

                    ggml_ops_ext::acquire_ops_hook();
                    struct ggml_tensor* dst_test = ggml_ops_conv_1d(ctx_test, w_test, x_test, stride, padding, dilation, 1, backend, bias_test);

                    ggml_backend_buffer_t test_buffer = ggml_backend_alloc_ctx_tensors(ctx_test, backend);
                    set_tensor_data(w_test, w_host.data(), w_count);
                    set_tensor_data(x_test, x_host.data(), x_count);
                    set_tensor_data(bias_test, bias_host.data(), C_out);

                    struct ggml_cgraph* graph_test = ggml_new_graph(ctx_test);
                    ggml_build_forward_expand(graph_test, dst_test);
                    ggml_backend_graph_compute(backend, graph_test); // Warmup

                    bool do_benchmark = (C_out == 512 && stride == 1 && dilation == 1 && padding == 0 && batch == 2 && x_type == GGML_TYPE_F32);
                    double base_avg_time_us = 0.0;
                    double opt_avg_time_us = 0.0;

                    if (do_benchmark) {
                        struct ggml_init_params base_params = { 128 * 1024 * 1024, nullptr, true };
                        struct ggml_context* ctx_base = ggml_init(base_params);
                        struct ggml_tensor* w_base = ggml_new_tensor_3d(ctx_base, GGML_TYPE_F16, kW, C_in, C_out); // CPU requires F16 weights
                        struct ggml_tensor* x_base = ggml_new_tensor_3d(ctx_base, x_type, L_in, C_in, batch);
                        struct ggml_tensor* bias_base = ggml_new_tensor_1d(ctx_base, GGML_TYPE_F32, C_out);
                        struct ggml_tensor* dst_base = ggml_ops_conv_1d(ctx_base, w_base, x_base, stride, padding, dilation, 1, nullptr, bias_base);

                        ggml_backend_buffer_t base_buffer = ggml_backend_alloc_ctx_tensors(ctx_base, cpu_backend);
                        set_tensor_data(w_base, w_host.data(), w_count);
                        set_tensor_data(x_base, x_host.data(), x_count);
                        set_tensor_data(bias_base, bias_host.data(), C_out);

                        struct ggml_cgraph* graph_base = ggml_new_graph(ctx_base);
                        ggml_build_forward_expand(graph_base, dst_base);
                        ggml_backend_graph_compute(cpu_backend, graph_base); // Warmup

                        auto start_base = std::chrono::high_resolution_clock::now();
                        int iterations = 10;
                        for (int i = 0; i < iterations; ++i) {
                            ggml_backend_graph_compute(cpu_backend, graph_base);
                        }
                        auto end_base = std::chrono::high_resolution_clock::now();
                        base_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_base - start_base).count() / (double)iterations;

                        ggml_backend_buffer_free(base_buffer);
                        ggml_free(ctx_base);

                        auto start_opt = std::chrono::high_resolution_clock::now();
                        for (int i = 0; i < iterations; ++i) {
                            ggml_backend_graph_compute(backend, graph_test);
                        }
                        auto end_opt = std::chrono::high_resolution_clock::now();
                        opt_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_opt - start_opt).count() / (double)iterations;
                    }

                    std::vector<float> output_test(dst_count);
                    get_tensor_data(dst_test, output_test.data(), dst_count);

                    float tolerance = 9e-2f; // Base tolerance is F16 weight precision since CPU reference weights are always F16
                    if (w_type == GGML_TYPE_F16 && x_type == GGML_TYPE_F16) {
                        tolerance = 3e-1f;
                    }

                    std::string test_name = "Conv 1D (C_out=" + std::to_string(C_out) + ",s=" + std::to_string(stride) + ",d=" + std::to_string(dilation) + ",p=" + std::to_string(padding) + ") (" + w_prec + "," + x_prec + ") (" + backend_name + ")";
                    verify_results(test_name, output_ref.data(), output_test.data(), dst_count, tolerance);

                    if (do_benchmark) {
                        std::cout << "    Baseline Exec Time:  " << base_avg_time_us << " us\n"
                                  << "    Optimized Exec Time: " << opt_avg_time_us << " us\n"
                                  << "    Speedup:             " << (base_avg_time_us / std::max(opt_avg_time_us, 0.001)) << "x" << std::endl;
                    }

                    ggml_backend_buffer_free(test_buffer);
                    ggml_free(ctx_test);
                    ggml_ops_ext::release_ops_hook();
                }
                }
            }
        }
    }
}

// 4. LayerNorm Test
void run_layernorm_test(ggml_backend_t backend, ggml_backend_t cpu_backend, const std::string& backend_name, ggml_type type) {
    int64_t ne0 = 1024;
    int64_t ne1 = 2048;
    int64_t ne2 = 1;
    float eps = 1e-5f;
    size_t count = ne0 * ne1 * ne2;
    size_t norm_count = ne0;

    std::vector<float> x_host(count);
    std::vector<float> gamma_host(norm_count);
    std::vector<float> beta_host(norm_count);
    fill_random(x_host.data(), count);
    fill_random(gamma_host.data(), norm_count, 0.5f, 1.5f);
    fill_random(beta_host.data(), norm_count, -0.5f, 0.5f);

    std::string prec_name = (type == GGML_TYPE_F32) ? "F32" : "F16";

    // Reference
    struct ggml_init_params ref_params = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_ref = ggml_init(ref_params);
    struct ggml_tensor* x_ref = ggml_new_tensor_3d(ctx_ref, type, ne0, ne1, ne2);
    struct ggml_tensor* gamma_ref = ggml_new_tensor_1d(ctx_ref, type, norm_count);
    struct ggml_tensor* beta_ref = ggml_new_tensor_1d(ctx_ref, type, norm_count);
    struct ggml_tensor* dst_ref = ggml_ops_layer_norm(ctx_ref, x_ref, gamma_ref, beta_ref, eps, nullptr);

    ggml_backend_buffer_t ref_buffer = ggml_backend_alloc_ctx_tensors(ctx_ref, cpu_backend);
    set_tensor_data(x_ref, x_host.data(), count);
    set_tensor_data(gamma_ref, gamma_host.data(), norm_count);
    set_tensor_data(beta_ref, beta_host.data(), norm_count);

    struct ggml_cgraph* graph_ref = ggml_new_graph(ctx_ref);
    ggml_build_forward_expand(graph_ref, dst_ref);
    ggml_backend_graph_compute(cpu_backend, graph_ref);

    std::vector<float> output_ref(count);
    get_tensor_data(dst_ref, output_ref.data(), count);

    ggml_backend_buffer_free(ref_buffer);
    ggml_free(ctx_ref);

    // Baseline (Target backend standard ops)
    struct ggml_init_params base_params = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_base = ggml_init(base_params);
    struct ggml_tensor* x_base = ggml_new_tensor_3d(ctx_base, type, ne0, ne1, ne2);
    struct ggml_tensor* gamma_base = ggml_new_tensor_1d(ctx_base, type, norm_count);
    struct ggml_tensor* beta_base = ggml_new_tensor_1d(ctx_base, type, norm_count);
    struct ggml_tensor* dst_base = ggml_ops_layer_norm(ctx_base, x_base, gamma_base, beta_base, eps, nullptr);

    ggml_backend_buffer_t base_buffer = ggml_backend_alloc_ctx_tensors(ctx_base, backend);
    set_tensor_data(x_base, x_host.data(), count);
    set_tensor_data(gamma_base, gamma_host.data(), norm_count);
    set_tensor_data(beta_base, beta_host.data(), norm_count);

    struct ggml_cgraph* graph_base = ggml_new_graph(ctx_base);
    ggml_build_forward_expand(graph_base, dst_base);
    ggml_backend_graph_compute(backend, graph_base); // Warmup

    auto start_base = std::chrono::high_resolution_clock::now();
    int iterations = 50;
    for (int i = 0; i < iterations; ++i) {
        ggml_backend_graph_compute(backend, graph_base);
    }
    auto end_base = std::chrono::high_resolution_clock::now();
    double base_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_base - start_base).count() / (double)iterations;

    get_tensor_data(dst_base, output_ref.data(), count); // overwrite output_ref to use base output for base verification if needed, but not required since ref is CPU F32

    ggml_backend_buffer_free(base_buffer);
    ggml_free(ctx_base);

    // Test (Optimized target backend custom op)
    struct ggml_init_params test_params = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_test = ggml_init(test_params);
    struct ggml_tensor* x_test = ggml_new_tensor_3d(ctx_test, type, ne0, ne1, ne2);
    struct ggml_tensor* gamma_test = ggml_new_tensor_1d(ctx_test, type, norm_count);
    struct ggml_tensor* beta_test = ggml_new_tensor_1d(ctx_test, type, norm_count);

    ggml_ops_ext::acquire_ops_hook();
    struct ggml_tensor* dst_test = ggml_ops_layer_norm(ctx_test, x_test, gamma_test, beta_test, eps, backend);

    ggml_backend_buffer_t test_buffer = ggml_backend_alloc_ctx_tensors(ctx_test, backend);
    set_tensor_data(x_test, x_host.data(), count);
    set_tensor_data(gamma_test, gamma_host.data(), norm_count);
    set_tensor_data(beta_test, beta_host.data(), norm_count);

    struct ggml_cgraph* graph_test = ggml_new_graph(ctx_test);
    ggml_build_forward_expand(graph_test, dst_test);
    ggml_backend_graph_compute(backend, graph_test); // Warmup

    auto start_opt = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        ggml_backend_graph_compute(backend, graph_test);
    }
    auto end_opt = std::chrono::high_resolution_clock::now();
    double opt_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_opt - start_opt).count() / (double)iterations;

    std::vector<float> output_test(count);
    get_tensor_data(dst_test, output_test.data(), count);

    float tolerance = (type == GGML_TYPE_F32) ? 1e-4f : 1e-2f;
    verify_results("LayerNorm (" + prec_name + ") (" + backend_name + ")", output_ref.data(), output_test.data(), count, tolerance);
    std::cout << "    Baseline Exec Time:  " << base_avg_time_us << " us\n"
              << "    Optimized Exec Time: " << opt_avg_time_us << " us\n"
              << "    Speedup:             " << (base_avg_time_us / std::max(opt_avg_time_us, 0.001)) << "x" << std::endl;

    ggml_backend_buffer_free(test_buffer);
    ggml_free(ctx_test);
    ggml_ops_ext::release_ops_hook();
}

// 5. Double Swish Test
void run_double_swish_test(ggml_backend_t backend, ggml_backend_t cpu_backend, const std::string& backend_name, ggml_type type) {
    int64_t ne0 = 2048;
    int64_t ne1 = 1024;
    int64_t ne2 = 1;
    size_t count = ne0 * ne1 * ne2;

    std::vector<float> input_host(count);
    fill_random(input_host.data(), count);

    std::string prec_name = (type == GGML_TYPE_F32) ? "F32" : "F16";

    // Reference
    struct ggml_init_params ref_params = { 4 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_ref = ggml_init(ref_params);
    struct ggml_tensor* x_ref = ggml_new_tensor_3d(ctx_ref, type, ne0, ne1, ne2);
    struct ggml_tensor* dst_ref = ggml_ops_double_swish(ctx_ref, x_ref, nullptr);

    ggml_backend_buffer_t ref_buffer = ggml_backend_alloc_ctx_tensors(ctx_ref, cpu_backend);
    set_tensor_data(x_ref, input_host.data(), count);

    struct ggml_cgraph* graph_ref = ggml_new_graph(ctx_ref);
    ggml_build_forward_expand(graph_ref, dst_ref);
    ggml_backend_graph_compute(cpu_backend, graph_ref);

    std::vector<float> output_ref(count);
    get_tensor_data(dst_ref, output_ref.data(), count);

    ggml_backend_buffer_free(ref_buffer);
    ggml_free(ctx_ref);

    // Baseline (Target backend standard ops)
    struct ggml_init_params base_params = { 4 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_base = ggml_init(base_params);
    struct ggml_tensor* x_base = ggml_new_tensor_3d(ctx_base, type, ne0, ne1, ne2);
    struct ggml_tensor* dst_base = ggml_ops_double_swish(ctx_base, x_base, nullptr);

    ggml_backend_buffer_t base_buffer = ggml_backend_alloc_ctx_tensors(ctx_base, backend);
    set_tensor_data(x_base, input_host.data(), count);

    struct ggml_cgraph* graph_base = ggml_new_graph(ctx_base);
    ggml_build_forward_expand(graph_base, dst_base);
    ggml_backend_graph_compute(backend, graph_base); // Warmup

    auto start_base = std::chrono::high_resolution_clock::now();
    int iterations = 100;
    for (int i = 0; i < iterations; ++i) {
        ggml_backend_graph_compute(backend, graph_base);
    }
    auto end_base = std::chrono::high_resolution_clock::now();
    double base_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_base - start_base).count() / (double)iterations;

    ggml_backend_buffer_free(base_buffer);
    ggml_free(ctx_base);

    // Test (Optimized target backend custom op)
    struct ggml_init_params test_params = { 4 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_test = ggml_init(test_params);
    struct ggml_tensor* x_test = ggml_new_tensor_3d(ctx_test, type, ne0, ne1, ne2);

    ggml_ops_ext::acquire_ops_hook();
    struct ggml_tensor* dst_test = ggml_ops_double_swish(ctx_test, x_test, backend);

    ggml_backend_buffer_t test_buffer = ggml_backend_alloc_ctx_tensors(ctx_test, backend);
    set_tensor_data(x_test, input_host.data(), count);

    struct ggml_cgraph* graph_test = ggml_new_graph(ctx_test);
    ggml_build_forward_expand(graph_test, dst_test);
    ggml_backend_graph_compute(backend, graph_test); // Warmup

    auto start_opt = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        ggml_backend_graph_compute(backend, graph_test);
    }
    auto end_opt = std::chrono::high_resolution_clock::now();
    double opt_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_opt - start_opt).count() / (double)iterations;

    std::vector<float> output_test(count);
    get_tensor_data(dst_test, output_test.data(), count);

    float tolerance = (type == GGML_TYPE_F32) ? 1e-4f : 1e-2f;
    verify_results("Double Swish (" + prec_name + ") (" + backend_name + ")", output_ref.data(), output_test.data(), count, tolerance);
    std::cout << "    Baseline Exec Time:  " << base_avg_time_us << " us\n"
              << "    Optimized Exec Time: " << opt_avg_time_us << " us\n"
              << "    Speedup:             " << (base_avg_time_us / std::max(opt_avg_time_us, 0.001)) << "x" << std::endl;

    ggml_backend_buffer_free(test_buffer);
    ggml_free(ctx_test);
    ggml_ops_ext::release_ops_hook();
}

void run_attention_test(ggml_backend_t backend, ggml_backend_t cpu_backend, const std::string& backend_name) {
    int64_t head_dim = 64;
    int64_t n_heads_q = 8;
    int64_t n_heads_kv = 8;
    int64_t seq_len_q = 100;
    int64_t seq_len_kv = 100;
    int64_t batch = 1;
    float scale = 0.125f;

    size_t q_count = head_dim * n_heads_q * seq_len_q * batch;
    size_t k_count = head_dim * n_heads_kv * seq_len_kv * batch;
    size_t v_count = head_dim * n_heads_kv * seq_len_kv * batch;
    size_t bias_count = seq_len_kv * seq_len_q * n_heads_q * batch;
    size_t dst_count = head_dim * n_heads_q * seq_len_q * batch;

    std::vector<float> q_host(q_count);
    std::vector<float> k_host(k_count);
    std::vector<float> v_host(v_count);
    std::vector<float> bias_host(bias_count);

    fill_random(q_host.data(), q_count);
    fill_random(k_host.data(), k_count);
    fill_random(v_host.data(), v_count);
    fill_random(bias_host.data(), bias_count, -0.5f, 0.5f);

    // 1. Reference (using GGUF fallback subgraph, which is 100% correct, running on cpu_backend)
    struct ggml_init_params ref_params = { 128 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_ref = ggml_init(ref_params);
    struct ggml_tensor* q_ref = ggml_new_tensor_3d(ctx_ref, GGML_TYPE_F32, head_dim, seq_len_q, n_heads_q);
    struct ggml_tensor* k_ref = ggml_new_tensor_3d(ctx_ref, GGML_TYPE_F32, head_dim, seq_len_kv, n_heads_kv);
    struct ggml_tensor* v_ref = ggml_new_tensor_3d(ctx_ref, GGML_TYPE_F32, head_dim, seq_len_kv, n_heads_kv);
    struct ggml_tensor* bias_ref = ggml_new_tensor_3d(ctx_ref, GGML_TYPE_F32, seq_len_kv, seq_len_q, n_heads_q);
    
    struct ggml_tensor* attn_w_ref = ggml_new_tensor_3d(ctx_ref, GGML_TYPE_F32, seq_len_kv, seq_len_q, n_heads_q);
    
    // We pass nullptr for backend to trigger fallback path
    struct ggml_tensor* dst_ref = ggml_ops_attention(ctx_ref, q_ref, k_ref, v_ref, bias_ref, attn_w_ref, scale, -1, nullptr);

    ggml_backend_buffer_t ref_buffer = ggml_backend_alloc_ctx_tensors(ctx_ref, cpu_backend);
    set_tensor_data(q_ref, q_host.data(), q_count);
    set_tensor_data(k_ref, k_host.data(), k_count);
    set_tensor_data(v_ref, v_host.data(), v_count);
    set_tensor_data(bias_ref, bias_host.data(), bias_count);
    struct ggml_cgraph* graph_ref = ggml_new_graph(ctx_ref);
    ggml_build_forward_expand(graph_ref, dst_ref);
    ggml_backend_graph_compute(cpu_backend, graph_ref);

    std::vector<float> output_ref(dst_count);
    get_tensor_data(dst_ref, output_ref.data(), dst_count);

    std::vector<float> weights_ref(bias_count);
    get_tensor_data(attn_w_ref, weights_ref.data(), bias_count);

    ggml_backend_buffer_free(ref_buffer);
    ggml_free(ctx_ref);

    // 2. Baseline (Using GGUF fallback subgraph, but timed on target backend)
    struct ggml_init_params base_params = { 128 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_base = ggml_init(base_params);
    struct ggml_tensor* q_base = ggml_new_tensor_3d(ctx_base, GGML_TYPE_F32, head_dim, seq_len_q, n_heads_q);
    struct ggml_tensor* k_base = ggml_new_tensor_3d(ctx_base, GGML_TYPE_F32, head_dim, seq_len_kv, n_heads_kv);
    struct ggml_tensor* v_base = ggml_new_tensor_3d(ctx_base, GGML_TYPE_F32, head_dim, seq_len_kv, n_heads_kv);
    struct ggml_tensor* bias_base = ggml_new_tensor_3d(ctx_base, GGML_TYPE_F32, seq_len_kv, seq_len_q, n_heads_q);
    
    // Pass nullptr to force fallback path on target backend
    struct ggml_tensor* dst_base = ggml_ops_attention(ctx_base, q_base, k_base, v_base, bias_base, nullptr, scale, -1, nullptr);

    ggml_backend_buffer_t base_buffer = ggml_backend_alloc_ctx_tensors(ctx_base, backend);
    set_tensor_data(q_base, q_host.data(), q_count);
    set_tensor_data(k_base, k_host.data(), k_count);
    set_tensor_data(v_base, v_host.data(), v_count);
    set_tensor_data(bias_base, bias_host.data(), bias_count);

    struct ggml_cgraph* graph_base = ggml_new_graph(ctx_base);
    ggml_build_forward_expand(graph_base, dst_base);
    ggml_backend_graph_compute(backend, graph_base); // Warmup

    auto start_base = std::chrono::high_resolution_clock::now();
    int iterations = 50;
    for (int i = 0; i < iterations; ++i) {
        ggml_backend_graph_compute(backend, graph_base);
    }
    auto end_base = std::chrono::high_resolution_clock::now();
    double base_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_base - start_base).count() / (double)iterations;

    ggml_backend_buffer_free(base_buffer);
    ggml_free(ctx_base);

    // 3. Test (Using optimized target backend custom handler)
    struct ggml_init_params test_params = { 128 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_test = ggml_init(test_params);
    struct ggml_tensor* q_test = ggml_new_tensor_3d(ctx_test, GGML_TYPE_F32, head_dim, seq_len_q, n_heads_q);
    struct ggml_tensor* k_test = ggml_new_tensor_3d(ctx_test, GGML_TYPE_F32, head_dim, seq_len_kv, n_heads_kv);
    struct ggml_tensor* v_test = ggml_new_tensor_3d(ctx_test, GGML_TYPE_F32, head_dim, seq_len_kv, n_heads_kv);
    struct ggml_tensor* bias_test = ggml_new_tensor_3d(ctx_test, GGML_TYPE_F32, seq_len_kv, seq_len_q, n_heads_q);
    struct ggml_tensor* attn_w_test = ggml_new_tensor_3d(ctx_test, GGML_TYPE_F32, seq_len_kv, seq_len_q, n_heads_q);

    ggml_ops_ext::acquire_ops_hook();
    // Pass backend to trigger custom handler! Also test optional attn_w writing!
    struct ggml_tensor* dst_test = ggml_ops_attention(ctx_test, q_test, k_test, v_test, bias_test, attn_w_test, scale, -1, backend);

    ggml_backend_buffer_t test_buffer = ggml_backend_alloc_ctx_tensors(ctx_test, backend);
    set_tensor_data(q_test, q_host.data(), q_count);
    set_tensor_data(k_test, k_host.data(), k_count);
    set_tensor_data(v_test, v_host.data(), v_count);
    set_tensor_data(bias_test, bias_host.data(), bias_count);

    struct ggml_cgraph* graph_test = ggml_new_graph(ctx_test);
    ggml_build_forward_expand(graph_test, dst_test);
    ggml_backend_graph_compute(backend, graph_test); // Warmup

    auto start_opt = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        ggml_backend_graph_compute(backend, graph_test);
    }
    auto end_opt = std::chrono::high_resolution_clock::now();
    double opt_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_opt - start_opt).count() / (double)iterations;

    std::vector<float> output_test(dst_count);
    get_tensor_data(dst_test, output_test.data(), dst_count);

    std::vector<float> weights_test(bias_count);
    get_tensor_data(attn_w_test, weights_test.data(), bias_count);

    std::cout << "\n=== DEBUG ATTENTION WEIGHTS (First 20 elements comparison) ===\n";
    for (int i = 0; i < 20; ++i) {
        std::cout << "  Weight Index [" << i << "]: Ref = " << weights_ref[i]
                  << ", Opt = " << weights_test[i] << "\n";
    }
    std::cout << "===================================================\n";

    std::cout << "\n=== DEBUG ATTENTION OUTPUTS (First 20 elements comparison) ===\n";
    for (int i = 0; i < 20; ++i) {
        std::cout << "  Output Index [" << i << "]: Ref = " << output_ref[i]
                  << ", Opt = " << output_test[i] << "\n";
    }
    std::cout << "===================================================\n";

    // Verify weights first
    bool weights_ok = verify_results("Attention Weights (F32) (" + backend_name + ")", weights_ref.data(), weights_test.data(), bias_count, 1e-3f);
    if (!weights_ok) {
        std::cout << "  Warning: Attention Weights verification failed! Checking final outputs anyway...\n";
    }

    // Verify results
    verify_results("Fused Attention (F32) (" + backend_name + ")", output_ref.data(), output_test.data(), dst_count, 1e-3f);
    std::cout << "    Baseline Exec Time:  " << base_avg_time_us << " us\n"
              << "    Optimized Exec Time: " << opt_avg_time_us << " us\n"
              << "    Speedup:             " << (base_avg_time_us / std::max(opt_avg_time_us, 0.001)) << "x" << std::endl;

    ggml_backend_buffer_free(test_buffer);
    ggml_free(ctx_test);
    ggml_ops_ext::release_ops_hook();
}

// 7. SnakeBeta Test
void run_snake_beta_test(ggml_backend_t backend, ggml_backend_t cpu_backend, const std::string& backend_name, ggml_type type) {
    int64_t seq_len = 256;
    int64_t channels = 512;
    size_t count = seq_len * channels;

    std::vector<float> input_host(count);
    std::vector<float> alpha_host(channels);
    std::vector<float> beta_host(channels);
    fill_random(input_host.data(), count, -2.0f, 2.0f);
    fill_random(alpha_host.data(), channels, 0.5f, 1.5f);
    fill_random(beta_host.data(), channels, 0.5f, 1.5f);

    std::string prec_name = (type == GGML_TYPE_F32) ? "F32" : "F16";

    // Reference
    struct ggml_init_params ref_params = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_ref = ggml_init(ref_params);
    struct ggml_tensor* x_ref = ggml_new_tensor_2d(ctx_ref, type, seq_len, channels);
    struct ggml_tensor* alpha_ref = ggml_new_tensor_1d(ctx_ref, type, channels);
    struct ggml_tensor* beta_ref = ggml_new_tensor_1d(ctx_ref, type, channels);
    struct ggml_tensor* dst_ref = ggml_ops_snake_beta(ctx_ref, x_ref, alpha_ref, beta_ref, nullptr);

    ggml_backend_buffer_t ref_buffer = ggml_backend_alloc_ctx_tensors(ctx_ref, cpu_backend);
    set_tensor_data(x_ref, input_host.data(), count);
    set_tensor_data(alpha_ref, alpha_host.data(), channels);
    set_tensor_data(beta_ref, beta_host.data(), channels);

    struct ggml_cgraph* graph_ref = ggml_new_graph(ctx_ref);
    ggml_build_forward_expand(graph_ref, dst_ref);
    ggml_backend_graph_compute(cpu_backend, graph_ref);

    std::vector<float> output_ref(count);
    get_tensor_data(dst_ref, output_ref.data(), count);

    ggml_backend_buffer_free(ref_buffer);
    ggml_free(ctx_ref);

    // Baseline (Target backend standard ops fallback)
    struct ggml_init_params base_params = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_base = ggml_init(base_params);
    struct ggml_tensor* x_base = ggml_new_tensor_2d(ctx_base, type, seq_len, channels);
    struct ggml_tensor* alpha_base = ggml_new_tensor_1d(ctx_base, type, channels);
    struct ggml_tensor* beta_base = ggml_new_tensor_1d(ctx_base, type, channels);
    struct ggml_tensor* dst_base = ggml_ops_snake_beta(ctx_base, x_base, alpha_base, beta_base, nullptr);

    ggml_backend_buffer_t base_buffer = ggml_backend_alloc_ctx_tensors(ctx_base, backend);
    set_tensor_data(x_base, input_host.data(), count);
    set_tensor_data(alpha_base, alpha_host.data(), channels);
    set_tensor_data(beta_base, beta_host.data(), channels);

    struct ggml_cgraph* graph_base = ggml_new_graph(ctx_base);
    ggml_build_forward_expand(graph_base, dst_base);
    ggml_backend_graph_compute(backend, graph_base); // Warmup

    auto start_base = std::chrono::high_resolution_clock::now();
    int iterations = 50;
    for (int i = 0; i < iterations; ++i) {
        ggml_backend_graph_compute(backend, graph_base);
    }
    auto end_base = std::chrono::high_resolution_clock::now();
    double base_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_base - start_base).count() / (double)iterations;

    ggml_backend_buffer_free(base_buffer);
    ggml_free(ctx_base);

    // Test (Optimized target backend custom op)
    struct ggml_init_params test_params = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context* ctx_test = ggml_init(test_params);
    struct ggml_tensor* x_test = ggml_new_tensor_2d(ctx_test, type, seq_len, channels);
    struct ggml_tensor* alpha_test = ggml_new_tensor_1d(ctx_test, type, channels);
    struct ggml_tensor* beta_test = ggml_new_tensor_1d(ctx_test, type, channels);

    ggml_ops_ext::acquire_ops_hook();
    struct ggml_tensor* dst_test = ggml_ops_snake_beta(ctx_test, x_test, alpha_test, beta_test, backend);

    ggml_backend_buffer_t test_buffer = ggml_backend_alloc_ctx_tensors(ctx_test, backend);
    set_tensor_data(x_test, input_host.data(), count);
    set_tensor_data(alpha_test, alpha_host.data(), channels);
    set_tensor_data(beta_test, beta_host.data(), channels);

    struct ggml_cgraph* graph_test = ggml_new_graph(ctx_test);
    ggml_build_forward_expand(graph_test, dst_test);
    ggml_backend_graph_compute(backend, graph_test); // Warmup

    auto start_opt = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        ggml_backend_graph_compute(backend, graph_test);
    }
    auto end_opt = std::chrono::high_resolution_clock::now();
    double opt_avg_time_us = std::chrono::duration_cast<std::chrono::microseconds>(end_opt - start_opt).count() / (double)iterations;

    std::vector<float> output_test(count);
    get_tensor_data(dst_test, output_test.data(), count);

    float tolerance = (type == GGML_TYPE_F32) ? 1e-4f : 1e-2f;
    verify_results("SnakeBeta (" + prec_name + ") (" + backend_name + ")", output_ref.data(), output_test.data(), count, tolerance);
    std::cout << "    Baseline Exec Time:  " << base_avg_time_us << " us\n"
              << "    Optimized Exec Time: " << opt_avg_time_us << " us\n"
              << "    Speedup:             " << (base_avg_time_us / std::max(opt_avg_time_us, 0.001)) << "x" << std::endl;

    ggml_backend_buffer_free(test_buffer);
    ggml_free(ctx_test);
    ggml_ops_ext::release_ops_hook();
}

int main() {
    std::cout << "=== GGML Custom Operators Testing Suite ===" << std::endl;

    // Force link and load of custom and dynamic backends
    testing::init_ops_backends();

    // Find and initialize CPU backend for reference runs
    ggml_backend_t cpu_ref_backend = nullptr;
    size_t n_devs = ggml_backend_dev_count();
    
    for (size_t i = 0; i < n_devs; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        const char* name = ggml_backend_dev_name(dev);
        std::string name_str = name ? name : "";
        std::transform(name_str.begin(), name_str.end(), name_str.begin(), ::tolower);
        if (name_str.find("cpu") != std::string::npos) {
            cpu_ref_backend = ggml_backend_dev_init(dev, nullptr);
            break;
        }
    }

    if (!cpu_ref_backend) {
        std::cerr << "Error: CPU backend is required for reference computations!" << std::endl;
        return 1;
    }

    // Run tests on all detected device backends
    for (size_t i = 0; i < n_devs; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char* dev_name = ggml_backend_dev_name(dev);
        std::string name_str = dev_name ? dev_name : "Unnamed";
        std::string name_lower = name_str;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);

        if (name_lower.find("blas") != std::string::npos) {
            continue;
        }

        std::cout << "\n----------------------------------------" << std::endl;
        std::cout << "Initializing Device: " << name_str << std::endl;
        std::cout << "----------------------------------------" << std::endl;

        ggml_backend_t test_backend = ggml_backend_dev_init(dev, nullptr);
        if (!test_backend) {
            std::cerr << "Failed to initialize device: " << name_str << std::endl;
            continue;
        }

        // Test Mish (F32 and F16)
        run_mish_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F32);
        run_mish_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F16);

        // Test Gated Tanh Sigmoid (F32 and F16)
        run_gated_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F32);
        run_gated_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F16);

        // Test Conv Transpose 1D (w:F32 x:F32, w:F16 x:F32, w:F16 x:F16)
        run_conv_t_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F32, GGML_TYPE_F32);
        run_conv_t_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F16, GGML_TYPE_F32);
        
        if (name_lower.find("cuda") != std::string::npos) {
            run_conv_t_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F16, GGML_TYPE_F16);
        }

        // Test Conv 1D (w:F32 x:F32, w:F16 x:F32, w:F16 x:F16)
        if (name_lower.find("cpu") == std::string::npos) {
            run_conv_1d_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F32, GGML_TYPE_F32);
        }
        run_depthwise_conv_1d_test(test_backend, name_str);
        run_grouped_conv_transpose_1d_test(test_backend, name_str);
        run_grouped_conv_1d_test(test_backend, name_str);
        run_grouped_conv_transpose_1d_k3_test(test_backend, name_str);
        if (name_lower.find("cpu") == std::string::npos) {
            run_grouped_conv_1d_quantized_test(test_backend, name_str);
        }
        run_conv_1d_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F16, GGML_TYPE_F32);
        if (name_lower.find("cuda") != std::string::npos) {
            run_conv_1d_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F16, GGML_TYPE_F16);
        }

        // Test LayerNorm (F32 and F16)
        run_layernorm_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F32);
        run_layernorm_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F16);

        // Test Double Swish (F32 and F16)
        run_double_swish_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F32);
        run_double_swish_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F16);

        // Test SnakeBeta (F32 and F16)
        run_snake_beta_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F32);
        run_snake_beta_test(test_backend, cpu_ref_backend, name_str, GGML_TYPE_F16);

        // Test Fused Attention (F32)
        run_attention_test(test_backend, cpu_ref_backend, name_str);

        ggml_backend_free(test_backend);
    }

    ggml_backend_free(cpu_ref_backend);
    std::cout << "\n========================================" << std::endl;
    std::cout << (g_all_passed ? "Testing completed successfully!"
                               : "Testing FAILED — see mismatches above.") << std::endl;
    std::cout << "========================================" << std::endl;
    return g_all_passed ? 0 : 1;
}
