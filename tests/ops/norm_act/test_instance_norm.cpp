#include "harness/backend_fixture.h"
#include "ops/ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

static float round_to_type(float value, ggml_type type) {
    return type == GGML_TYPE_F16 ? testing::round_to_f16(value) : value;
}

static std::vector<float> reference(const std::vector<float>& input, const std::vector<float>& gamma,
                                    const std::vector<float>& beta, int64_t length, int64_t channels, int64_t batches,
                                    float eps, bool batched_params = false) {
    std::vector<float> output(input.size());
    for (int64_t batch = 0; batch < batches; ++batch) {
        for (int64_t channel = 0; channel < channels; ++channel) {
            const int64_t group = batch * channels + channel;
            const size_t offset = static_cast<size_t>(group * length);
            float sum = 0.0f;
            for (int64_t index = 0; index < length; ++index)
                sum += input[offset + index];
            const float mean = sum / static_cast<float>(length);
            float squared_sum = 0.0f;
            for (int64_t index = 0; index < length; ++index) {
                const float difference = input[offset + index] - mean;
                squared_sum += difference * difference;
            }
            const float inverse_std = 1.0f / std::sqrt(squared_sum / static_cast<float>(length) + eps);
            const int64_t p_idx = batched_params ? group : channel;
            for (int64_t index = 0; index < length; ++index) {
                output[offset + index] = (input[offset + index] - mean) * inverse_std * gamma[p_idx] + beta[p_idx];
            }
        }
    }
    return output;
}

static bool run_case(ggml_backend_t backend, const std::string& name, ggml_type type, ggml_type parameter_type,
                     int64_t length, int64_t channels, int64_t batches, bool benchmark, bool batched_params = false) {
    constexpr float eps = 1e-5f;
    const size_t count = static_cast<size_t>(length * channels * batches);
    const size_t param_count = static_cast<size_t>(batched_params ? channels * batches : channels);
    std::vector<float> input(count);
    std::vector<float> gamma(param_count);
    std::vector<float> beta(param_count);
    for (size_t index = 0; index < count; ++index) {
        input[index] = round_to_type(std::sin(static_cast<float>(index) * 0.017f) * 1.3f + 0.2f, type);
    }
    for (size_t index = 0; index < param_count; ++index) {
        gamma[index] = round_to_type(0.8f + 0.2f * std::sin(static_cast<float>(index) * 0.03f), parameter_type);
        beta[index] = round_to_type(0.1f * std::cos(static_cast<float>(index) * 0.02f), parameter_type);
    }

    ggml_context* context = ggml_init({2 * 1024 * 1024, nullptr, true});
    ggml_tensor* x = ggml_new_tensor_3d(context, type, length, channels, batches);
    ggml_tensor* scale = batched_params
        ? ggml_new_tensor_2d(context, parameter_type, channels, batches)
        : ggml_new_tensor_1d(context, parameter_type, channels);
    ggml_tensor* shift = batched_params
        ? ggml_new_tensor_2d(context, parameter_type, channels, batches)
        : ggml_new_tensor_1d(context, parameter_type, channels);
    ggml_tensor* output = ggml_ops_instance_norm(context, x, scale, shift, eps, backend);
    if (!output)
        return false;
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (!buffer)
        return false;
    testing::set_tensor_f32(x, input);
    testing::set_tensor_f32(scale, gamma);
    testing::set_tensor_f32(shift, beta);
    ggml_cgraph* graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, output);
    bool passed = ggml_ops_ext::ops_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (benchmark && passed) {
        constexpr int iterations = 100;
        const auto start = std::chrono::steady_clock::now();
        for (int iteration = 0; iteration < iterations; ++iteration) {
            passed &= ggml_ops_ext::ops_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        }
        const double milliseconds =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / iterations;
        std::cout << "BENCH InstanceNorm " << name << " type=" << ggml_type_name(type)
                  << " param=" << ggml_type_name(parameter_type) << " length=" << length << " channels=" << channels
                  << " batches=" << batches << " " << milliseconds << " ms\n";
    } else if (passed) {
        const std::vector<float> actual = testing::get_tensor_f32(output);
        const std::vector<float> expected = reference(input, gamma, beta, length, channels, batches, eps, batched_params);
        float maximum_error = 0.0f;
        for (size_t index = 0; index < count; ++index) {
            maximum_error = std::max(maximum_error, std::abs(actual[index] - expected[index]));
        }
        passed = maximum_error <= (type == GGML_TYPE_F32 ? 5e-4f : 3e-3f);
        std::cout << name << " InstanceNorm type=" << ggml_type_name(type)
                  << " param=" << ggml_type_name(parameter_type) << (batched_params ? "[C,B]" : "[C]")
                  << " length=" << length << " channels=" << channels
                  << " batches=" << batches << " error=" << maximum_error << (passed ? " PASSED\n" : " FAILED\n");
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    return passed;
}

int main(int argc, char** argv) {
    testing::init_ops_backends();
    testing::OpsHookGuard hook_guard;
    const bool benchmark = argc > 1 && std::string(argv[1]) == "--benchmark";
    const std::string filter = benchmark && argc > 2 ? argv[2] : "";
    bool passed = true;
    for (size_t index = 0; index < ggml_backend_dev_count(); ++index) {
        ggml_backend_dev_t device = ggml_backend_dev_get(index);
        const std::string name = ggml_backend_dev_name(device);
        if (name.rfind("BLAS", 0) == 0 || (!filter.empty() && name.rfind(filter, 0) != 0))
            continue;
        ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
        if (!backend)
            continue;
        if (benchmark) {
            for (int64_t length : {128, 250, 1024, 4096}) {
                const int64_t channels = std::max<int64_t>(64, 1024 * 1024 / length);
                passed &= run_case(backend, name, GGML_TYPE_F32, GGML_TYPE_F32, length, channels, 1, true);
                passed &= run_case(backend, name, GGML_TYPE_F16, GGML_TYPE_F16, length, channels, 1, true);
            }
        } else {
            passed &= run_case(backend, name, GGML_TYPE_F32, GGML_TYPE_F32, 31, 7, 3, false);
            passed &= run_case(backend, name, GGML_TYPE_F16, GGML_TYPE_F16, 250, 13, 2, false);
            passed &= run_case(backend, name, GGML_TYPE_F16, GGML_TYPE_F32, 1024, 5, 3, false);
            passed &= run_case(backend, name, GGML_TYPE_F32, GGML_TYPE_F32, 31, 7, 3, false, true);
            passed &= run_case(backend, name, GGML_TYPE_F16, GGML_TYPE_F16, 250, 13, 2, false, true);
            passed &= run_case(backend, name, GGML_TYPE_F16, GGML_TYPE_F32, 1024, 5, 3, false, true);
        }
        ggml_backend_free(backend);
    }
    return passed ? 0 : 1;
}
