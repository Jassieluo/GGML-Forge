#include "harness/backend_fixture.h"
#include "ops/ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

static int64_t volume(const int32_t size[3]) { return int64_t(size[0]) * size[1] * size[2]; }

static int64_t map_coordinate(int64_t coordinate, int64_t size, ggml_ops_ext::ops_pad_mode mode, bool& valid) {
    if (coordinate >= 0 && coordinate < size) {
        return coordinate;
    }
    if (mode == ggml_ops_ext::ops_pad_mode::constant) {
        valid = false;
        return 0;
    }
    if (mode == ggml_ops_ext::ops_pad_mode::replicate) {
        return coordinate < 0 ? 0 : size - 1;
    }
    if (mode == ggml_ops_ext::ops_pad_mode::circular) {
        return (coordinate % size + size) % size;
    }
    return coordinate < 0 ? -coordinate : 2 * size - 2 - coordinate;
}

static bool run_case(ggml_backend_t backend, const std::string& backend_name, int dims,
                     ggml_ops_ext::ops_pad_mode mode, ggml_type type = GGML_TYPE_F32) {
    ggml_ops_ext::ops_pad_nd_config config;
    config.spatial_dims = dims;
    config.mode = mode;
    config.value = -0.375f;
    config.input_size[0] = 5;
    config.input_size[1] = dims >= 2 ? 4 : 1;
    config.input_size[2] = dims >= 3 ? 3 : 1;
    config.padding_before[0] = 2;
    config.padding_after[0] = 1;
    config.padding_before[1] = dims >= 2 ? 1 : 0;
    config.padding_after[1] = dims >= 2 ? 2 : 0;
    config.padding_before[2] = dims >= 3 ? 1 : 0;
    config.padding_after[2] = dims >= 3 ? 1 : 0;
    int32_t output_size[3];
    for (int axis = 0; axis < 3; ++axis) {
        output_size[axis] = config.input_size[axis] + config.padding_before[axis] + config.padding_after[axis];
    }
    const int64_t input_volume = volume(config.input_size);
    const int64_t output_volume = volume(output_size);
    const int64_t channels = 2;
    const int64_t batch = 2;
    std::vector<float> input(static_cast<size_t>(input_volume * channels * batch));
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = std::sin(float(i + 1) * 0.19f);
    }
    std::vector<ggml_bf16_t> input_bf16;
    if (type == GGML_TYPE_BF16) {
        input_bf16.resize(input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            input_bf16[i] = ggml_fp32_to_bf16(input[i]);
            input[i] = ggml_bf16_to_fp32(input_bf16[i]);
        }
        config.value = ggml_bf16_to_fp32(ggml_fp32_to_bf16(config.value));
    }
    std::vector<float> reference(static_cast<size_t>(output_volume * channels * batch));
    for (int64_t batch_index = 0; batch_index < batch; ++batch_index) {
        for (int64_t channel = 0; channel < channels; ++channel) {
            for (int64_t output_spatial = 0; output_spatial < output_volume; ++output_spatial) {
                const int64_t output_x = output_spatial % output_size[0];
                const int64_t output_remainder = output_spatial / output_size[0];
                const int64_t output_y = output_remainder % output_size[1];
                const int64_t output_z = output_remainder / output_size[1];
                bool valid = true;
                const int64_t input_x =
                    map_coordinate(output_x - config.padding_before[0], config.input_size[0], mode, valid);
                const int64_t input_y =
                    map_coordinate(output_y - config.padding_before[1], config.input_size[1], mode, valid);
                const int64_t input_z =
                    map_coordinate(output_z - config.padding_before[2], config.input_size[2], mode, valid);
                reference[output_spatial + output_volume * (channel + channels * batch_index)] =
                    valid ? input[input_x + config.input_size[0] * (input_y + config.input_size[1] * input_z) +
                                  input_volume * (channel + channels * batch_index)]
                          : config.value;
            }
        }
    }
    ggml_context* context = ggml_init({2 * 1024 * 1024, nullptr, true});
    ggml_tensor* input_tensor =
        dims == 1 ? ggml_new_tensor_3d(context, type, config.input_size[0], channels, batch)
        : dims == 2
            ? ggml_new_tensor_4d(context, type, config.input_size[0], config.input_size[1], channels, batch)
            : ggml_new_tensor_3d(context, type, input_volume, channels, batch);
    ggml_tensor* output_tensor = dims == 1   ? ggml_ops_pad_1d(context, input_tensor, config, backend)
                                 : dims == 2 ? ggml_ops_pad_2d(context, input_tensor, config, backend)
                                             : ggml_ops_pad_3d(context, input_tensor, config, backend);
    if (!output_tensor) {
        ggml_free(context);
        return false;
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (type == GGML_TYPE_BF16) {
        ggml_backend_tensor_set(input_tensor, input_bf16.data(), 0, input_bf16.size() * sizeof(ggml_bf16_t));
    } else {
        ggml_backend_tensor_set(input_tensor, input.data(), 0, input.size() * sizeof(float));
    }
    ggml_cgraph* graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, output_tensor);
    const ggml_status status = ggml_ops_ext::ops_backend_graph_compute(backend, graph);
    std::vector<float> actual(reference.size());
    if (status == GGML_STATUS_SUCCESS) {
        if (type == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> actual_bf16(reference.size());
            ggml_backend_tensor_get(output_tensor, actual_bf16.data(), 0, actual_bf16.size() * sizeof(ggml_bf16_t));
            for (size_t i = 0; i < actual.size(); ++i) {
                actual[i] = ggml_bf16_to_fp32(actual_bf16[i]);
            }
        } else {
            ggml_backend_tensor_get(output_tensor, actual.data(), 0, actual.size() * sizeof(float));
        }
    }
    float maximum_error = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        maximum_error = std::max(maximum_error, std::abs(actual[i] - reference[i]));
    }
    const float tolerance = type == GGML_TYPE_BF16 ? 1e-2f : 1e-6f;
    const bool passed = status == GGML_STATUS_SUCCESS && maximum_error < tolerance;
    std::cout << backend_name << " pad" << dims << "d " << (type == GGML_TYPE_BF16 ? "bf16 " : "f32 ")
              << "mode=" << static_cast<int>(mode) << " error=" << maximum_error
              << (passed ? " PASSED\n" : " FAILED\n");
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    return passed;
}

static bool run_benchmark(ggml_backend_t backend, const std::string& name, int dims, ggml_ops_ext::ops_pad_mode mode,
                          bool zero) {
    ggml_ops_ext::ops_pad_nd_config config;
    config.spatial_dims = dims;
    config.mode = mode;
    config.value = -0.25f;
    config.input_size[0] = dims == 2 ? 256 : 32;
    config.input_size[1] = dims == 2 ? 256 : 32;
    config.input_size[2] = dims == 3 ? 32 : 1;
    for (int axis = 0; axis < dims; ++axis) {
        config.padding_before[axis] = zero ? 0 : (dims == 2 ? 16 : 4);
        config.padding_after[axis] = config.padding_before[axis];
    }
    const int64_t channels = dims == 2 ? 32 : 8;
    const int64_t input_volume = volume(config.input_size);
    std::vector<float> input(static_cast<size_t>(input_volume * channels), 0.5f);
    ggml_context* context = ggml_init({2 * 1024 * 1024, nullptr, true});
    ggml_tensor* x =
        dims == 2 ? ggml_new_tensor_4d(context, GGML_TYPE_F32, config.input_size[0], config.input_size[1], channels, 1)
                  : ggml_new_tensor_3d(context, GGML_TYPE_F32, input_volume, channels, 1);
    ggml_tensor* y =
        dims == 2 ? ggml_ops_pad_2d(context, x, config, backend) : ggml_ops_pad_3d(context, x, config, backend);
    if (!y) {
        ggml_free(context);
        return false;
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
    ggml_cgraph* graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, y);
    if (ggml_ops_ext::ops_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
    constexpr int iterations = 50;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        if (ggml_ops_ext::ops_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / iterations;
    std::cout << "BENCH PadND " << name << " dims=" << dims << " mode=" << static_cast<int>(mode)
              << (zero ? " zero " : " ") << ms << " ms\n";
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    return true;
}

int main(int argc, char** argv) {
    testing::init_ops_backends();
    testing::OpsHookGuard hook_guard;
    const bool benchmark = argc > 1 && std::string(argv[1]) == "--benchmark";
    const std::string filter = benchmark && argc > 2 ? argv[2] : "";
    bool all_passed = true;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        const std::string name = device ? ggml_backend_dev_name(device) : "";
        if (name.rfind("CPU", 0) && name.rfind("CUDA", 0) && name.rfind("SYCL", 0)) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
        if (!backend) {
            continue;
        }
        if (benchmark && !filter.empty() && name.rfind(filter, 0) != 0) {
            ggml_backend_free(backend);
            continue;
        }
        if (benchmark) {
            for (int dims = 2; dims <= 3; ++dims) {
                for (int mode = 0; mode <= 3; ++mode) {
                    all_passed &=
                        run_benchmark(backend, name, dims, static_cast<ggml_ops_ext::ops_pad_mode>(mode), false);
                }
                all_passed &= run_benchmark(backend, name, dims, ggml_ops_ext::ops_pad_mode::constant, true);
            }
            ggml_backend_free(backend);
            continue;
        }
        for (int dims = 1; dims <= 3; ++dims) {
            for (int mode = 0; mode <= 3; ++mode) {
                all_passed &= run_case(backend, name, dims, static_cast<ggml_ops_ext::ops_pad_mode>(mode));
            }
        }
        for (int mode = 0; mode <= 3; ++mode) {
            all_passed &= run_case(backend, name, 2, static_cast<ggml_ops_ext::ops_pad_mode>(mode), GGML_TYPE_BF16);
        }
        ggml_backend_free(backend);
    }
    return all_passed ? 0 : 1;
}
