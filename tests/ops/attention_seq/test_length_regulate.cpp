// Tests for GGML_OP_OPS_VIRT_LENGTH_REGULATE: duration-based frame expansion
// including the clamp behaviors (zero durations, truncation, zero fill).
#include "harness/backend_fixture.h"
#include "ops/ops.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

bool skip_unsupported(const std::string& backend_name) {
    const bool is_cpu = backend_name.rfind("CPU", 0) == 0;
    std::cout << backend_name << " LengthRegulate"
              << (is_cpu ? " FAILED (missing CPU kernel)\n" : " SKIPPED (no kernel)\n");
    return !is_cpu;
}

bool run_case(ggml_backend_t backend, const std::string& name,
              const std::vector<int32_t>& durations, int32_t total, const char* label) {
    constexpr int64_t channels = 6;
    const int64_t frames = static_cast<int64_t>(durations.size());
    std::vector<float> x(static_cast<size_t>(channels * frames));
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i) * 0.37f) * 2.0f;

    ggml_context* ctx = ggml_init({4 * 1024 * 1024, nullptr, true});
    ggml_tensor* x_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, frames);
    ggml_tensor* dur_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, frames);
    ggml_tensor* out = ggml_ops_length_regulate(ctx, x_t, dur_t, total, backend);
    if (!out) { ggml_free(ctx); return skip_unsupported(name); }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(x_t, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(dur_t, durations.data(), 0, durations.size() * sizeof(int32_t));
    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    bool passed = ggml_ops_ext::ops_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;

    std::vector<float> expected(static_cast<size_t>(channels * total), 0.0f);
    int64_t pos = 0;
    for (int64_t t = 0; t < frames && pos < total; ++t) {
        for (int32_t k = 0; k < durations[t] && pos < total; ++k) {
            std::memcpy(expected.data() + pos * channels, x.data() + t * channels,
                        static_cast<size_t>(channels) * sizeof(float));
            ++pos;
        }
    }
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * sizeof(float));
    float maximum = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        maximum = std::max(maximum, std::abs(actual[i] - expected[i]));
    }
    passed &= maximum == 0.0f;
    std::cout << name << " LengthRegulate " << label << " error=" << maximum
              << (passed ? " PASSED\n" : " FAILED\n");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return passed;
}

bool run_batched_case(ggml_backend_t backend, const std::string& name,
                      const std::vector<std::vector<int32_t>>& dur_rows, int32_t total,
                      bool broadcast_dur, const char* label) {
    constexpr int64_t channels = 6;
    const int64_t batch = static_cast<int64_t>(dur_rows.size());
    const int64_t frames = static_cast<int64_t>(dur_rows[0].size());
    std::vector<float> x(static_cast<size_t>(channels * frames * batch));
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i) * 0.29f) * 2.0f;
    const int64_t dur_batch = broadcast_dur ? 1 : batch;
    std::vector<int32_t> dur_flat(static_cast<size_t>(frames * dur_batch));
    for (int64_t b = 0; b < dur_batch; ++b) {
        std::memcpy(dur_flat.data() + b * frames, dur_rows[static_cast<size_t>(b)].data(),
                    static_cast<size_t>(frames) * sizeof(int32_t));
    }

    ggml_context* ctx = ggml_init({4 * 1024 * 1024, nullptr, true});
    ggml_tensor* x_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, channels, frames, batch);
    ggml_tensor* dur_t = broadcast_dur
        ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, frames)
        : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, frames, batch);
    ggml_tensor* out = ggml_ops_length_regulate(ctx, x_t, dur_t, total, backend);
    if (!out) { ggml_free(ctx); return skip_unsupported(name); }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(x_t, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(dur_t, dur_flat.data(), 0, dur_flat.size() * sizeof(int32_t));
    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    bool passed = out->ne[2] == batch &&
                  ggml_ops_ext::ops_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;

    std::vector<float> expected(static_cast<size_t>(channels * total * batch), 0.0f);
    for (int64_t b = 0; b < batch; ++b) {
        const std::vector<int32_t>& dr = dur_rows[static_cast<size_t>(broadcast_dur ? 0 : b)];
        int64_t pos = 0;
        for (int64_t t = 0; t < frames && pos < total; ++t) {
            for (int32_t k = 0; k < dr[static_cast<size_t>(t)] && pos < total; ++k) {
                std::memcpy(expected.data() + (b * total + pos) * channels,
                            x.data() + (b * frames + t) * channels,
                            static_cast<size_t>(channels) * sizeof(float));
                ++pos;
            }
        }
    }
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * sizeof(float));
    float maximum = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        maximum = std::max(maximum, std::abs(actual[i] - expected[i]));
    }
    passed &= maximum == 0.0f;
    std::cout << name << " LengthRegulate " << label << " error=" << maximum
              << (passed ? " PASSED\n" : " FAILED\n");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return passed;
}

} // namespace

int main() {
    testing::init_ops_backends();
    testing::OpsHookGuard hook_guard;
    bool passed = true;
    for (size_t index = 0; index < ggml_backend_dev_count(); ++index) {
        ggml_backend_dev_t device = ggml_backend_dev_get(index);
        const std::string name = ggml_backend_dev_name(device);
        if (name.rfind("CPU", 0) && name.rfind("CUDA", 0) && name.rfind("SYCL", 0)) continue;
        ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
        if (!backend) continue;
        passed &= run_case(backend, name, {2, 0, 3, 1, 4}, 10, "exact");
        passed &= run_case(backend, name, {2, 0, 3, 1, 4}, 7, "truncated");
        passed &= run_case(backend, name, {2, 0, 3, 1, 4}, 13, "zero-filled");
        passed &= run_case(backend, name, {1}, 1, "single");
        passed &= run_batched_case(backend, name,
                                   {{2, 0, 3, 1, 4}, {4, 3, 2, 3, 2}, {1, 2, 0, 2, 1}},
                                   10, false, "batched-ragged");
        passed &= run_batched_case(backend, name,
                                   {{2, 1, 3, 0, 2}, {2, 1, 3, 0, 2}},
                                   8, true, "batched-broadcast");
        // frames=5000 > 4096: exercises the pool-allocated global-memory
        // prefix fallback (multi-batch gather, no CPU fallback).
        {
            std::vector<int32_t> dur_a(5000, 1);
            std::vector<int32_t> dur_b(5000, 0);
            for (int i = 0; i < 5000; i += 2) dur_b[static_cast<size_t>(i)] = 2;
            passed &= run_batched_case(backend, name, {dur_a, dur_b}, 5000, false,
                                       "batched-5000");
        }
        // frames=16384 > 4096: exercises the block-level parallel prefix scan
        // (block-local scan + block-sum scan + add-back) with multi-batch.
        {
            std::vector<int32_t> dur_a(16384, 1);
            std::vector<int32_t> dur_b(16384, 0);
            for (int i = 0; i < 16384; i += 4) dur_b[static_cast<size_t>(i)] = 4;
            passed &= run_batched_case(backend, name, {dur_a, dur_b}, 16384, false,
                                       "batched-16384");
        }
        // Same shape with total smaller than the duration sum: the scan must
        // clamp to total.
        {
            std::vector<int32_t> dur_a(16384, 1);
            std::vector<int32_t> dur_b(16384, 0);
            for (int i = 0; i < 16384; i += 3) dur_b[static_cast<size_t>(i)] = 3;
            passed &= run_batched_case(backend, name, {dur_a, dur_b}, 12000, false,
                                       "batched-16384-clamped");
        }
        ggml_backend_free(backend);
    }
    return passed ? 0 : 1;
}
