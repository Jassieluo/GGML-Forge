// Dispatch microbenchmark: per-node cost of the Forge ops virtual-op path.
// Builds a long chain of tiny unary ops on the CPU backend and reports the
// wall time per node for:
//   - the production path (ops_backend_graph_compute -> vtable -> dispatch),
//   - a direct execute_ops_kernel() loop (includes the per-call lane guard),
//   - a native ggml_silu chain for scale.
// Several trials are run; both the best and the median trial are printed
// because a laptop host is noisy.
#include "harness/backend_fixture.h"
#include "ops/ops.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

bool require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
    }
    return condition;
}

struct stats {
    double best_s = 0.0;
    double median_s = 0.0;
};

template <typename Fn>
stats measure(Fn&& fn, int trials, int repeats) {
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(trials));
    for (int t = 0; t < trials; ++t) {
        const auto start = std::chrono::steady_clock::now();
        for (int r = 0; r < repeats; ++r) {
            fn();
        }
        samples.push_back(seconds_since(start) / repeats);
    }
    std::sort(samples.begin(), samples.end());
    return { samples.front(), samples[samples.size() / 2] };
}

} // namespace

int main() {
    testing::init_ops_backends();
    testing::OpsHookGuard hook_guard;
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) {
        std::cerr << "failed to initialize CPU backend\n";
        return 1;
    }

    constexpr int64_t width = 32;
    constexpr int n_nodes = 512;
    constexpr int trials = 15;
    constexpr int repeats = 20;

    std::vector<float> input(static_cast<size_t>(width), 0.1f);

    // ---- Forge virtual op chain -------------------------------------------------
    ggml_context* ctx = ggml_init({64 * 1024 * 1024, nullptr, true});
    if (!require(ctx != nullptr, "failed to create ops context")) {
        return 1;
    }
    ggml_tensor* x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    ggml_tensor* cur = x;
    for (int i = 0; i < n_nodes; ++i) {
        cur = ggml_ops_mish(ctx, cur, backend);
        if (!cur) {
            std::cerr << "ggml_ops_mish returned nullptr at node " << i << '\n';
            return 1;
        }
    }
    ggml_cgraph* graph = ggml_new_graph_custom(ctx, n_nodes * 2 + 16, false);
    ggml_build_forward_expand(graph, cur);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!require(buffer != nullptr, "failed to allocate ops graph tensors")) {
        return 1;
    }
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));

    ggml_ops_ext::ops_backend_graph_compute(backend, graph); // warm-up
    const stats ops_graph = measure([&]() { ggml_ops_ext::ops_backend_graph_compute(backend, graph); },
                                    trials, repeats);

    // Direct dispatch call on the last virtual node (includes the lane guard).
    constexpr int direct_repeats = 20000;
    ggml_ops_ext::execute_ops_kernel(backend, cur); // warm-up
    const stats direct = measure([&]() { ggml_ops_ext::execute_ops_kernel(backend, cur); },
                                 5, direct_repeats);

    // Probe-only cost for the same mish node (snapshot lookup + contract validation).
    const ggml_ops_ext::ops_request probe_request = {
        ggml_backend_get_device(backend), static_cast<int>(cur->op), cur->src, GGML_MAX_SRC,
        cur->op_params, sizeof(cur->op_params), cur
    };
    const stats probe_only = measure([&]() { (void) ggml_ops_ext::probe_ops_kernel(probe_request); },
                                     5, direct_repeats);

    // Direct dispatch while this thread already holds the backend lane: the
    // path taken by GPU vtable adapters inside ops_backend_graph_compute.
    stats direct_lane_held;
    {
        ggml_ops_ext::ops_backend_lane_guard lane(backend);
        ggml_ops_ext::execute_ops_kernel(backend, cur); // warm-up
        direct_lane_held = measure([&]() { ggml_ops_ext::execute_ops_kernel(backend, cur); },
                                   5, direct_repeats);
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);

    // Probe cost for a shape-inferring conv op (heavier contract validation).
    ggml_context* conv_ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    if (!require(conv_ctx != nullptr, "failed to create conv context")) {
        return 1;
    }
    ggml_ops_ext::ops_conv_nd_config conv_cfg;
    conv_cfg.spatial_dims = 2;
    conv_cfg.input_size[0] = 4;
    conv_cfg.input_size[1] = 3;
    conv_cfg.kernel_size[0] = 2;
    conv_cfg.kernel_size[1] = 2;
    ggml_tensor* conv_weight = ggml_new_tensor_3d(conv_ctx, GGML_TYPE_F32, 2, 4, 3);
    ggml_tensor* conv_input = ggml_new_tensor_4d(conv_ctx, GGML_TYPE_F32, 4, 3, 2, 1);
    ggml_tensor* conv_bias = ggml_new_tensor_1d(conv_ctx, GGML_TYPE_F32, 3);
    ggml_tensor* conv = ggml_ops_conv_2d(conv_ctx, conv_weight, conv_input, conv_cfg, backend, conv_bias);
    if (!require(conv != nullptr, "ggml_ops_conv_2d returned nullptr")) {
        return 1;
    }
    const ggml_ops_ext::ops_request conv_request = {
        ggml_backend_get_device(backend), static_cast<int>(conv->op), conv->src, GGML_MAX_SRC,
        conv->op_params, sizeof(conv->op_params), conv
    };
    const stats conv_probe = measure([&]() { (void) ggml_ops_ext::probe_ops_kernel(conv_request); },
                                     5, direct_repeats);
    ggml_free(conv_ctx);

    // ---- Native ggml_silu chain for scale --------------------------------------
    ggml_context* native_ctx = ggml_init({64 * 1024 * 1024, nullptr, true});
    if (!require(native_ctx != nullptr, "failed to create native context")) {
        return 1;
    }
    ggml_tensor* nx = ggml_new_tensor_1d(native_ctx, GGML_TYPE_F32, width);
    ggml_tensor* ncur = nx;
    for (int i = 0; i < n_nodes; ++i) {
        ncur = ggml_silu(native_ctx, ncur);
    }
    ggml_cgraph* native_graph = ggml_new_graph_custom(native_ctx, n_nodes * 2 + 16, false);
    ggml_build_forward_expand(native_graph, ncur);
    ggml_backend_buffer_t native_buffer = ggml_backend_alloc_ctx_tensors(native_ctx, backend);
    if (!require(native_buffer != nullptr, "failed to allocate native graph tensors")) {
        return 1;
    }
    ggml_backend_tensor_set(nx, input.data(), 0, input.size() * sizeof(float));
    ggml_backend_graph_compute(backend, native_graph); // warm-up
    const stats native_stats = measure([&]() { ggml_backend_graph_compute(backend, native_graph); },
                                       trials, repeats);
    ggml_backend_buffer_free(native_buffer);
    ggml_free(native_ctx);

    std::cout << "nodes=" << n_nodes << " width=" << width << " trials=" << trials
              << " repeats=" << repeats << '\n';
    std::cout << "ops graph compute:      best " << ops_graph.best_s * 1e9 / n_nodes
              << " ns/node, median " << ops_graph.median_s * 1e9 / n_nodes << " ns/node\n";
    std::cout << "direct execute_ops_kernel: best " << direct.best_s * 1e9
              << " ns/call, median " << direct.median_s * 1e9 << " ns/call\n";
    std::cout << "probe_ops_kernel (mish): best " << probe_only.best_s * 1e9
              << " ns/call, median " << probe_only.median_s * 1e9 << " ns/call\n";
    std::cout << "probe_ops_kernel (conv2d): best " << conv_probe.best_s * 1e9
              << " ns/call, median " << conv_probe.median_s * 1e9 << " ns/call\n";
    std::cout << "execute_ops_kernel, lane held: best " << direct_lane_held.best_s * 1e9
              << " ns/call, median " << direct_lane_held.median_s * 1e9 << " ns/call\n";
    std::cout << "native ggml_silu graph: best " << native_stats.best_s * 1e9 / n_nodes
              << " ns/node, median " << native_stats.median_s * 1e9 / n_nodes << " ns/node\n";

    ggml_backend_free(backend);
    return 0;
}
