#include "ggml-backend.h"
#include "io/fs.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include "harness/backend_fixture.h"
#include "harness/test_assert.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

bool near(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol;
}

bool test_io_utf8_paths() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / io::utf8_to_path("ggml_forge_io_测试目录");
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    const std::string utf8_file = io::path_to_utf8(
        tmp_dir / io::utf8_to_path("权重配置_测试.txt"));
    const std::string payload = "GGML-Forge UTF-8 测试内容 12345";

    std::string write_err;
    TEST_CHECK(io::write_file_bytes(utf8_file, payload.data(), payload.size(), &write_err));

    std::string read_text;
    std::string read_err;
    TEST_CHECK(io::read_file_text(utf8_file, read_text, &read_err));
    TEST_CHECK(read_text == payload);

    std::vector<uint8_t> read_bytes;
    TEST_CHECK(io::read_file_bytes(utf8_file, read_bytes, &read_err));
    TEST_CHECK(read_bytes.size() == payload.size());

    std::filesystem::remove_all(tmp_dir);
    return true;
}

bool test_slab_autogrowth_and_exact_graph_nodes(ggml_backend_t cpu) {
    // Default Context starts with 2048 tensors; create > 4200 ops with ZERO mem_size / max_nodes guesses.
    tensor::Context ctx(cpu);
    tensor::Tensor x = ctx.input<float>("x", {1, 4});
    tensor::Tensor acc = x;
    for (int i = 0; i < 4200; ++i) {
        acc = acc + 1.0f;
    }

    runtime::Executor exec(cpu);
    runtime::Graph graph = exec.build(ctx, acc);
    TEST_CHECK(graph.is_valid());
    TEST_CHECK(graph.node_count() >= 4200);

    const std::vector<float> in_vals = {1.0f, -2.5f, 3.0f, 0.25f};
    graph.set_input(x, in_vals);
    graph.run();
    const std::vector<float> out = graph.read_output<float>();
    TEST_CHECK(out.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        TEST_CHECK(near(out[i], in_vals[i] + 4200.0f, 1e-2f));
    }
    return true;
}

bool test_one_shot_constants_and_multi_output(ggml_backend_t cpu) {
    tensor::Context ctx(cpu);
    tensor::Tensor x = ctx.input<float>("x", {2, 3});
    const std::vector<float> weight_vals = {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
    };
    tensor::Tensor w = ctx.constant<float>("w", {2, 3}, weight_vals);
    tensor::Tensor ones = ctx.full<float>("ones", {1, 3}, 1.5f);

    tensor::Tensor sum = x + w;
    tensor::Tensor scaled = sum * ones;

    runtime::Executor exec(cpu);
    runtime::Graph graph = exec.build(ctx, {sum, scaled});
    TEST_CHECK(graph.is_valid());
    TEST_CHECK(graph.outputs().size() == 2);

    const std::vector<float> x_vals = {
        0.5f, -1.0f, 2.0f,
        1.0f,  0.0f, -3.0f,
    };
    graph.set_input(x, x_vals);
    graph.run();

    const std::vector<float> out_sum = graph.read_output<float>(sum);
    const std::vector<float> out_scaled = graph.read_output<float>(scaled);
    TEST_CHECK(out_sum.size() == 6);
    TEST_CHECK(out_scaled.size() == 6);
    for (size_t i = 0; i < 6; ++i) {
        const float expected_sum = x_vals[i] + weight_vals[i];
        TEST_CHECK(near(out_sum[i], expected_sum));
        TEST_CHECK(near(out_scaled[i], expected_sum * 1.5f));
    }
    return true;
}

struct PersistentBundle {
    runtime::Graph graph;
    tensor::Tensor x;
    tensor::Tensor y;
};

PersistentBundle make_persistent_bundle(runtime::Executor& exec) {
    // Local Context intentionally dies when this function returns; NO std::move(ctx) needed.
    tensor::Context ctx(exec.backend());
    tensor::Tensor x = ctx.input<float>("x", {2, 4});
    const std::vector<float> scale_vals = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> bias_vals = {0.5f, -0.5f, 1.0f, -1.0f};
    tensor::Tensor scale = ctx.constant<float>("scale", {1, 4}, scale_vals);
    tensor::Tensor bias = ctx.constant<float>("bias", {1, 4}, bias_vals);
    tensor::Tensor y = (x * scale + bias).silu();

    runtime::Graph built = exec.build(ctx, y, {.persistent = true, .enable_pinned_staging = true});
    return PersistentBundle{std::move(built), x, y};
}

bool test_persistent_hot_loop(ggml_backend_t backend) {
    runtime::Executor exec(backend);
    PersistentBundle bundle = make_persistent_bundle(exec);
    TEST_CHECK(bundle.graph.is_valid());
    TEST_CHECK(bundle.graph.is_persistent());

    const float scales[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float biases[4] = {0.5f, -0.5f, 1.0f, -1.0f};

    std::vector<float> in_vals(8);
    std::vector<float> out_vals(8);
    for (int step = 0; step < 10; ++step) {
        for (size_t i = 0; i < 8; ++i) {
            in_vals[i] = static_cast<float>(step) * 0.1f + static_cast<float>(i % 4) - 1.0f;
        }
        bundle.graph.set_input(bundle.x, in_vals);
        bundle.graph.run();
        bundle.graph.read_output<float>(bundle.y, out_vals.data(), out_vals.size());

        for (size_t i = 0; i < 8; ++i) {
            const float z = in_vals[i] * scales[i % 4] + biases[i % 4];
            const float expected = z / (1.0f + std::exp(-z));
            TEST_CHECK(near(out_vals[i], expected, 1e-3f));
        }
    }
    return true;
}

bool test_multi_backend_pinning(ggml_backend_t cpu, ggml_backend_t gpu) {
    ggml_backend_t stage0_dev = gpu != nullptr ? gpu : cpu;
    std::vector<ggml_backend_t> backends;
    backends.push_back(stage0_dev);
    if (cpu != stage0_dev) {
        backends.push_back(cpu);
    }

    runtime::Executor exec(backends);
    tensor::Context ctx(stage0_dev);
    tensor::Tensor x = ctx.input<float>("x", {1, 4});
    const std::vector<float> w0 = {2.0f, 2.0f, 2.0f, 2.0f};
    tensor::Tensor c0 = ctx.constant<float>("c0", {1, 4}, w0);
    tensor::Tensor h = (x * c0).silu().pin(stage0_dev);
    const std::vector<float> bias = {1.0f, -1.0f, 0.5f, -0.5f};
    tensor::Tensor cb = ctx.constant<float>("cb", {1, 4}, bias);
    tensor::Tensor y = (h + cb).pin(cpu);

    runtime::Graph graph = exec.build(ctx, y);
    TEST_CHECK(graph.is_valid());

    const std::vector<float> x_vals = {1.0f, 2.0f, -1.0f, 0.5f};
    graph.set_input(x, x_vals);
    graph.run();
    const std::vector<float> got = graph.read_output<float>();
    TEST_CHECK(got.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        const float z = x_vals[i] * w0[i];
        const float expected = z / (1.0f + std::exp(-z)) + bias[i];
        TEST_CHECK(near(got[i], expected, 1e-3f));
    }
    return true;
}

bool test_context_move_safety_mismatch_and_like_factories(ggml_backend_t cpu, ggml_backend_t gpu) {
    // 1. Move safety for Tensor::ctx() and BackendGuard
    {
        tensor::Context ctx(cpu);
        tensor::Tensor x = ctx.input<float>("x", {2, 2});
        tensor::Context::BackendGuard guard = gpu ? ctx.use_backend(gpu) : tensor::Context::BackendGuard{};

        tensor::Context moved = std::move(ctx);
        TEST_CHECK(x.ctx() == &moved);

        if (gpu) {
            TEST_CHECK(moved.backend() == gpu);
            guard = tensor::Context::BackendGuard{};
            TEST_CHECK(moved.backend() == cpu);
        }

        tensor::Tensor z = tensor::zeros_like(x);
        tensor::Tensor o = tensor::ones_like(x);
        tensor::Tensor f = tensor::full_like<float>(x, 2.5f);
        tensor::Tensor e = tensor::empty_like(x);
        TEST_CHECK(z.ctx() == &moved && o.ctx() == &moved && f.ctx() == &moved && e.ctx() == &moved);
        TEST_CHECK(e.shape() == x.shape() && e.dtype() == x.dtype());

        tensor::Tensor y = (x + z + o) * f;
        runtime::Executor exec(cpu);
        runtime::Graph graph = exec.build(moved, y);
        const std::vector<float> xv = {1.0f, 2.0f, -3.0f, 0.5f};
        graph.set_input(x, xv);
        graph.run();
        const std::vector<float> got = graph.read_output<float>(y);
        TEST_CHECK(got.size() == 4);
        for (size_t i = 0; i < 4; ++i) {
            TEST_CHECK(near(got[i], (xv[i] + 1.0f) * 2.5f));
        }
    }

    // 2. Explicit Context* override for *_like + Context mismatch detection
    {
        tensor::Context ctx_a(cpu);
        tensor::Context ctx_b(cpu);
        tensor::Tensor a = ctx_a.constant<float>("a", {1, 3}, {1.0f, 2.0f, 3.0f});
        tensor::Tensor b = ctx_b.constant<float>("b", {1, 3}, {4.0f, 5.0f, 6.0f});

        tensor::Tensor z_on_b = tensor::zeros_like(a, &ctx_b);
        tensor::Tensor f_on_b = tensor::full_like<float>(a, 3.0f, &ctx_b);
        TEST_CHECK(z_on_b.ctx() == &ctx_b);
        TEST_CHECK(f_on_b.ctx() == &ctx_b);
        TEST_CHECK((b + z_on_b).ctx() == &ctx_b);

        bool threw_require = false;
        try {
            (void)tensor::require_same_context(a, b);
        } catch (const std::invalid_argument&) {
            threw_require = true;
        }
        TEST_CHECK(threw_require);

        bool threw_add = false;
        try {
            (void)(a + b);
        } catch (const std::invalid_argument&) {
            threw_add = true;
        }
        TEST_CHECK(threw_add);
    }

    return true;
}

} // namespace

int main() {
    testing::init_ops_backends();
    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    if (cpu == nullptr) {
        std::cerr << "Failed to init CPU backend\n";
        return 1;
    }
    ggml_backend_t gpu = ggml_backend_init_by_name("CUDA0", nullptr);

    bool ok = true;
    try {
        ok = ok && test_io_utf8_paths();
        ok = ok && test_slab_autogrowth_and_exact_graph_nodes(cpu);
        ok = ok && test_one_shot_constants_and_multi_output(cpu);
        ok = ok && test_persistent_hot_loop(cpu);
        if (gpu != nullptr) {
            ok = ok && test_persistent_hot_loop(gpu);
        }
        ok = ok && test_multi_backend_pinning(cpu, gpu);
        ok = ok && test_context_move_safety_mismatch_and_like_factories(cpu, gpu);
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        ok = false;
    }

    if (gpu != nullptr) {
        ggml_backend_free(gpu);
    }
    ggml_backend_free(cpu);

    if (!ok) {
        std::cerr << "test_tensor_runtime_graph FAILED\n";
        return 1;
    }
    std::cout << "test_tensor_runtime_graph PASSED\n";
    return 0;
}
