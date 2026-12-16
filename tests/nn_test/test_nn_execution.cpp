#include "ggml-backend.h"
#include "ggml.h"
#include "nn/nn.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#ifdef _WIN32
#define OPS_IMPORT extern "C" __declspec(dllimport)
#else
#define OPS_IMPORT extern "C"
#endif

OPS_IMPORT void ggml_ops_ext_cpu_init();
#ifdef NN_EXEC_TEST_CUDA
OPS_IMPORT void ggml_ops_ext_cuda_init();
#endif
#ifdef NN_EXEC_TEST_SYCL
OPS_IMPORT void ggml_ops_ext_sycl_init();
#endif

namespace {

namespace fs = std::filesystem;

#define TEST_CHECK(cond)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::cerr << "CHECK FAILED at line " << __LINE__ << ": " #cond   \
                      << std::endl;                                          \
            return false;                                                    \
        }                                                                    \
    } while (false)

struct DummyModule : public nn::Module<DummyModule> {
    nn::Linear& child = submodule<nn::Linear>("child");
};

bool test_backend_resolution(ggml_backend_t cpu, ggml_backend_t gpu) {
    nn::Context ctx_none(1024 * 1024);
    TEST_CHECK(ctx_none.backend() == nullptr);

    nn::Context ctx_cpu(1024 * 1024, cpu, true);
    TEST_CHECK(ctx_cpu.backend() == cpu);

    DummyModule mod;
    TEST_CHECK(mod.resolve_backend(ctx_none) == nullptr);
    TEST_CHECK(mod.resolve_backend(ctx_cpu) == cpu);
    TEST_CHECK(mod.child.resolve_backend(ctx_cpu) == cpu);

    if (gpu) {
        mod.to(gpu);
        TEST_CHECK(mod.backend == gpu);
        TEST_CHECK(mod.child.backend == gpu);
        // Module placement overrides Context default backend.
        TEST_CHECK(mod.resolve_backend(ctx_cpu) == gpu);
        TEST_CHECK(mod.child.resolve_backend(ctx_cpu) == gpu);
    }

    ctx_none.set_backend(cpu);
    TEST_CHECK(ctx_none.backend() == cpu);
    return true;
}

bool test_workspace_pool(ggml_backend_t cpu, ggml_backend_t gpu) {
    nn::WorkspacePool pool;
    TEST_CHECK(pool.size() == 0);
    TEST_CHECK(pool.get(nullptr) == nullptr);

    nn::Workspace* ws_cpu1 = pool.get(cpu);
    nn::Workspace* ws_cpu2 = pool.get(cpu);
    TEST_CHECK(ws_cpu1 != nullptr);
    TEST_CHECK(ws_cpu1 == ws_cpu2);
    TEST_CHECK(pool.size() == 1);

    if (gpu) {
        nn::Workspace* ws_gpu1 = pool.get(gpu);
        nn::Workspace* ws_gpu2 = pool.get(gpu);
        TEST_CHECK(ws_gpu1 != nullptr);
        TEST_CHECK(ws_gpu1 == ws_gpu2);
        TEST_CHECK(ws_gpu1 != ws_cpu1);
        TEST_CHECK(pool.size() == 2);
    }

    pool.clear();
    TEST_CHECK(pool.size() == 0);
    return true;
}

bool test_static_graph(ggml_backend_t backend) {
    nn::StaticGraph sg;
    TEST_CHECK(!sg.is_compiled());
    TEST_CHECK(sg.init(backend, nn::ComputePolicy::for_backend(backend), 4 * 1024 * 1024));

    ggml_tensor* x = sg.add_input<float>("x", {4, 2});
    ggml_tensor* bias = sg.add_input<float>("bias", {4, 1});
    TEST_CHECK(sg.allocate_inputs());

    nn::Context& ctx = sg.context();
    ggml_context* gctx = ctx.native_handle();
    // Create non-trivial intermediate ops so gallocr allocates intermediate buffers.
    ggml_tensor* scaled = ggml_scale(gctx, x, 2.0f);
    ggml_tensor* y = ggml_add(gctx, scaled, ggml_repeat(gctx, bias, scaled));

    TEST_CHECK(sg.compile(y, 1024, nullptr, true));
    TEST_CHECK(sg.is_compiled());
    TEST_CHECK(sg.graph_uid() != 0);

    std::vector<float> out(8, 0.0f);
    for (int iter = 0; iter < 5; ++iter) {
        std::vector<float> x_vals(8);
        for (int i = 0; i < 8; ++i) {
            x_vals[static_cast<size_t>(i)] = static_cast<float>(iter * 10 + i) * 0.25f;
        }
        std::vector<float> b_vals = {
            static_cast<float>(iter) + 1.0f,
            static_cast<float>(iter) - 2.0f,
            0.5f * static_cast<float>(iter),
            -0.25f * static_cast<float>(iter)
        };
        sg.set_input(x, x_vals.data(), x_vals.size());
        sg.set_input(bias, b_vals.data(), b_vals.size());
        sg.compute_and_read(out.data(), out.size());

        for (int c = 0; c < 2; ++c) {
            for (int r = 0; r < 4; ++r) {
                const float expected = 2.0f * x_vals[static_cast<size_t>(c * 4 + r)] + b_vals[static_cast<size_t>(r)];
                const float actual = out[static_cast<size_t>(c * 4 + r)];
                TEST_CHECK(std::fabs(actual - expected) < 1e-4f);
            }
        }
    }

    sg.reset();
    TEST_CHECK(!sg.is_compiled());
    TEST_CHECK(sg.graph_uid() == 0);
    return true;
}

bool test_multi_backend_executor(ggml_backend_t cpu, ggml_backend_t gpu) {
    // Single-entry vector preserves fast non-sched execution
    {
        nn::Executor single(std::vector<ggml_backend_t>{cpu});
        TEST_CHECK(!single.is_multi_backend());
    }

    std::vector<ggml_backend_t> backends;
    if (gpu) {
        backends = {gpu, cpu};
    } else {
        // Need at least 2 distinct handles/entries to exercise sched path when GPU is absent
        ggml_backend_t cpu2 = ggml_backend_init_by_name("CPU", nullptr);
        TEST_CHECK(cpu2 != nullptr);
        backends = {cpu, cpu2};
        nn::Context ctx(4 * 1024 * 1024, cpu, true);
        std::vector<float> a_vals = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> b_vals = {10.0f, 20.0f, 30.0f, 40.0f};
        ggml_tensor* a = ctx.input<float>("a", {4}, nn::data::borrow(a_vals));
        ggml_tensor* b = ctx.input<float>("b", {4}, nn::data::borrow(b_vals));
        ggml_tensor* sum = ggml_add(ctx.native_handle(), a, b);
        ggml_cgraph* gf = ctx.build(sum);

        nn::Executor exec(backends);
        TEST_CHECK(exec.is_multi_backend());
        exec.set_tensor_backend(a, cpu);
        exec.set_tensor_backend(b, cpu2);
        exec.prepare(ctx, gf);
        exec.compute(ctx, gf);
        exec.synchronize();

        std::vector<float> out(4, 0.0f);
        ctx.read(sum, out.data(), out.size());
        for (int i = 0; i < 4; ++i) {
            TEST_CHECK(std::fabs(out[static_cast<size_t>(i)] - (a_vals[i] + b_vals[i])) < 1e-5f);
        }
        ggml_backend_free(cpu2);
        return true;
    }

    nn::Context ctx(4 * 1024 * 1024, gpu, true);
    std::vector<float> a_vals = {1.5f, -2.5f, 3.0f, 4.5f};
    std::vector<float> b_vals = {0.5f, 5.5f, -1.0f, 2.5f};
    ggml_tensor* a = ctx.input<float>("a", {4}, nn::data::borrow(a_vals));
    ggml_tensor* b = ctx.input<float>("b", {4}, nn::data::borrow(b_vals));
    ggml_tensor* scaled = ggml_scale(ctx.native_handle(), a, 2.0f);
    ggml_tensor* out_t = ggml_add(ctx.native_handle(), scaled, b);
    ggml_cgraph* gf = ctx.build(out_t);

    nn::Executor exec(backends);
    TEST_CHECK(exec.is_multi_backend());
    exec.set_tensor_backend(scaled, gpu);
    exec.set_tensor_backend(out_t, cpu);
    exec.prepare(ctx, gf);
    exec.compute(ctx, gf);
    exec.synchronize();

    std::vector<float> out(4, 0.0f);
    ggml_backend_tensor_get(out_t, out.data(), 0, out.size() * sizeof(float));
    for (int i = 0; i < 4; ++i) {
        const float expected = 2.0f * a_vals[static_cast<size_t>(i)] + b_vals[static_cast<size_t>(i)];
        TEST_CHECK(std::fabs(out[static_cast<size_t>(i)] - expected) < 1e-4f);
    }
    return true;
}

bool test_debug_dump(ggml_backend_t cpu) {
    const fs::path tmp_dir = fs::temp_directory_path() / "ggml_forge_nn_exec_dump_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);

    std::vector<float> vec = {1.0f, -2.5f, 3.25f, 4.5f};
    // Empty override_dir + unset GGML_FORGE_DUMP_DIR should be a no-op
    nn::debug::dump_vector("noop_vec", vec.data(), vec.size());
    TEST_CHECK(!fs::exists(tmp_dir / "noop_vec.bin"));

    nn::debug::dump_vector("vec", vec.data(), vec.size(), tmp_dir.string());
    const fs::path vec_file = tmp_dir / "vec.bin";
    TEST_CHECK(fs::is_regular_file(vec_file));

    std::ifstream in(vec_file, std::ios::binary);
    std::vector<float> read_back(vec.size(), 0.0f);
    in.read(reinterpret_cast<char*>(read_back.data()), static_cast<std::streamsize>(read_back.size() * sizeof(float)));
    TEST_CHECK(static_cast<bool>(in));
    in.close();
    for (size_t i = 0; i < vec.size(); ++i) {
        TEST_CHECK(std::fabs(read_back[i] - vec[i]) < 1e-6f);
    }

    nn::Context ctx(1024 * 1024, cpu, true);
    ggml_tensor* t = ctx.constant<float>("dbg_tensor", {4}, nn::data::copy(vec));
    nn::Workspace ws(cpu);
    nn::Executor exec(cpu, &ws);
    ggml_tensor* out = ggml_scale(ctx.native_handle(), t, 2.0f);
    ggml_cgraph* gf = ctx.build(out);
    exec.prepare(ctx, gf);
    exec.compute(ctx, gf);
    exec.synchronize();

    nn::debug::dump_tensor("scaled", out, tmp_dir.string());
    const fs::path ten_file = tmp_dir / "scaled.bin";
    TEST_CHECK(fs::is_regular_file(ten_file));
    std::ifstream tin(ten_file, std::ios::binary);
    std::vector<float> t_read(4, 0.0f);
    tin.read(reinterpret_cast<char*>(t_read.data()), static_cast<std::streamsize>(t_read.size() * sizeof(float)));
    TEST_CHECK(static_cast<bool>(tin));
    tin.close();
    for (size_t i = 0; i < vec.size(); ++i) {
        TEST_CHECK(std::fabs(t_read[i] - 2.0f * vec[i]) < 1e-6f);
    }

    fs::remove_all(tmp_dir, ec);
    return true;
}

} // namespace

int main() {
    ggml_backend_load_all();
    ggml_ops_ext_cpu_init();
#ifdef NN_EXEC_TEST_CUDA
    ggml_ops_ext_cuda_init();
#endif
#ifdef NN_EXEC_TEST_SYCL
    ggml_ops_ext_sycl_init();
#endif

    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    if (!cpu) {
        std::cerr << "Failed to initialize CPU backend\n";
        return 1;
    }

    ggml_backend_t gpu = ggml_backend_init_by_name("CUDA0", nullptr);
    if (!gpu) {
        gpu = ggml_backend_init_by_name("SYCL0", nullptr);
    }

    bool ok = true;
    try {
        ok = ok && test_backend_resolution(cpu, gpu);
        ok = ok && test_workspace_pool(cpu, gpu);
        ok = ok && test_static_graph(gpu ? gpu : cpu);
        ok = ok && test_multi_backend_executor(cpu, gpu);
        ok = ok && test_debug_dump(cpu);
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << std::endl;
        ok = false;
    }

    if (gpu) ggml_backend_free(gpu);
    ggml_backend_free(cpu);

    if (!ok) {
        std::cerr << "test_nn_execution FAILED\n";
        return 1;
    }
    std::cout << "test_nn_execution PASSED (gpu=" << (gpu ? "yes" : "no") << ")\n";
    return 0;
}
