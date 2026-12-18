#include "ggml-backend.h"
#include "ggml.h"
#include "nn/nn.h"
#include "runtime/debug_dump.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/workspace.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include "harness/backend_fixture.h"
#include "harness/nn_fixture.h"
#include "harness/test_assert.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct DummyModule : public nn::Module {
    nn::Linear child;
};

bool test_backend_resolution(ggml_backend_t cpu, ggml_backend_t gpu) {
    tensor::Context ctx_none;
    TEST_CHECK(ctx_none.backend() == nullptr);

    tensor::Context ctx_cpu(cpu);
    TEST_CHECK(ctx_cpu.backend() == cpu);

    DummyModule mod;
    TEST_CHECK(mod.resolve_backend(ctx_none) == nullptr);
    TEST_CHECK(mod.resolve_backend(ctx_cpu) == cpu);
    TEST_CHECK(mod.child.resolve_backend(ctx_cpu) == cpu);

    if (gpu) {
        mod.to(gpu);
        TEST_CHECK(mod.backend() == gpu);
        TEST_CHECK(mod.child.backend() == gpu);
        TEST_CHECK(mod.resolve_backend(ctx_cpu) == gpu);
        TEST_CHECK(mod.child.resolve_backend(ctx_cpu) == gpu);
    }

    ctx_none.set_backend(cpu);
    TEST_CHECK(ctx_none.backend() == cpu);
    return true;
}

bool test_workspace_pool(ggml_backend_t cpu, ggml_backend_t gpu) {
    runtime::WorkspacePool pool;
    TEST_CHECK(pool.size() == 0);
    TEST_CHECK(pool.get(nullptr) == nullptr);

    runtime::Workspace* ws_cpu1 = pool.get(cpu);
    runtime::Workspace* ws_cpu2 = pool.get(cpu);
    TEST_CHECK(ws_cpu1 != nullptr);
    TEST_CHECK(ws_cpu1 == ws_cpu2);
    TEST_CHECK(pool.size() == 1);

    if (gpu) {
        runtime::Workspace* ws_gpu1 = pool.get(gpu);
        runtime::Workspace* ws_gpu2 = pool.get(gpu);
        TEST_CHECK(ws_gpu1 != nullptr);
        TEST_CHECK(ws_gpu1 == ws_gpu2);
        TEST_CHECK(ws_gpu1 != ws_cpu1);
        TEST_CHECK(pool.size() == 2);
    }

    pool.clear();
    TEST_CHECK(pool.size() == 0);
    return true;
}

bool test_persistent_graph(ggml_backend_t backend) {
    tensor::Context ctx(backend, runtime::ComputePolicy::for_backend(backend));
    tensor::Tensor x = ctx.input<float>("x", {2, 4});
    tensor::Tensor bias = ctx.input<float>("bias", {1, 4});
    tensor::Tensor y = x * 2.0f + bias;

    runtime::Executor exec(backend, nullptr, ctx.compute_policy());
    runtime::Graph graph = exec.build(ctx, y, {.persistent = true});
    TEST_CHECK(graph.is_valid());
    TEST_CHECK(graph.graph_uid() != 0);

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
        graph.set_input(x, x_vals);
        graph.set_input(bias, b_vals);
        graph.run();
        const std::vector<float> out = graph.read_output<float>(y);

        for (int c = 0; c < 2; ++c) {
            for (int r = 0; r < 4; ++r) {
                const float expected = 2.0f * x_vals[static_cast<size_t>(c * 4 + r)] + b_vals[static_cast<size_t>(r)];
                const float actual = out[static_cast<size_t>(c * 4 + r)];
                TEST_CHECK(std::fabs(actual - expected) < 1e-4f);
            }
        }
    }

    graph.reset();
    TEST_CHECK(!graph.is_valid());
    TEST_CHECK(graph.graph_uid() == 0);
    return true;
}

bool test_multi_backend_executor(ggml_backend_t cpu, ggml_backend_t gpu) {
    {
        runtime::Executor single(std::vector<ggml_backend_t>{cpu});
        TEST_CHECK(!single.is_multi_backend());
    }

    std::vector<ggml_backend_t> backends;
    ggml_backend_t cpu2 = nullptr;
    if (gpu) {
        backends = {gpu, cpu};
    } else {
        cpu2 = ggml_backend_init_by_name("CPU", nullptr);
        TEST_CHECK(cpu2 != nullptr);
        backends = {cpu, cpu2};
    }

    tensor::Context ctx(gpu ? gpu : cpu);
    std::vector<float> a_vals = {1.5f, -2.5f, 3.0f, 4.5f};
    std::vector<float> b_vals = {0.5f, 5.5f, -1.0f, 2.5f};
    tensor::Tensor a = ctx.constant<float>("a", {4}, a_vals);
    tensor::Tensor b = ctx.constant<float>("b", {4}, b_vals);
    tensor::Tensor scaled = (a * 2.0f).pin(gpu ? gpu : cpu);
    tensor::Tensor out_t = (scaled + b).pin(cpu2 ? cpu2 : cpu);

    runtime::Executor exec(backends);
    TEST_CHECK(exec.is_multi_backend());
    runtime::Graph graph = exec.build(ctx, out_t);
    graph.run();

    const std::vector<float> out = graph.read_output<float>(out_t);
    for (int i = 0; i < 4; ++i) {
        const float expected = 2.0f * a_vals[static_cast<size_t>(i)] + b_vals[static_cast<size_t>(i)];
        TEST_CHECK(std::fabs(out[static_cast<size_t>(i)] - expected) < 1e-4f);
    }
    if (cpu2) ggml_backend_free(cpu2);
    return true;
}

bool test_debug_dump(ggml_backend_t cpu) {
    const fs::path tmp_dir = fs::temp_directory_path() / "ggml_forge_nn_exec_dump_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);

    std::vector<float> vec = {1.0f, -2.5f, 3.25f, 4.5f};
    runtime::debug::dump_vector("noop_vec", vec.data(), vec.size());
    TEST_CHECK(!fs::exists(tmp_dir / "noop_vec.bin"));

    runtime::debug::dump_vector("vec", vec.data(), vec.size(), tmp_dir.string());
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

    tensor::Context ctx(cpu);
    tensor::Tensor t = ctx.constant<float>("dbg_tensor", {4}, vec);
    tensor::Tensor out = t * 2.0f;
    runtime::Workspace ws(cpu);
    runtime::Executor exec(cpu, &ws);
    runtime::Graph graph = exec.build(ctx, out);
    graph.run();

    runtime::debug::dump_tensor("scaled", out.raw(), tmp_dir.string());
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

using testing::MemorySource;
using testing::run_single_tensor_graph;

bool test_linear_3d(ggml_backend_t cpu) {
    tensor::Context ctx(cpu);
    const std::vector<float> w_data = {1.0f, 2.0f, -1.0f, 0.5f, -1.0f, 3.0f};
    const std::vector<float> b_data = {0.25f, -0.5f};
    tensor::Tensor w = ctx.constant<float>("lin3d.w", {2, 3}, w_data);
    tensor::Tensor b = ctx.constant<float>("lin3d.b", {2}, b_data);

    nn::Linear lin(w, b);
    lin.to(cpu);

    std::vector<float> x_data(2 * 2 * 3);
    for (size_t i = 0; i < x_data.size(); ++i) x_data[i] = 0.2f * static_cast<float>(i + 1);
    tensor::Tensor x = ctx.constant<float>("lin3d.x", {2, 2, 3}, x_data);

    tensor::Tensor y = lin(ctx, x);
    TEST_CHECK((y.shape() == tensor::Shape{2, 2, 2}));

    const std::vector<float> out = run_single_tensor_graph(cpu, ctx, y);
    for (int batch = 0; batch < 2; ++batch) {
        for (int seq = 0; seq < 2; ++seq) {
            const float* xv = &x_data[(batch * 2 + seq) * 3];
            for (int r = 0; r < 2; ++r) {
                const float ref = xv[0] * w_data[r * 3 + 0] + xv[1] * w_data[r * 3 + 1] +
                                  xv[2] * w_data[r * 3 + 2] + b_data[r];
                TEST_CHECK(std::fabs(out[(batch * 2 + seq) * 2 + r] - ref) < 1e-4f);
            }
        }
    }
    return true;
}

bool test_rms_norm_and_layer_scale(ggml_backend_t cpu) {
    tensor::Context ctx(cpu);
    const std::vector<float> x_data = {1.0f, -2.0f, 3.0f, 4.0f, 0.5f, 0.5f, -0.5f, -0.5f};
    const std::vector<float> rms_w_data = {2.0f, 0.5f, 1.0f, -1.5f};
    tensor::Tensor rms_w = ctx.constant<float>("rms.w", {4}, rms_w_data);
    tensor::Tensor x = ctx.constant<float>("rms.x", {2, 4}, x_data);

    nn::RMSNorm rms(1e-5f);
    rms.weight.bind(rms_w);
    rms.to(cpu);
    tensor::Tensor y_rms = rms(ctx, x);
    const std::vector<float> out_rms = run_single_tensor_graph(cpu, ctx, y_rms);
    for (int col = 0; col < 2; ++col) {
        float sq = 0.0f;
        for (int i = 0; i < 4; ++i) sq += x_data[col * 4 + i] * x_data[col * 4 + i];
        const float inv = 1.0f / std::sqrt(sq / 4.0f + 1e-5f);
        for (int i = 0; i < 4; ++i) {
            const float ref = x_data[col * 4 + i] * inv * rms_w_data[i];
            TEST_CHECK(std::fabs(out_rms[col * 4 + i] - ref) < 1e-4f);
        }
    }

    // LayerScale on [L=2, C=3] and [C=3, L=2] with custom param name "scale"
    tensor::Context ctx2(cpu);
    const std::vector<float> ls_w_data = {2.0f, -3.0f, 0.5f};
    const std::vector<float> x_lc_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}; // [L=2, C=3]
    tensor::Tensor ls_w_cl = ctx2.constant<float>("ls.cl.w", {3}, ls_w_data);
    tensor::Tensor x_cl = ctx2.constant<float>("ls.cl.x", {2, 3}, x_lc_data);
    nn::LayerScale ls_default;
    TEST_CHECK(ls_default.find_parameter("gamma") == &ls_default.gamma);
    ls_default.gamma.bind(ls_w_cl);
    ls_default.to(cpu);
    tensor::Tensor y_cl = ls_default(ctx2, x_cl);

    tensor::Context ctx3(cpu);
    const std::vector<float> x_cl_data = {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f}; // [C=3, L=2]
    tensor::Tensor ls_w_lcn = ctx3.constant<float>("ls.lcn.w", {3}, ls_w_data);
    tensor::Tensor x_lcn = ctx3.constant<float>("ls.lcn.x", {3, 2}, x_cl_data);
    nn::LayerScale ls_scale("scale");
    TEST_CHECK(ls_scale.find_parameter("scale") == &ls_scale.gamma);
    ls_scale.gamma.bind(ls_w_lcn);
    ls_scale.to(cpu);
    tensor::Tensor y_lcn = ls_scale(ctx3, x_lcn);

    const std::vector<float> out_cl = run_single_tensor_graph(cpu, ctx2, y_cl);
    const std::vector<float> out_lcn = run_single_tensor_graph(cpu, ctx3, y_lcn);
    for (int l = 0; l < 2; ++l) {
        for (int c = 0; c < 3; ++c) {
            const float ref = x_lc_data[l * 3 + c] * ls_w_data[c];
            TEST_CHECK(std::fabs(out_cl[l * 3 + c] - ref) < 1e-5f);
            TEST_CHECK(std::fabs(out_lcn[c * 2 + l] - x_cl_data[c * 2 + l] * ls_w_data[c]) < 1e-5f);
        }
    }
    return true;
}

bool test_swiglu_and_snake_beta(ggml_backend_t cpu) {
    nn::SwiGLU sw_default;
    TEST_CHECK(sw_default.find_parameter("gate_proj.weight") == &sw_default.gate_proj.weight);
    TEST_CHECK(sw_default.find_parameter("up_proj.weight") == &sw_default.up_proj.weight);
    TEST_CHECK(sw_default.find_parameter("down_proj.weight") == &sw_default.down_proj.weight);

    nn::SwiGLU sw_fish("w1", "w3", "w2");
    TEST_CHECK(sw_fish.find_parameter("w1.weight") == &sw_fish.gate_proj.weight);
    TEST_CHECK(sw_fish.find_parameter("w3.weight") == &sw_fish.up_proj.weight);
    TEST_CHECK(sw_fish.find_parameter("w2.weight") == &sw_fish.down_proj.weight);

    tensor::Context ctx(cpu);
    const std::vector<float> wg = {1.0f, -0.5f, 0.25f, 0.5f};
    const std::vector<float> wu = {0.5f, 1.0f, -1.0f, 0.25f};
    const std::vector<float> wd = {1.0f, 2.0f, -0.5f, 1.5f};
    const std::vector<float> x_data = {1.0f, -1.0f, 0.5f, 2.0f};
    sw_fish.gate_proj.weight.bind(ctx.constant<float>("sw.wg", {2, 2}, wg));
    sw_fish.up_proj.weight.bind(ctx.constant<float>("sw.wu", {2, 2}, wu));
    sw_fish.down_proj.weight.bind(ctx.constant<float>("sw.wd", {2, 2}, wd));
    sw_fish.to(cpu);
    tensor::Tensor y_sw = sw_fish(ctx, ctx.constant<float>("sw.x", {2, 2}, x_data));
    const std::vector<float> out_sw = run_single_tensor_graph(cpu, ctx, y_sw);
    auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
    for (int col = 0; col < 2; ++col) {
        const float* xv = &x_data[col * 2];
        float h[2] = {};
        for (int r = 0; r < 2; ++r) {
            const float g = xv[0] * wg[r * 2 + 0] + xv[1] * wg[r * 2 + 1];
            const float u = xv[0] * wu[r * 2 + 0] + xv[1] * wu[r * 2 + 1];
            h[r] = silu(g) * u;
        }
        for (int r = 0; r < 2; ++r) {
            const float ref = h[0] * wd[r * 2 + 0] + h[1] * wd[r * 2 + 1];
            TEST_CHECK(std::fabs(out_sw[col * 2 + r] - ref) < 1e-4f);
        }
    }

    // SnakeBeta: [C=2, L=3]
    tensor::Context ctx_sn(cpu);
    const std::vector<float> sn_x = {0.2f, -0.4f, 0.7f, 1.1f, -0.8f, 0.3f};
    const std::vector<float> sn_a = {1.5f, 2.0f};
    const std::vector<float> sn_b = {0.5f, 4.0f};
    nn::SnakeBeta snake;
    snake.alpha.bind(ctx_sn.constant<float>("sn.a", {2}, sn_a));
    snake.beta.bind(ctx_sn.constant<float>("sn.b", {2}, sn_b));
    snake.to(cpu);
    tensor::Tensor y_sn = snake(ctx_sn, ctx_sn.constant<float>("sn.x", {2, 3}, sn_x));
    const std::vector<float> out_sn = run_single_tensor_graph(cpu, ctx_sn, y_sn);
    for (int c = 0; c < 2; ++c) {
        for (int l = 0; l < 3; ++l) {
            const float v = sn_x[c * 3 + l];
            const float s = std::sin(sn_a[c] * v);
            const float ref = v + (s * s) / sn_b[c];
            TEST_CHECK(std::fabs(out_sn[c * 3 + l] - ref) < 1e-4f);
        }
    }
    return true;
}

bool test_causal_convs(ggml_backend_t cpu) {
    // 1. CausalConv1d auto_extra_pad (k=3, stride=2) on [C=1, L=5] -> [1, 3]
    {
        tensor::Context ctx(cpu);
        const std::vector<float> w_data = {1.0f, 2.0f, 3.0f};
        const std::vector<float> x_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        nn::CausalConv1d cc(3, 2, 1, 1);
        cc.conv.weight.bind(ctx.constant<float>("cc.w", {1, 1, 3}, w_data));
        cc.to(cpu);
        tensor::Tensor y = cc(ctx, ctx.constant<float>("cc.x", {1, 5}, x_data));
        TEST_CHECK((y.shape() == tensor::Shape{1, 3}));
        const std::vector<float> out = run_single_tensor_graph(cpu, ctx, y);
        TEST_CHECK(std::fabs(out[0] - (0.0f * 1 + 1.0f * 2 + 2.0f * 3)) < 1e-4f);
        TEST_CHECK(std::fabs(out[1] - (2.0f * 1 + 3.0f * 2 + 4.0f * 3)) < 1e-4f);
        TEST_CHECK(std::fabs(out[2] - (4.0f * 1 + 5.0f * 2 + 0.0f * 3)) < 1e-4f);
    }

    // 2. CausalConv1d::fixed_pad (stride=1, left_pad=2, k=3) on [C=1, L=4] -> [1, 4]
    {
        tensor::Context ctx(cpu);
        const std::vector<float> w_data = {1.0f, 1.0f, 1.0f};
        const std::vector<float> x_data = {1.0f, 2.0f, 3.0f, 4.0f};
        nn::CausalConv1d cc(nn::CausalConv1d::fixed_pad, 1, 1, 1, 2);
        cc.conv.weight.bind(ctx.constant<float>("cc2.w", {1, 1, 3}, w_data));
        cc.to(cpu);
        tensor::Tensor y = cc(ctx, ctx.constant<float>("cc2.x", {1, 4}, x_data));
        TEST_CHECK((y.shape() == tensor::Shape{1, 4}));
        const std::vector<float> out = run_single_tensor_graph(cpu, ctx, y);
        TEST_CHECK(std::fabs(out[0] - 1.0f) < 1e-4f);
        TEST_CHECK(std::fabs(out[1] - 3.0f) < 1e-4f);
        TEST_CHECK(std::fabs(out[2] - 6.0f) < 1e-4f);
        TEST_CHECK(std::fabs(out[3] - 9.0f) < 1e-4f);
    }

    // 3. CausalConvTranspose1d (k=4, stride=2 -> auto trim = 2, raw len = 8 -> [1, 6])
    {
        tensor::Context ctx(cpu);
        const std::vector<float> w_data = {1.0f, 1.0f, 1.0f, 1.0f};
        const std::vector<float> x_data = {1.0f, 2.0f, 3.0f};
        nn::CausalConvTranspose1d ct(4, 2, 1);
        ct.conv.weight.bind(ctx.constant<float>("ct.w", {1, 1, 4}, w_data));
        ct.to(cpu);
        tensor::Tensor y = ct(ctx, ctx.constant<float>("ct.x", {1, 3}, x_data));
        TEST_CHECK((y.shape() == tensor::Shape{1, 6}));
        const std::vector<float> out = run_single_tensor_graph(cpu, ctx, y);
        const float expected[6] = {1.0f, 1.0f, 3.0f, 3.0f, 5.0f, 5.0f};
        for (int i = 0; i < 6; ++i) {
            TEST_CHECK(std::fabs(out[i] - expected[i]) < 1e-4f);
        }
    }
    return true;
}

bool test_host_embedding_table_and_causal_mask() {
    MemorySource src;
    const std::vector<float> f32_rows = {
        1.0f, 2.0f, 3.0f, 4.0f,
        -1.0f, 0.5f, 2.5f, -3.5f,
        0.0f, 1.0f, -1.0f, 2.0f
    };
    std::vector<uint8_t> f32_bytes(f32_rows.size() * sizeof(float));
    std::memcpy(f32_bytes.data(), f32_rows.data(), f32_bytes.size());
    src.add("f32.weight", GGML_TYPE_F32, {4, 3}, std::move(f32_bytes));

    std::vector<float> q_src(64);
    for (int i = 0; i < 64; ++i) q_src[i] = std::sin(0.25f * static_cast<float>(i));
    const size_t q_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, 32);
    std::vector<uint8_t> q8_bytes(2 * q_row_bytes);
    const ggml_type_traits* q8_traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    TEST_CHECK(q8_traits != nullptr && q8_traits->from_float_ref != nullptr);
    q8_traits->from_float_ref(q_src.data(), q8_bytes.data(), 32);
    q8_traits->from_float_ref(q_src.data() + 32, q8_bytes.data() + q_row_bytes, 32);
    src.add("q8.weight", GGML_TYPE_Q8_0, {32, 2}, std::move(q8_bytes));

    nn::HostEmbeddingTable f32_tbl;
    std::optional<size_t> f32_idx;
    TEST_CHECK(f32_tbl.load(src, "f32.weight", &f32_idx));
    TEST_CHECK(f32_idx.has_value() && *f32_idx == 0);
    TEST_CHECK(f32_tbl.dim() == 4 && f32_tbl.rows() == 3);
    const int32_t ids_f32[2] = {2, 0};
    std::vector<float> out_f32;
    TEST_CHECK(f32_tbl.lookup_f32(ids_f32, 2, out_f32));
    TEST_CHECK(out_f32.size() == 8);
    for (int i = 0; i < 4; ++i) {
        TEST_CHECK(std::fabs(out_f32[i] - f32_rows[8 + i]) < 1e-6f);
        TEST_CHECK(std::fabs(out_f32[4 + i] - f32_rows[i]) < 1e-6f);
    }

    nn::HostEmbeddingTable q8_tbl;
    std::optional<size_t> q8_idx;
    TEST_CHECK(q8_tbl.load(src, "q8.weight", &q8_idx));
    TEST_CHECK(q8_idx.has_value() && *q8_idx == 1);
    TEST_CHECK(q8_tbl.dim() == 32 && q8_tbl.rows() == 2);
    std::vector<float> acc(32, 1.0f), scratch;
    q8_tbl.add_row_f32(1, acc.data(), scratch);
    for (int i = 0; i < 32; ++i) {
        TEST_CHECK(std::fabs(acc[i] - (1.0f + q_src[32 + i])) < 0.02f);
    }

    const std::vector<float> full_m = nn::F::causal_mask(4, 2, -1);
    const std::vector<float> win_m = nn::F::causal_mask(4, 2, 2);
    TEST_CHECK(full_m.size() == 32 && win_m.size() == 32);
    for (int h = 0; h < 2; ++h) {
        const size_t base = static_cast<size_t>(h) * 16;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                const float fv = full_m[base + r * 4 + c];
                TEST_CHECK((c <= r) ? (fv == 0.0f) : (fv < -1e8f));
                const float wv = win_m[base + r * 4 + c];
                const bool in_win = (c <= r) && ((r - c) < 2);
                TEST_CHECK(in_win ? (wv == 0.0f) : (wv < -1e8f));
            }
        }
    }
    return true;
}

} // namespace

int main() {
    testing::init_ops_backends();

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
        ok = ok && test_persistent_graph(gpu ? gpu : cpu);
        ok = ok && test_multi_backend_executor(cpu, gpu);
        ok = ok && test_debug_dump(cpu);
        ok = ok && test_linear_3d(cpu);
        ok = ok && test_rms_norm_and_layer_scale(cpu);
        ok = ok && test_swiglu_and_snake_beta(cpu);
        ok = ok && test_causal_convs(cpu);
        ok = ok && test_host_embedding_table_and_causal_mask();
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
