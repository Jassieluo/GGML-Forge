#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "nn/nn.h"
#include "ops/contracts/quantization.h"
#include "ops/ops.h"

#include "harness/backend_fixture.h"
#include "harness/test_assert.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct SyntheticModule : public nn::Module<SyntheticModule> {
    nn::Linear& proj = submodule<nn::Linear>("proj");
    nn::Conv1d& conv = submodule<nn::Conv1d>("conv");
    nn::Embedding& emb = submodule<nn::Embedding>("emb");
    nn::Parameter& table = parameter(
        "table", nn::Parameter::required(nn::Shape{16, 4}, nn::Parameter::Usage::lookup_table));
};

bool test_quantization_contracts() {
    using namespace ggml_ops_ext;
    TEST_CHECK(ops_parse_storage_type("q4_k") == GGML_TYPE_Q4_K);
    TEST_CHECK(ops_parse_storage_type("MXFP4") == GGML_TYPE_MXFP4);
    TEST_CHECK(ops_parse_storage_type("bf16") == GGML_TYPE_BF16);
    TEST_CHECK(ops_parse_storage_type("nope") == GGML_TYPE_COUNT);
    TEST_CHECK(std::string(ops_storage_type_name(GGML_TYPE_Q6_K)) == "Q6_K");

    TEST_CHECK(ops_is_supported_quant_weight(GGML_TYPE_Q6_K));
    TEST_CHECK(ops_is_supported_quant_weight(GGML_TYPE_IQ4_XS));
    TEST_CHECK(ops_is_supported_quant_weight(GGML_TYPE_MXFP4));
    TEST_CHECK(!ops_is_supported_quant_weight(GGML_TYPE_F16));
    TEST_CHECK(!ops_is_supported_quant_weight(GGML_TYPE_BF16));
    TEST_CHECK(!ops_is_supported_quant_weight(GGML_TYPE_F32));

    const auto lin = ops_direct_storage_capability(ops_parameter_usage::linear_weight);
    const auto c1d = ops_direct_storage_capability(ops_parameter_usage::conv1d_weight);
    const auto emb = ops_direct_storage_capability(ops_parameter_usage::embedding_weight);
    const auto lut = ops_direct_storage_capability(ops_parameter_usage::lookup_table);
    TEST_CHECK(lin.supports(GGML_TYPE_Q6_K) && lin.supports(GGML_TYPE_MXFP4) && lin.supports(GGML_TYPE_BF16));
    TEST_CHECK(c1d.supports(GGML_TYPE_Q5_K) && c1d.supports(GGML_TYPE_IQ4_NL) && c1d.supports(GGML_TYPE_BF16));
    TEST_CHECK(emb.supports(GGML_TYPE_Q4_0) && emb.supports(GGML_TYPE_Q8_0) && !emb.supports(GGML_TYPE_Q4_K));
    TEST_CHECK(lut.supports(GGML_TYPE_F32) && !lut.supports(GGML_TYPE_F16));

    SyntheticModule mod;
    TEST_CHECK(mod.proj.weight.sensitivity() == nn::Parameter::Sensitivity::normal);
    TEST_CHECK(mod.emb.weight.sensitivity() == nn::Parameter::Sensitivity::high);
    TEST_CHECK(mod.table.sensitivity() == nn::Parameter::Sensitivity::high);
    mod.conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    TEST_CHECK(mod.conv.weight.sensitivity() == nn::Parameter::Sensitivity::high);
    const nn::ModelSchema schema = mod.schema();
    const auto* conv_schema = schema.find("conv.weight");
    TEST_CHECK(conv_schema != nullptr && conv_schema->sensitivity == nn::Parameter::Sensitivity::high);
    const std::string schema_json = schema.to_json();
    TEST_CHECK(schema_json.find("\"sensitivity\":\"high\"") != std::string::npos);
    TEST_CHECK(schema_json.find("\"sensitivity\":\"normal\"") != std::string::npos);
    return true;
}

bool test_gpu_f16_compute_policy(ggml_backend_t cpu) {
    TEST_CHECK(nn::ComputePolicy::gpu_f16().activation_type == GGML_TYPE_F16);
    TEST_CHECK(nn::ComputePolicy::for_backend(cpu).activation_type == GGML_TYPE_F32);

    ggml_backend_dev_t gpu_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        const std::string name = ggml_backend_dev_name(dev) ? ggml_backend_dev_name(dev) : "";
        bool supported_gpu = false;
#if defined(FORGE_TEST_USE_CUDA) || defined(GGML_USE_CUDA)
        supported_gpu |= (name.rfind("CUDA", 0) == 0);
#endif
#if defined(FORGE_TEST_USE_SYCL) || defined(GGML_USE_SYCL)
        supported_gpu |= (name.rfind("SYCL", 0) == 0);
#endif
        if (supported_gpu) {
            gpu_dev = dev;
            break;
        }
    }
    if (!gpu_dev) {
        std::cout << "No GPU backend available; skipping GPU F16 conv policy check" << std::endl;
        return true;
    }

    ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    if (!gpu) {
        std::cout << "Failed to initialize GPU backend; skipping GPU F16 conv policy check" << std::endl;
        return true;
    }
    struct BackendGuard {
        ggml_backend_t b;
        ~BackendGuard() { if (b) ggml_backend_free(b); }
    } gpu_guard{gpu};

    TEST_CHECK(nn::ComputePolicy::for_backend(gpu).activation_type == GGML_TYPE_F16);
    TEST_CHECK(nn::ComputePolicy::for_backend(gpu, false).activation_type == GGML_TYPE_F32);

    const fs::path tmp_dir = fs::temp_directory_path() / "forge_gpu_f16_conv_policy_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{tmp_dir};

    const fs::path gguf_path = tmp_dir / "conv_f32.gguf";
    std::vector<float> conv_w(3 * 32 * 32);
    std::vector<float> conv_b(32);
    for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = std::cos(static_cast<float>(i) * 0.05f) * 0.2f;
    for (size_t i = 0; i < conv_b.size(); ++i) conv_b[i] = static_cast<float>(i) * 0.005f;
    {
        gguf_context* g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "test_conv");
        const size_t csz = ggml_tensor_overhead() * 8 + (conv_w.size() + conv_b.size()) * sizeof(float) + 4096;
        ggml_context* m = ggml_init({csz, nullptr, false});
        ggml_tensor* tw = ggml_new_tensor_3d(m, GGML_TYPE_F32, 3, 32, 32);
        ggml_set_name(tw, "conv.weight");
        std::memcpy(tw->data, conv_w.data(), conv_w.size() * sizeof(float));
        gguf_add_tensor(g, tw);
        ggml_tensor* tb = ggml_new_tensor_1d(m, GGML_TYPE_F32, 32);
        ggml_set_name(tb, "conv.bias");
        std::memcpy(tb->data, conv_b.data(), conv_b.size() * sizeof(float));
        gguf_add_tensor(g, tb);
        TEST_CHECK(gguf_write_to_file(g, gguf_path.string().c_str(), false));
        gguf_free(g);
        ggml_free(m);
    }

    struct ConvOnlyModule : public nn::Module<ConvOnlyModule> {
        nn::Conv1d& conv = submodule<nn::Conv1d>("conv");
    };
    ConvOnlyModule model;
    nn::io::GGUFSource src(gguf_path.string());
    TEST_CHECK(static_cast<bool>(nn::io::load_into(model, src, gpu)));
    model.to(gpu);

    std::vector<float> in_data(32 * 24, 0.25f);
    auto run_conv = [&](const nn::ComputePolicy& policy, bool expect_f16_node, std::vector<float>& out) -> bool {
        nn::Context ctx(8 * 1024 * 1024, gpu, true);
        ctx.set_compute_policy(policy);
        ggml_tensor* x = ctx.input<float>("x", {32, 24, 1}, nn::data::borrow(in_data));
        ggml_tensor* y = model.conv(ctx, x);
        TEST_CHECK(y != nullptr && y->type == GGML_TYPE_F32);
        nn::Workspace ws(gpu);
        nn::Executor exec(gpu, &ws, policy);
        ggml_cgraph* gf = ctx.build(y);
        bool saw_f16 = false;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            if (ggml_graph_node(gf, i)->type == GGML_TYPE_F16) {
                saw_f16 = true;
                break;
            }
        }
        TEST_CHECK(saw_f16 == expect_f16_node);
        exec.prepare(ctx, gf);
        exec.compute(ctx, gf);
        out.resize(static_cast<size_t>(ggml_nelements(y)));
        ctx.read(y, out.data(), out.size());
        return true;
    };

    std::vector<float> out_f32, out_f16;
    if (!run_conv(nn::ComputePolicy::default_policy(), false, out_f32)) return false;
    if (!run_conv(nn::ComputePolicy::for_backend(gpu), true, out_f16)) return false;
    TEST_CHECK(out_f32.size() == out_f16.size() && !out_f32.empty());
    for (size_t i = 0; i < out_f32.size(); ++i) {
        TEST_CHECK(std::abs(out_f32[i] - out_f16[i]) < 0.05f);
    }
    return true;
}

bool test_shared_workspace_and_compute_policy(ggml_backend_t cpu) {
    nn::Workspace ws(cpu);
    TEST_CHECK(static_cast<bool>(ws));

    nn::Executor exec_a(cpu, &ws);
    nn::Executor exec_b(cpu, &ws, nn::ComputePolicy::fast_cpu());
    TEST_CHECK(exec_a.workspace() == &ws);
    TEST_CHECK(exec_b.workspace() == &ws);

    nn::Context ctx(8 * 1024 * 1024, true);
    std::vector<float> x_vals(32, 0.25f);
    std::vector<ggml_fp16_t> w_vals(32 * 16);
    for (size_t i = 0; i < w_vals.size(); ++i) {
        w_vals[i] = ggml_fp32_to_fp16(std::sin(static_cast<float>(i) * 0.1f));
    }

    ggml_tensor* x = ctx.input<float>("x", {32, 1}, nn::data::borrow(x_vals));
    ggml_tensor* w = ctx.empty<ggml_fp16_t>("w", {32, 16});
    ggml_tensor* out_default = nn::functional::linear(
        ctx.native_handle(), x, w, nullptr, cpu, nn::ComputePolicy::default_policy());
    ggml_tensor* out_fast = nn::functional::linear(
        ctx.native_handle(), x, w, nullptr, cpu, exec_b.compute_policy());

    // Default CPU policy inserts F16->F32 cast; fast_cpu keeps native F16 weight.
    TEST_CHECK(out_default->src[0]->type == GGML_TYPE_F32);
    TEST_CHECK(out_fast->src[0]->type == GGML_TYPE_F16);

    // Also verify nn::Linear::forward propagates Context::compute_policy().
    nn::Context layer_ctx(4 * 1024 * 1024, true);
    layer_ctx.set_compute_policy(nn::ComputePolicy::fast_cpu());
    nn::Linear layer(w, nullptr);
    layer.to(cpu);
    ggml_tensor* layer_out = layer(layer_ctx, x);
    TEST_CHECK(layer_out->src[0]->type == GGML_TYPE_F16);

    ggml_cgraph* gf_a = ctx.build(out_default);
    exec_a.prepare(ctx, gf_a);
    ctx.write(w, w_vals.data(), w_vals.size());
    exec_a.compute(ctx, gf_a);
    TEST_CHECK(exec_a.buffer_size() > 0);
    std::vector<float> res_a(16);
    ctx.read(out_default, res_a.data(), res_a.size());

    ggml_cgraph* gf_b = ctx.build(out_fast);
    exec_b.prepare(ctx, gf_b);
    ctx.write(w, w_vals.data(), w_vals.size());
    exec_b.compute(ctx, gf_b);
    std::vector<float> res_b(16);
    ctx.read(out_fast, res_b.data(), res_b.size());

    for (size_t i = 0; i < res_a.size(); ++i) {
        TEST_CHECK(std::abs(res_a[i] - res_b[i]) < 1e-4f);
    }
    return true;
}

bool test_auto_hook_without_manual_acquire(ggml_backend_t cpu) {
    // Intentionally do NOT call acquire_ops_hook() before computing a virtual Conv1d node.
    nn::Context ctx(8 * 1024 * 1024, true);
    std::vector<float> w_data(3 * 4 * 2, 0.5f);
    std::vector<float> x_data(4 * 6, 1.0f);
    ggml_tensor* w = ctx.empty<float>("w", {3, 4, 2});
    ggml_tensor* x = ctx.input<float>("x", {4, 6, 1}, nn::data::borrow(x_data));
    ggml_tensor* y = nn::functional::conv1d(ctx.native_handle(), x, w, nullptr, 1, 0, 1, 1, cpu);
    TEST_CHECK(y != nullptr && y->ne[0] == 2 && y->ne[1] == 4);

    nn::Executor exec(cpu);
    ggml_cgraph* gf = ctx.build(y);
    exec.prepare(ctx, gf);
    ctx.write(w, w_data.data(), w_data.size());
    exec.compute(ctx, gf);

    std::vector<float> out(8);
    ctx.read(y, out.data(), out.size());
    for (float v : out) {
        TEST_CHECK(std::abs(v - 6.0f) < 1e-4f); // 3 * 4 * (1.0 * 0.5)
    }

    // Also verify failing virtual op propagates GGML_STATUS_FAILED instead of silent zero output.
    nn::Context bad_ctx(2 * 1024 * 1024, true);
    ggml_tensor* bad_w = bad_ctx.empty<float>("bw", {3, 4, 2});
    ggml_tensor* bad_x = bad_ctx.empty<float>("bx", {6, 4, 1});
    ggml_tensor* bad_srcs[2] = {bad_w, bad_x};
    int64_t bad_ne[3] = {4, 2, 1};
    ggml_tensor* bad_node = ggml_ops_ext::ops_new_virtual_node(
        bad_ctx.native_handle(),
        ggml_ops_ext::ops_virt_op_type::GGML_OP_OPS_VIRT_CONV_1D,
        GGML_TYPE_F32,
        3,
        bad_ne,
        2,
        bad_srcs);
    // Intentionally leave op_params zeroed -> groups=0, stride=0 -> invalid kernel.
    ggml_backend_buffer_t bad_buf = ggml_backend_alloc_ctx_tensors(bad_ctx.native_handle(), cpu);
    ggml_cgraph* bad_gf = bad_ctx.build(bad_node);
    const ggml_status bad_status = ggml_ops_ext::ops_backend_graph_compute(cpu, bad_gf);
    ggml_backend_buffer_free(bad_buf);
    TEST_CHECK(bad_status == GGML_STATUS_FAILED);
    return true;
}

bool test_forge_quantize_roundtrip(const fs::path& exe_dir, ggml_backend_t cpu) {
#ifdef _WIN32
    const fs::path qtool = exe_dir / "forge-quantize.exe";
#else
    const fs::path qtool = exe_dir / "forge-quantize";
#endif
    if (!fs::exists(qtool)) {
        std::cerr << "Missing forge-quantize tool at: " << qtool.string() << std::endl;
        return false;
    }

    const fs::path tmp_dir = fs::temp_directory_path() / "forge_quantize_roundtrip_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir);

    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{tmp_dir};

    SyntheticModule ref_model;
    const nn::ModelSchema schema = nn::ModelSchema::from(ref_model);
    const fs::path schema_path = tmp_dir / "schema.json";
    {
        std::ofstream out(schema_path);
        out << schema.to_json();
    }

    const fs::path f32_path = tmp_dir / "model.f32.gguf";
    std::vector<float> proj_w(256 * 64);
    std::vector<float> proj_b(64);
    std::vector<float> conv_w(3 * 256 * 64);
    std::vector<float> conv_b(64);
    std::vector<float> emb_w(64 * 32);
    std::vector<float> table_w(16 * 4);
    for (size_t i = 0; i < proj_w.size(); ++i) proj_w[i] = std::sin(static_cast<float>(i) * 0.03f) * 0.4f;
    for (size_t i = 0; i < proj_b.size(); ++i) proj_b[i] = static_cast<float>(i) * 0.01f;
    for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = std::cos(static_cast<float>(i) * 0.05f) * 0.3f;
    for (size_t i = 0; i < conv_b.size(); ++i) conv_b[i] = -static_cast<float>(i) * 0.005f;
    for (size_t i = 0; i < emb_w.size(); ++i) emb_w[i] = std::sin(static_cast<float>(i) * 0.07f);
    for (size_t i = 0; i < table_w.size(); ++i) table_w[i] = static_cast<float>(i) * 0.1f;

    {
        gguf_context* g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "test_synth");
        gguf_set_val_str(g, "test.marker", "preserved");

        const size_t csz = ggml_tensor_overhead() * 12 +
                           (proj_w.size() + proj_b.size() + conv_w.size() + conv_b.size() +
                            emb_w.size() + table_w.size()) * sizeof(float) + 4096;
        ggml_context* m = ggml_init({csz, nullptr, false});
        auto add_t = [&](const char* name, ggml_tensor* t, const std::vector<float>& data) {
            ggml_set_name(t, name);
            std::memcpy(t->data, data.data(), data.size() * sizeof(float));
            gguf_add_tensor(g, t);
        };
        add_t("proj.weight", ggml_new_tensor_2d(m, GGML_TYPE_F32, 256, 64), proj_w);
        add_t("proj.bias", ggml_new_tensor_1d(m, GGML_TYPE_F32, 64), proj_b);
        add_t("conv.weight", ggml_new_tensor_3d(m, GGML_TYPE_F32, 3, 256, 64), conv_w);
        add_t("conv.bias", ggml_new_tensor_1d(m, GGML_TYPE_F32, 64), conv_b);
        add_t("emb.weight", ggml_new_tensor_2d(m, GGML_TYPE_F32, 64, 32), emb_w);
        add_t("table", ggml_new_tensor_2d(m, GGML_TYPE_F32, 16, 4), table_w);

        TEST_CHECK(gguf_write_to_file(g, f32_path.string().c_str(), false));
        gguf_free(g);
        ggml_free(m);
    }

    for (const std::string& qtarget : {std::string("Q4_K_M"), std::string("Q6_K")}) {
        const fs::path q_path = tmp_dir / ("model." + qtarget + ".gguf");
        const std::string inner_cmd = "\"" + qtool.string() + "\" --input \"" + f32_path.string() +
                                      "\" --output \"" + q_path.string() + "\" --type " + qtarget +
                                      " --schema \"" + schema_path.string() + "\" --threads 2";
#ifdef _WIN32
        const std::string cmd = "\"" + inner_cmd + "\"";
#else
        const std::string cmd = inner_cmd;
#endif
        const int rc = std::system(cmd.c_str());
        TEST_CHECK(rc == 0);
        TEST_CHECK(fs::exists(q_path));

        nn::io::GGUFSource src(q_path.string());
        const gguf_context* meta = src.metadata_context();
        const int64_t marker_key = gguf_find_key(meta, "test.marker");
        TEST_CHECK(marker_key >= 0 && std::string(gguf_get_val_str(meta, marker_key)) == "preserved");

        SyntheticModule q_model;
        nn::io::LoadResult loaded = nn::io::load_into(q_model, src, cpu);
        TEST_CHECK(static_cast<bool>(loaded));
        q_model.to(cpu);

        if (qtarget == "Q6_K") {
            TEST_CHECK(q_model.proj.weight.storage_type() == GGML_TYPE_Q6_K);
            TEST_CHECK(q_model.conv.weight.storage_type() == GGML_TYPE_Q6_K);
            // Embedding excludes K-quants so high-sensitivity falls back to Q8_0.
            TEST_CHECK(q_model.emb.weight.storage_type() == GGML_TYPE_Q8_0);
        } else {
            TEST_CHECK(q_model.proj.weight.storage_type() == GGML_TYPE_Q4_K);
            TEST_CHECK(q_model.conv.weight.storage_type() == GGML_TYPE_Q6_K);
            TEST_CHECK(q_model.emb.weight.storage_type() == GGML_TYPE_Q8_0);
        }
        TEST_CHECK(q_model.table.storage_type() == GGML_TYPE_F32);

        // Run forward pass on quantized Conv1d via nn::Executor (input [C_in, L_in, B]).
        nn::Context run_ctx(16 * 1024 * 1024, cpu, true);
        std::vector<float> conv_in(256 * 6, 0.1f);
        ggml_tensor* cx = run_ctx.input<float>("cx", {256, 6, 1}, nn::data::borrow(conv_in));
        ggml_tensor* cy = q_model.conv(run_ctx, cx);
        TEST_CHECK(cy != nullptr && cy->ne[0] == 64 && cy->ne[1] == 4);

        nn::Workspace ws(cpu);
        nn::Executor exec(cpu, &ws);
        ggml_cgraph* gf = run_ctx.build(cy);
        exec.prepare(run_ctx, gf);
        exec.compute(run_ctx, gf);

        std::vector<float> actual(64 * 4);
        run_ctx.read(cy, actual.data(), actual.size());

        // Compare against F32 CPU reference on first output frame.
        for (int oc = 0; oc < 64; ++oc) {
            float ref = conv_b[oc];
            for (int ic = 0; ic < 256; ++ic) {
                for (int k = 0; k < 3; ++k) {
                    ref += conv_w[k + 3 * (ic + 256 * oc)] * 0.1f;
                }
            }
            TEST_CHECK(std::abs(actual[oc] - ref) < 0.08f);
        }
    }

    // Verify Sensitivity::low allows Q4_K even on conv1d_weight under Q4_K_M.
    {
        struct LowSensConvModule : public nn::Module<LowSensConvModule> {
            nn::Conv1d& conv = submodule<nn::Conv1d>("conv");
            LowSensConvModule() {
                conv.weight.set_sensitivity(nn::Parameter::Sensitivity::low);
            }
        } low_mod;
        const fs::path low_schema_path = tmp_dir / "low_schema.json";
        {
            std::ofstream out(low_schema_path);
            out << nn::ModelSchema::from(low_mod).to_json();
        }
        const fs::path low_f32_path = tmp_dir / "low.f32.gguf";
        {
            gguf_context* g = gguf_init_empty();
            const size_t csz = ggml_tensor_overhead() * 4 + conv_w.size() * sizeof(float) + 1024;
            ggml_context* m = ggml_init({csz, nullptr, false});
            ggml_tensor* t = ggml_new_tensor_3d(m, GGML_TYPE_F32, 3, 256, 64);
            ggml_set_name(t, "conv.weight");
            std::memcpy(t->data, conv_w.data(), conv_w.size() * sizeof(float));
            gguf_add_tensor(g, t);
            TEST_CHECK(gguf_write_to_file(g, low_f32_path.string().c_str(), false));
            gguf_free(g);
            ggml_free(m);
        }
        const fs::path low_q4_path = tmp_dir / "low.Q4_K_M.gguf";
        const std::string inner_cmd = "\"" + qtool.string() + "\" --input \"" + low_f32_path.string() +
                                      "\" --output \"" + low_q4_path.string() + "\" --type Q4_K_M" +
                                      " --schema \"" + low_schema_path.string() + "\" --threads 2";
#ifdef _WIN32
        const std::string cmd = "\"" + inner_cmd + "\"";
#else
        const std::string cmd = inner_cmd;
#endif
        TEST_CHECK(std::system(cmd.c_str()) == 0);
        nn::io::GGUFSource src(low_q4_path.string());
        LowSensConvModule q_low;
        TEST_CHECK(static_cast<bool>(nn::io::load_into(q_low, src, cpu)));
        q_low.to(cpu);
        TEST_CHECK(q_low.conv.weight.storage_type() == GGML_TYPE_Q4_K);
    }
    return true;
}

} // namespace

int main(int /*argc*/, char** argv) {
    testing::init_ops_backends();

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        std::cerr << "CPU backend device not found" << std::endl;
        return 1;
    }
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    if (!cpu) {
        std::cerr << "Failed to initialize CPU backend" << std::endl;
        return 1;
    }

    const fs::path exe_dir = fs::weakly_canonical(fs::path(argv[0])).parent_path();
    bool ok = true;
    ok &= test_quantization_contracts();
    ok &= test_auto_hook_without_manual_acquire(cpu);
    ok &= test_shared_workspace_and_compute_policy(cpu);
    ok &= test_gpu_f16_compute_policy(cpu);
    ok &= test_forge_quantize_roundtrip(exe_dir, cpu);

    ggml_backend_free(cpu);
    std::cout << (ok ? "test_quantize_and_workspace PASSED" : "test_quantize_and_workspace FAILED")
              << std::endl;
    return ok ? 0 : 1;
}
