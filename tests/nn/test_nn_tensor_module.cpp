#include "ggml-backend.h"
#include "ggml.h"
#include "io/load.h"
#include "nn/nn.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include "harness/backend_fixture.h"
#include "harness/nn_fixture.h"
#include "harness/test_assert.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

namespace {

template <typename T>
std::vector<uint8_t> to_bytes(const std::vector<T>& values) {
    std::vector<uint8_t> raw(values.size() * sizeof(T));
    if (!values.empty()) {
        std::memcpy(raw.data(), values.data(), raw.size());
    }
    return raw;
}

std::vector<float> run_graph(ggml_backend_t backend, tensor::Context& ctx, const tensor::Tensor& out) {
    return testing::run_single_tensor_graph(backend, ctx, out);
}

bool near(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol;
}

bool test_nd_tensor_pixel_shuffle_and_ops(ggml_backend_t cpu) {
    tensor::Context ctx(cpu);

    // 6D PixelShuffle: [B=1, C=2, r1=2, r2=2, H=2, W=3] -> permute({0,1,4,2,5,3}) -> reshape({1,2,4,6})
    constexpr int64_t B = 1, C = 2, r1 = 2, r2 = 2, H = 2, W = 3;
    std::vector<float> ps_in(B * C * r1 * r2 * H * W);
    for (size_t i = 0; i < ps_in.size(); ++i) {
        ps_in[i] = static_cast<float>(i + 1);
    }
    tensor::Tensor x = ctx.constant<float>("ps_in", {B, C, r1, r2, H, W}, ps_in);
    TEST_CHECK(x.ndim() == 6);
    TEST_CHECK((x.shape() == tensor::Shape{1, 2, 2, 2, 2, 3}));

    tensor::Tensor permuted = x.permute({0, 1, 4, 2, 5, 3});
    TEST_CHECK((permuted.shape() == tensor::Shape{1, 2, 2, 2, 3, 2}));
    tensor::Tensor shuffled = permuted.reshape({B, C, H * r1, W * r2});
    TEST_CHECK((shuffled.shape() == tensor::Shape{1, 2, 4, 6}));

    std::vector<float> got = run_graph(cpu, ctx, shuffled);
    TEST_CHECK(got.size() == ps_in.size());
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t i1 = 0; i1 < r1; ++i1) {
                    for (int64_t w = 0; w < W; ++w) {
                        for (int64_t i2 = 0; i2 < r2; ++i2) {
                            const int64_t out_h = h * r1 + i1;
                            const int64_t out_w = w * r2 + i2;
                            const size_t src_idx = static_cast<size_t>(
                                ((((b * C + c) * r1 + i1) * r2 + i2) * H + h) * W + w);
                            const size_t dst_idx = static_cast<size_t>(
                                ((b * C + c) * (H * r1) + out_h) * (W * r2) + out_w);
                            TEST_CHECK(near(got[dst_idx], ps_in[src_idx]));
                        }
                    }
                }
            }
        }
    }

    // Slice / Chunk / Cat + Broadcast ops + 4D Matmul + Softmax
    tensor::Context ctx2(cpu);
    std::vector<float> lhs_v(2 * 1 * 3 * 4);
    for (size_t i = 0; i < lhs_v.size(); ++i) lhs_v[i] = static_cast<float>(i % 7) - 3.0f;
    std::vector<float> rhs_v(1 * 2 * 4 * 5);
    for (size_t i = 0; i < rhs_v.size(); ++i) rhs_v[i] = static_cast<float>(i % 5) * 0.25f - 0.5f;
    std::vector<float> bias_v(2 * 1 * 1 * 5, 1.0f);

    tensor::Tensor lhs = ctx2.constant<float>("lhs", {2, 1, 3, 4}, lhs_v);
    tensor::Tensor rhs = ctx2.constant<float>("rhs", {1, 2, 4, 5}, rhs_v);
    tensor::Tensor bias = ctx2.constant<float>("bias", {2, 1, 1, 5}, bias_v);

    tensor::Tensor mm = lhs.matmul(rhs); // [2, 2, 3, 5]
    TEST_CHECK((mm.shape() == tensor::Shape{2, 2, 3, 5}));
    tensor::Tensor shifted = (mm + bias) * 0.5f;
    tensor::Tensor probs = shifted.softmax(-1);
    TEST_CHECK((probs.shape() == tensor::Shape{2, 2, 3, 5}));

    std::vector<tensor::Tensor> parts = probs.chunk(2, 0);
    TEST_CHECK(parts.size() == 2);
    TEST_CHECK((parts[0].shape() == tensor::Shape{1, 2, 3, 5}));
    tensor::Tensor merged = tensor::Tensor::cat({parts[1], parts[0]}, 0);
    TEST_CHECK((merged.shape() == tensor::Shape{2, 2, 3, 5}));

    std::vector<float> mm_got = run_graph(cpu, ctx2, merged);
    TEST_CHECK(mm_got.size() == static_cast<size_t>(2 * 2 * 3 * 5));
    for (int row = 0; row < 2 * 2 * 3; ++row) {
        float row_sum = 0.0f;
        for (int col = 0; col < 5; ++col) {
            row_sum += mm_got[row * 5 + col];
        }
        TEST_CHECK(near(row_sum, 1.0f, 1e-4f));
    }
    return true;
}

bool test_conv3d_5d_and_groupnorm_345d(ggml_backend_t cpu) {
    // 5D Conv3d [B=1, C=2, D=2, H=3, W=3] -> [1, 1, 1, 2, 2]
    struct Conv3dMod final : public nn::Module {
        nn::Conv3d conv;
    } mod3d;
    testing::MemorySource src3d;
    std::vector<float> w3d(2 * 2 * 2 * 2 * 1, 0.5f);
    std::vector<float> b3d(1, 0.25f);
    src3d.add({
        "conv.weight", GGML_TYPE_F32, {2 * 2 * 2 * 2, 1}, {2, 2, 2, 2, 1},
        tensor::Layout::identity(), w3d.size() * sizeof(float)
    }, to_bytes(w3d));
    src3d.add("conv.bias", GGML_TYPE_F32, {1}, to_bytes(b3d));
    TEST_CHECK(static_cast<bool>(io::load_into(mod3d, src3d, cpu)));

    tensor::Context ctx(cpu);
    std::vector<float> vol(1 * 2 * 2 * 3 * 3, 1.0f);
    tensor::Tensor x5 = ctx.constant<float>("x5", {1, 2, 2, 3, 3}, vol);
    tensor::Tensor y5 = mod3d.conv(x5);
    TEST_CHECK((y5.shape() == tensor::Shape{1, 1, 1, 2, 2}));
    std::vector<float> y5_got = run_graph(cpu, ctx, y5);
    TEST_CHECK(y5_got.size() == 4);
    for (float v : y5_got) {
        TEST_CHECK(near(v, 8.25f, 1e-3f));
    }

    // GroupNorm across 3D [2, 4, 8], 4D [2, 4, 2, 4], 5D [2, 4, 2, 2, 2]
    nn::GroupNorm gn(nn::GroupNormOptions{.num_groups = 2, .num_channels = 4, .eps = 1e-5f, .affine = true});
    testing::MemorySource src_gn;
    std::vector<float> gn_w(4, 1.0f), gn_b(4, 0.0f);
    src_gn.add("weight", GGML_TYPE_F32, {4}, to_bytes(gn_w));
    src_gn.add("bias", GGML_TYPE_F32, {4}, to_bytes(gn_b));
    TEST_CHECK(static_cast<bool>(io::load_into(gn, src_gn, cpu)));

    tensor::Context ctx_gn(cpu);
    std::vector<float> gn_in(2 * 4 * 2 * 2 * 2);
    for (size_t i = 0; i < gn_in.size(); ++i) {
        gn_in[i] = static_cast<float>(i % 8) - 3.5f;
    }
    tensor::Tensor t3 = ctx_gn.constant<float>("t3", {2, 4, 8}, gn_in);
    tensor::Tensor t4 = t3.reshape({2, 4, 2, 4});
    tensor::Tensor t5 = t3.reshape({2, 4, 2, 2, 2});

    tensor::Tensor o3 = gn(t3);
    tensor::Tensor o4 = gn(t4);
    tensor::Tensor o5 = gn(t5);
    TEST_CHECK((o3.shape() == tensor::Shape{2, 4, 8}));
    TEST_CHECK((o4.shape() == tensor::Shape{2, 4, 2, 4}));
    TEST_CHECK((o5.shape() == tensor::Shape{2, 4, 2, 2, 2}));

    runtime::Executor exec(cpu);
    runtime::Graph graph = exec.build(ctx_gn, {o3, o4, o5});
    graph.run();

    const std::vector<float> v3 = graph.read_output<float>(o3);
    const std::vector<float> v4 = graph.read_output<float>(o4);
    const std::vector<float> v5 = graph.read_output<float>(o5);
    TEST_CHECK(v3.size() == gn_in.size() && v4.size() == gn_in.size() && v5.size() == gn_in.size());
    for (size_t i = 0; i < gn_in.size(); ++i) {
        TEST_CHECK(near(v3[i], v4[i], 1e-4f));
        TEST_CHECK(near(v3[i], v5[i], 1e-4f));
    }
    return true;
}

bool test_unified_module_sequential_buffers_and_strict_loading(ggml_backend_t cpu) {
    // Zero-macro C++23 aggregate composite module
    struct AggregateBlock final : public nn::Module {
        nn::Linear fc1{4, 6, true};
        nn::LayerNorm norm{nn::LayerNormOptions{.normalized_dim = 6}};
        nn::SiLU act;
        nn::Linear fc2{6, 2, false};
        nn::Sequential seq;
        int hidden = 6;
    } model;

    model.seq.add<nn::Linear>("l1", 2, 3, true);
    model.seq.add<nn::ReLU>("relu");
    model.seq.add<nn::Linear>("l2", 3, 2, false);

    TEST_CHECK(model.fc1.weight.spec().logical_shape == tensor::Shape({4, 6}));
    TEST_CHECK(model.fc1.bias.is_required());
    TEST_CHECK(!model.fc2.bias.is_required());
    TEST_CHECK(model.norm.gamma.spec().logical_shape == tensor::Shape({6}));
    TEST_CHECK(model.seq.size() == 3);

    int mod_count = 0;
    model.apply([&](nn::Module&) { ++mod_count; });
    TEST_CHECK(mod_count >= 9);

    // Dynamic LibTorch-style fallback + move safety
    struct DynamicBlock final : public nn::Module {
        nn::Linear member_fc{2, 2, false};
        std::unique_ptr<nn::Linear> heap_fc = std::make_unique<nn::Linear>(2, 2, false);
        DynamicBlock() {
            register_module("member_fc", member_fc);
            register_module("heap_fc", *heap_fc);
        }
    };
    DynamicBlock dyn;
    ggml_init_params gp{ggml_tensor_overhead() * 4, nullptr, true};
    ggml_context* gctx = ggml_init(gp);
    ggml_tensor* buf_t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 4);
    dyn.register_buffer("inv_freq", buf_t);
    TEST_CHECK(dyn.find_buffer("inv_freq") == buf_t);

    DynamicBlock dyn_moved = std::move(dyn);
    TEST_CHECK(dyn_moved.find_buffer("inv_freq") == buf_t);
    TEST_CHECK(dyn_moved.find_parameter("member_fc.weight") == &dyn_moved.member_fc.weight);
    TEST_CHECK(dyn_moved.find_parameter("heap_fc.weight") == &dyn_moved.heap_fc->weight);
    int buf_hits = 0;
    dyn_moved.for_each_buffer([&](std::string_view name, ggml_tensor* ptr) {
        if (name == "inv_freq" && ptr == buf_t) ++buf_hits;
    });
    TEST_CHECK(buf_hits == 1);
    ggml_free(gctx);

    // strict=true mismatch diagnostics
    testing::MemorySource partial_src;
    partial_src.add("fc1.weight", GGML_TYPE_F32, {4, 6}, to_bytes(std::vector<float>(24, 0.1f)));
    partial_src.add("fc1.bias", GGML_TYPE_F32, {6}, to_bytes(std::vector<float>(6, 0.0f)));
    partial_src.add("unexpected.key", GGML_TYPE_F32, {2}, to_bytes(std::vector<float>(2, 1.0f)));
    partial_src.add("fc2.weight", GGML_TYPE_F32, {5, 2}, to_bytes(std::vector<float>(10, 0.1f)));

    io::LoadResult strict_res = io::load_into(model, partial_src, cpu, {.strict = true});
    TEST_CHECK(!strict_res);
    TEST_CHECK(!strict_res.unexpected_keys.empty());
    TEST_CHECK(!strict_res.shape_mismatches.empty());
    TEST_CHECK(!strict_res.missing_keys.empty());

    // Execute Sequential with valid weights
    testing::MemorySource seq_src;
    std::vector<float> l1_w = {1.0f, -1.0f, 0.5f, 2.0f, -1.0f, 0.5f};
    std::vector<float> l1_b = {0.0f, 0.0f, 0.5f};
    std::vector<float> l2_w = {1.0f, 2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    seq_src.add("l1.weight", GGML_TYPE_F32, {2, 3}, to_bytes(l1_w));
    seq_src.add("l1.bias", GGML_TYPE_F32, {3}, to_bytes(l1_b));
    seq_src.add("l2.weight", GGML_TYPE_F32, {3, 2}, to_bytes(l2_w));
    TEST_CHECK(static_cast<bool>(io::load_into(model.seq, seq_src, cpu)));

    tensor::Context ctx(cpu);
    std::vector<float> x_v = {1.0f, 2.0f};
    tensor::Tensor x = ctx.constant<float>("x", {1, 2}, x_v);
    tensor::Tensor y = model.seq(x);
    TEST_CHECK((y.shape() == tensor::Shape{1, 2}));
    std::vector<float> got = run_graph(cpu, ctx, y);
    TEST_CHECK(near(got[0], 8.5f, 1e-4f));
    TEST_CHECK(near(got[1], 5.5f, 1e-4f));

    // Also verify nn::F::linear without explicit Context argument
    const nn::Parameter* l1_w_param = model.seq.find_parameter("l1.weight");
    TEST_CHECK(l1_w_param != nullptr && l1_w_param->is_bound());
    tensor::Context fctx(cpu);
    tensor::Tensor fx = fctx.constant<float>("fx", {1, 2}, x_v);
    tensor::Tensor fw = fctx.wrap(l1_w_param->tensor());
    tensor::Tensor flin = nn::F::linear(fx, fw);
    TEST_CHECK(flin.ctx() == &fctx && (flin.shape() == tensor::Shape{1, 3}));

    // Non-strict loading
    testing::MemorySource loose_src;
    loose_src.add("weight", GGML_TYPE_F32, {4, 6}, to_bytes(std::vector<float>(24, 0.1f)));
    loose_src.add("bias", GGML_TYPE_F32, {6}, to_bytes(std::vector<float>(6, 0.0f)));
    loose_src.add("extra.unused", GGML_TYPE_F32, {2}, to_bytes(std::vector<float>(2, 1.0f)));

    AggregateBlock partial_model;
    io::LoadResult loose_res = io::load_into(partial_model.fc1, loose_src, cpu, {.strict = false});
    TEST_CHECK(static_cast<bool>(loose_res));
    TEST_CHECK(loose_res.missing_keys.empty());
    TEST_CHECK(loose_res.unexpected_keys.size() == 1);

    AggregateBlock loose_full;
    io::LoadResult loose_full_res = io::load_into(loose_full, loose_src, cpu, {.strict = false});
    TEST_CHECK(static_cast<bool>(loose_full_res));
    TEST_CHECK(!loose_full_res.missing_keys.empty());
    TEST_CHECK(loose_full_res.unexpected_keys.size() == 3);
    return true;
}

bool test_multi_backend_pinning(ggml_backend_t cpu, ggml_backend_t gpu) {
    struct TwoStage final : public nn::Module {
        nn::Linear stage0{4, 4, false};
        nn::Linear stage1{4, 2, false};
    } mod;

    std::vector<float> w0(16, 0.0f);
    for (int i = 0; i < 4; ++i) w0[i * 4 + i] = 2.0f;
    std::vector<float> w1(8, 1.0f);

    testing::MemorySource src;
    src.add("stage0.weight", GGML_TYPE_F32, {4, 4}, to_bytes(w0));
    src.add("stage1.weight", GGML_TYPE_F32, {4, 2}, to_bytes(w1));

    ggml_backend_t b0 = gpu ? gpu : cpu;
    ggml_backend_t b1 = cpu;
    TEST_CHECK(static_cast<bool>(io::load_into(mod, src, [&](std::string_view p) {
        return p.rfind("stage0.", 0) == 0 ? b0 : b1;
    })));
    mod.stage0.to(b0);
    mod.stage1.to(b1);

    tensor::Context ctx(b1);
    std::vector<float> x_v = {1.0f, 2.0f, 3.0f, 4.0f};
    tensor::Tensor x = ctx.constant<float>("x", {1, 4}, x_v);
    tensor::Tensor h = mod.stage0(x).silu().pin(b0);
    tensor::Tensor y = mod.stage1(h);
    TEST_CHECK(!ctx.pinned_backends().empty());

    std::vector<ggml_backend_t> backends;
    backends.push_back(b0);
    if (b1 != b0) backends.push_back(b1);

    runtime::Executor exec(backends, ctx.compute_policy());
    runtime::Graph graph = exec.build(ctx, y);
    graph.run();

    const std::vector<float> got = graph.read_output<float>(y);
    float expected = 0.0f;
    for (float v : x_v) {
        const float z = 2.0f * v;
        expected += z / (1.0f + std::exp(-z));
    }
    TEST_CHECK(got.size() == 2);
    TEST_CHECK(near(got[0], expected, 1e-2f));
    TEST_CHECK(near(got[1], expected, 1e-2f));
    return true;
}

} // namespace

int main() {
    testing::init_ops_backends();
    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    if (!cpu) {
        std::cerr << "Failed to init CPU backend\n";
        return 1;
    }
    ggml_backend_t gpu = ggml_backend_init_by_name("CUDA0", nullptr);

    bool ok = true;
    try {
        ok = ok && test_nd_tensor_pixel_shuffle_and_ops(cpu);
        ok = ok && test_conv3d_5d_and_groupnorm_345d(cpu);
        ok = ok && test_unified_module_sequential_buffers_and_strict_loading(cpu);
        ok = ok && test_multi_backend_pinning(cpu, gpu);
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        ok = false;
    }

    if (gpu) ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    if (!ok) {
        std::cerr << "test_nn_tensor_module FAILED\n";
        return 1;
    }
    std::cout << "test_nn_tensor_module PASSED\n";
    return 0;
}
