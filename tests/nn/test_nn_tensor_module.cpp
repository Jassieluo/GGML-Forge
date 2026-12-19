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

bool test_pytorch_style_tensor_ops(ggml_backend_t cpu) {
    auto expect_throws = [](auto&& fn) -> bool {
        try {
            fn();
            return false;
        } catch (const std::exception&) {
            return true;
        }
    };

    {
        tensor::Context ctx(cpu);
        tensor::Tensor base = ctx.arange<float>("arange", 1.0f, 7.0f, 1.0f).reshape({2, 3});
        TEST_CHECK((base.size() == tensor::Shape{2, 3}));
        TEST_CHECK(base.size(0) == 2 && base.size(-1) == 3);

        tensor::Tensor ones_t = ctx.ones<float>("ones", {2, 3});
        tensor::Tensor cloned_plus_ones = base.clone() + ones_t;
        tensor::Tensor cast_f16 = base.to(GGML_TYPE_F16).to(GGML_TYPE_F32);

        tensor::Tensor ar_int = ctx.arange<int32_t>("ar_i", 5);
        TEST_CHECK((ar_int.shape() == tensor::Shape{5}));
        TEST_CHECK(ar_int.dtype() == GGML_TYPE_I32);

        // Slice with step, narrow, select
        tensor::Tensor stepped = base.slice(1, 0, INT64_MAX, 2); // [[1, 3], [4, 6]]
        TEST_CHECK((stepped.shape() == tensor::Shape{2, 2}));
        tensor::Tensor narrowed = base.narrow(1, 1, 2); // [[2, 3], [5, 6]]
        TEST_CHECK((narrowed.shape() == tensor::Shape{2, 2}));
        tensor::Tensor selected = base.select(0, -1); // [4, 5, 6]
        TEST_CHECK((selected.shape() == tensor::Shape{3}));

        runtime::Executor exec(cpu);
        runtime::Graph graph = exec.build(
            ctx,
            {cloned_plus_ones, cast_f16, stepped, narrowed, selected});
        graph.run();

        const std::vector<float> clone_v = graph.read_output<float>(cloned_plus_ones);
        const std::vector<float> cast_v = graph.read_output<float>(cast_f16);
        for (size_t i = 0; i < 6; ++i) {
            TEST_CHECK(near(clone_v[i], static_cast<float>(i + 2)));
            TEST_CHECK(near(cast_v[i], static_cast<float>(i + 1), 1e-2f));
        }

        const std::vector<float> stepped_v = graph.read_output<float>(stepped);
        TEST_CHECK(near(stepped_v[0], 1.0f) && near(stepped_v[1], 3.0f) &&
                   near(stepped_v[2], 4.0f) && near(stepped_v[3], 6.0f));

        const std::vector<float> narrowed_v = graph.read_output<float>(narrowed);
        TEST_CHECK(near(narrowed_v[0], 2.0f) && near(narrowed_v[3], 6.0f));

        const std::vector<float> selected_v = graph.read_output<float>(selected);
        TEST_CHECK(near(selected_v[0], 4.0f) && near(selected_v[2], 6.0f));
    }

    {
        // expand, expand_as, repeat (up to 5D), movedim, unflatten, t, mT
        tensor::Context ctx(cpu);
        tensor::Tensor v = ctx.constant<float>("v", {1, 3}, std::vector<float>{1.0f, 2.0f, 3.0f});
        tensor::Tensor exp = v.expand({2, 2, 3});
        TEST_CHECK((exp.shape() == tensor::Shape{2, 2, 3}));
        tensor::Tensor exp_keep = v.expand({2, -1, 3});
        TEST_CHECK((exp_keep.shape() == tensor::Shape{2, 1, 3}));
        tensor::Tensor target = ctx.zeros<float>("tgt", {2, 2, 3});
        TEST_CHECK((v.expand_as(target).shape() == tensor::Shape{2, 2, 3}));

        tensor::Tensor rep5 = v.repeat({2, 1, 2, 1, 2}); // [2, 1, 2, 1, 6]
        TEST_CHECK((rep5.shape() == tensor::Shape{2, 1, 2, 1, 6}));

        tensor::Tensor m3 = ctx.arange<float>("m3", 0.0f, 24.0f, 1.0f).reshape({2, 3, 4});
        tensor::Tensor md = m3.movedim(0, -1); // [3, 4, 2]
        TEST_CHECK((md.shape() == tensor::Shape{3, 4, 2}));

        tensor::Tensor uf = m3.unflatten(2, {2, -1}); // [2, 3, 2, 2]
        TEST_CHECK((uf.shape() == tensor::Shape{2, 3, 2, 2}));

        tensor::Tensor mat2 = ctx.arange<float>("mat2", 0.0f, 6.0f, 1.0f).reshape({2, 3});
        tensor::Tensor mat2_t = mat2.t();
        TEST_CHECK((mat2_t.shape() == tensor::Shape{3, 2}));

        tensor::Tensor m3_mt = m3.mT(); // [2, 4, 3]
        TEST_CHECK((m3_mt.shape() == tensor::Shape{2, 4, 3}));

        runtime::Executor exec(cpu);
        runtime::Graph graph = exec.build(ctx, {exp, rep5, md, mat2_t});
        graph.run();

        const std::vector<float> exp_vals = graph.read_output<float>(exp);
        TEST_CHECK(exp_vals.size() == 12);
        for (size_t i = 0; i < exp_vals.size(); ++i) {
            TEST_CHECK(near(exp_vals[i], static_cast<float>((i % 3) + 1)));
        }

        const std::vector<float> rep_vals = graph.read_output<float>(rep5);
        TEST_CHECK(rep_vals.size() == 24);
        TEST_CHECK(near(rep_vals[0], 1.0f) && near(rep_vals[3], 1.0f) && near(rep_vals[5], 3.0f));

        const std::vector<float> md_v = graph.read_output<float>(md);
        // md[0, 0, 0] == m3[0, 0, 0] == 0, md[0, 0, 1] == m3[1, 0, 0] == 12
        TEST_CHECK(near(md_v[0], 0.0f) && near(md_v[1], 12.0f));

        const std::vector<float> mt_v = graph.read_output<float>(mat2_t);
        TEST_CHECK(near(mt_v[0], 0.0f) && near(mt_v[1], 3.0f) && near(mt_v[2], 1.0f));
    }

    {
        // chunk (non-divisible), split, unbind, stack, index_select (with outer > 1), roll, flip
        tensor::Context ctx(cpu);
        tensor::Tensor seq = ctx.arange<float>("seq", 1.0f, 6.0f, 1.0f); // [5] = {1,2,3,4,5}
        std::vector<tensor::Tensor> chunks = seq.chunk(2); // default dim=0 -> {3, 2}
        TEST_CHECK(chunks.size() == 2 && (chunks[0].shape() == tensor::Shape{3}) &&
                   (chunks[1].shape() == tensor::Shape{2}));
        std::vector<tensor::Tensor> sp1 = seq.split(2); // {2, 2, 1}
        TEST_CHECK(sp1.size() == 3 && sp1[0].size(0) == 2 && sp1[1].size(0) == 2 && sp1[2].size(0) == 1);
        std::vector<tensor::Tensor> sp2 = seq.split(std::vector<int64_t>{1, 4}, 0);
        TEST_CHECK(sp2.size() == 2 && sp2[0].size(0) == 1 && sp2[1].size(0) == 4);

        tensor::Tensor stacked = tensor::stack({chunks[1], chunks[1]}, 1); // [2, 2]
        TEST_CHECK((stacked.shape() == tensor::Shape{2, 2}));
        std::vector<tensor::Tensor> unbound = stacked.unbind(0);
        TEST_CHECK(unbound.size() == 2 && (unbound[0].shape() == tensor::Shape{2}));

        // index_select with outer > 1: shape [2, 3, 2], select along dim=1 with indices [2, 0]
        tensor::Tensor t3 = ctx.arange<float>("t3", 0.0f, 12.0f, 1.0f).reshape({2, 3, 2});
        tensor::Tensor idx = ctx.constant<int32_t>("idx", {2}, std::vector<int32_t>{2, 0});
        tensor::Tensor sel = t3.index_select(1, idx); // [2, 2, 2]
        TEST_CHECK((sel.shape() == tensor::Shape{2, 2, 2}));

        // roll +1 and -1
        tensor::Tensor r_pos_t = seq.roll(1, 0);  // {5,1,2,3,4}
        tensor::Tensor r_neg_t = seq.roll(-1, 0); // {2,3,4,5,1}

        // flip along {0, 1}
        tensor::Tensor m2 = ctx.arange<float>("m2", 0.0f, 6.0f, 1.0f).reshape({2, 3});
        tensor::Tensor flipped_t = m2.flip({0, 1}); // {5,4,3,2,1,0}

        runtime::Executor exec(cpu);
        runtime::Graph graph = exec.build(ctx, {sel, r_pos_t, r_neg_t, flipped_t});
        graph.run();

        const std::vector<float> sel_v = graph.read_output<float>(sel);
        // batch 0: row 2 -> {4, 5}, row 0 -> {0, 1}; batch 1: row 2 -> {10, 11}, row 0 -> {6, 7}
        TEST_CHECK(near(sel_v[0], 4.0f) && near(sel_v[2], 0.0f) &&
                   near(sel_v[4], 10.0f) && near(sel_v[6], 6.0f));

        const std::vector<float> r_pos = graph.read_output<float>(r_pos_t);
        const std::vector<float> r_neg = graph.read_output<float>(r_neg_t);
        TEST_CHECK(near(r_pos[0], 5.0f) && near(r_pos[1], 1.0f));
        TEST_CHECK(near(r_neg[0], 2.0f) && near(r_neg[4], 1.0f));

        const std::vector<float> flipped = graph.read_output<float>(flipped_t);
        TEST_CHECK(near(flipped[0], 5.0f) && near(flipped[5], 0.0f));
    }

    {
        // matmul 1D/ND variants & bmm
        tensor::Context ctx(cpu);
        tensor::Tensor a1 = ctx.constant<float>("a1", {3}, std::vector<float>{1.0f, 2.0f, 3.0f});
        tensor::Tensor b1 = ctx.constant<float>("b1", {3}, std::vector<float>{4.0f, 5.0f, 6.0f});
        tensor::Tensor dot = a1.matmul(b1);
        TEST_CHECK(dot.shape().empty());

        tensor::Tensor mat = ctx.constant<float>("mat", {2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6});
        tensor::Tensor mv = mat.matmul(b1); // [2]
        TEST_CHECK((mv.shape() == tensor::Shape{2}));

        tensor::Tensor v2 = ctx.constant<float>("v2", {2}, std::vector<float>{10.0f, 1.0f});
        tensor::Tensor vm = v2.matmul(mat); // [3]
        TEST_CHECK((vm.shape() == tensor::Shape{3}));

        tensor::Tensor bmm_a = ctx.arange<float>("ba", 1.0f, 13.0f, 1.0f).reshape({2, 2, 3});
        tensor::Tensor bmm_b = ctx.ones<float>("bb", {2, 3, 2});
        tensor::Tensor bmm_out = bmm_a.bmm(bmm_b);
        TEST_CHECK((bmm_out.shape() == tensor::Shape{2, 2, 2}));

        runtime::Executor exec(cpu);
        runtime::Graph graph = exec.build(ctx, {dot, mv, vm, bmm_out});
        graph.run();

        TEST_CHECK(near(graph.read_output<float>(dot)[0], 32.0f));

        const std::vector<float> mv_v = graph.read_output<float>(mv);
        TEST_CHECK(near(mv_v[0], 32.0f) && near(mv_v[1], 77.0f));

        const std::vector<float> vm_v = graph.read_output<float>(vm);
        TEST_CHECK(near(vm_v[0], 14.0f) && near(vm_v[1], 25.0f) && near(vm_v[2], 36.0f));

        const std::vector<float> bmm_v = graph.read_output<float>(bmm_out);
        TEST_CHECK(near(bmm_v[0], 6.0f) && near(bmm_v[2], 15.0f) && near(bmm_v[4], 24.0f));
    }

    {
        // reductions: sum, mean, var, std, argmax, cumsum
        tensor::Context ctx(cpu);
        tensor::Tensor m = ctx.constant<float>("m", {2, 3}, std::vector<float>{1.0f, 3.0f, 2.0f, 4.0f, 6.0f, 8.0f});
        tensor::Tensor s_all = m.sum();
        TEST_CHECK(s_all.shape().empty());
        tensor::Tensor m_all = m.mean();
        TEST_CHECK(m_all.shape().empty());

        tensor::Tensor s_d0 = m.sum(0, false); // {3}: {5, 9, 10}
        TEST_CHECK((s_d0.shape() == tensor::Shape{3}));

        tensor::Tensor m_d1_kd = m.mean(1, true); // {2, 1}: {2, 6}
        TEST_CHECK((m_d1_kd.shape() == tensor::Shape{2, 1}));

        tensor::Tensor var_u = m.var(1, true, false); // row0=[1,3,2] mean=2 -> (1+1+0)/2 = 1; row1=[4,6,8] mean=6 -> (4+0+4)/2 = 4
        TEST_CHECK((var_u.shape() == tensor::Shape{2}));
        tensor::Tensor std_u = m.std(1, true, false);

        tensor::Tensor arg_d1 = m.argmax(1, true); // {2, 1}: {1, 2}
        TEST_CHECK((arg_d1.shape() == tensor::Shape{2, 1}));

        tensor::Tensor cs0 = m.cumsum(0); // {2, 3}: {{1,3,2}, {5,9,10}}
        TEST_CHECK((cs0.shape() == tensor::Shape{2, 3}));

        runtime::Executor exec(cpu);
        runtime::Graph graph = exec.build(
            ctx,
            {s_all, m_all, s_d0, m_d1_kd, var_u, std_u, arg_d1, cs0});
        graph.run();

        TEST_CHECK(near(graph.read_output<float>(s_all)[0], 24.0f));
        TEST_CHECK(near(graph.read_output<float>(m_all)[0], 4.0f));

        const std::vector<float> s_d0_v = graph.read_output<float>(s_d0);
        TEST_CHECK(near(s_d0_v[0], 5.0f) && near(s_d0_v[1], 9.0f) && near(s_d0_v[2], 10.0f));

        const std::vector<float> m_d1_v = graph.read_output<float>(m_d1_kd);
        TEST_CHECK(near(m_d1_v[0], 2.0f) && near(m_d1_v[1], 6.0f));

        const std::vector<float> var_v = graph.read_output<float>(var_u);
        TEST_CHECK(near(var_v[0], 1.0f) && near(var_v[1], 4.0f));
        const std::vector<float> std_v = graph.read_output<float>(std_u);
        TEST_CHECK(near(std_v[0], 1.0f) && near(std_v[1], 2.0f));

        const std::vector<int32_t> arg_v = graph.read_output<int32_t>(arg_d1);
        TEST_CHECK(arg_v.size() == 2 && arg_v[0] == 1 && arg_v[1] == 2);

        const std::vector<float> cs0_v = graph.read_output<float>(cs0);
        TEST_CHECK(near(cs0_v[0], 1.0f) && near(cs0_v[3], 5.0f) && near(cs0_v[5], 10.0f));
    }

    {
        // elementwise math & left scalar ops
        tensor::Context ctx(cpu);
        tensor::Tensor t = ctx.constant<float>("t", {4}, std::vector<float>{0.0f, 1.0f, 4.0f, -2.0f});
        tensor::Tensor c_min_t = t.clamp_min(0.5f);
        tensor::Tensor c_max_t = t.clamp_max(2.0f);
        tensor::Tensor lsub_t = 10.0f - t;

        tensor::Tensor pos = ctx.constant<float>("pos", {2}, std::vector<float>{1.0f, 4.0f});
        tensor::Tensor rsq_t = pos.rsqrt();
        tensor::Tensor ldiv_t = 8.0f / pos;
        tensor::Tensor p3_t = pos.pow(2.0f);
        tensor::Tensor p_half_t = pos.pow(-0.5f);
        tensor::Tensor sm_diff_t = pos.log_softmax(-1) - pos.softmax(-1).log();

        tensor::Tensor neg_t = ctx.constant<float>("nt", {3}, std::vector<float>{-1.6f, 0.0f, 2.3f});
        tensor::Tensor sgn_t = neg_t.sign();
        tensor::Tensor flr_t = neg_t.floor();
        tensor::Tensor ceil_t = neg_t.ceil();
        tensor::Tensor rnd_t = neg_t.round();
        tensor::Tensor lrelu_t = neg_t.leaky_relu(0.1f);
        tensor::Tensor neg_out = neg_t.neg();
        tensor::Tensor l1p_t = pos.log1p();
        tensor::Tensor sin_t = pos.sin();
        tensor::Tensor cos_t = pos.cos();
        tensor::Tensor elu_t = neg_t.elu();
        tensor::Tensor gelu_erf_t = neg_t.gelu_erf();
        tensor::Tensor gelu_quick_t = neg_t.gelu_quick();

        runtime::Executor exec(cpu);
        runtime::Graph graph = exec.build(
            ctx,
            {
                c_min_t, c_max_t, lsub_t, rsq_t, ldiv_t, p3_t, p_half_t, sm_diff_t,
                sgn_t, flr_t, ceil_t, rnd_t, lrelu_t, neg_out, l1p_t, sin_t, cos_t,
                elu_t, gelu_erf_t, gelu_quick_t,
            });
        graph.run();

        const std::vector<float> c_min = graph.read_output<float>(c_min_t);
        const std::vector<float> c_max = graph.read_output<float>(c_max_t);
        TEST_CHECK(near(c_min[0], 0.5f) && near(c_min[2], 4.0f));
        TEST_CHECK(near(c_max[2], 2.0f) && near(c_max[3], -2.0f));

        const std::vector<float> lsub = graph.read_output<float>(lsub_t);
        TEST_CHECK(near(lsub[0], 10.0f) && near(lsub[3], 12.0f));

        const std::vector<float> rsq = graph.read_output<float>(rsq_t);
        const std::vector<float> ldiv = graph.read_output<float>(ldiv_t);
        const std::vector<float> p3 = graph.read_output<float>(p3_t);
        const std::vector<float> p_half = graph.read_output<float>(p_half_t);
        TEST_CHECK(near(rsq[0], 1.0f) && near(rsq[1], 0.5f));
        TEST_CHECK(near(ldiv[0], 8.0f) && near(ldiv[1], 2.0f));
        TEST_CHECK(near(p3[1], 16.0f) && near(p_half[1], 0.5f));

        const std::vector<float> sm_diff = graph.read_output<float>(sm_diff_t);
        TEST_CHECK(near(sm_diff[0], 0.0f, 1e-4f) && near(sm_diff[1], 0.0f, 1e-4f));

        const std::vector<float> sgn_v = graph.read_output<float>(sgn_t);
        const std::vector<float> flr_v = graph.read_output<float>(flr_t);
        const std::vector<float> ceil_v = graph.read_output<float>(ceil_t);
        const std::vector<float> rnd_v = graph.read_output<float>(rnd_t);
        const std::vector<float> lrelu_v = graph.read_output<float>(lrelu_t);
        const std::vector<float> neg_v = graph.read_output<float>(neg_out);
        const std::vector<float> l1p_v = graph.read_output<float>(l1p_t);
        const std::vector<float> sin_v = graph.read_output<float>(sin_t);
        const std::vector<float> cos_v = graph.read_output<float>(cos_t);
        TEST_CHECK(near(sgn_v[0], -1.0f) && near(sgn_v[2], 1.0f));
        TEST_CHECK(near(flr_v[0], -2.0f) && near(flr_v[2], 2.0f));
        TEST_CHECK(near(ceil_v[0], -1.0f) && near(ceil_v[2], 3.0f));
        TEST_CHECK(near(rnd_v[0], -2.0f) && near(rnd_v[2], 2.0f));
        TEST_CHECK(near(lrelu_v[0], -0.16f) && near(lrelu_v[2], 2.3f));
        TEST_CHECK(near(neg_v[0], 1.6f) && near(neg_v[2], -2.3f));
        TEST_CHECK(near(l1p_v[0], std::log(2.0f), 1e-4f));
        TEST_CHECK(near(sin_v[0], std::sin(1.0f), 1e-4f) && near(cos_v[0], std::cos(1.0f), 1e-4f));

        TEST_CHECK(graph.read_output<float>(elu_t).size() == 3);
        TEST_CHECK(graph.read_output<float>(gelu_erf_t).size() == 3);
        TEST_CHECK(graph.read_output<float>(gelu_quick_t).size() == 3);
    }

    {
        // Error validation cases
        tensor::Context ctx(cpu);
        tensor::Tensor x2 = ctx.zeros<float>("x2", {2, 3});
        tensor::Tensor x3 = ctx.zeros<float>("x3", {2, 3, 4});
        tensor::Tensor x1_len1 = ctx.zeros<float>("x1", {1});
        TEST_CHECK(expect_throws([&]() { (void)x2.expand({2, 4}); }));
        TEST_CHECK(expect_throws([&]() { (void)x2.expand({-1, 2, 3}); }));
        TEST_CHECK(expect_throws([&]() { (void)x3.t(); }));
        TEST_CHECK(expect_throws([&]() { (void)x2.index_select(0, x2); }));
        TEST_CHECK(expect_throws([&]() { (void)x2.bmm(x2); }));
        TEST_CHECK(expect_throws([&]() { (void)x1_len1.var(0, true, false); }));
        TEST_CHECK(expect_throws([&]() { (void)x2.slice(0, 0, 2, 0); }));
        TEST_CHECK(expect_throws([&]() { (void)ctx.arange<int32_t>("empty", 5, 1, 1); }));
        TEST_CHECK(expect_throws([&]() { (void)ctx.arange<int32_t>("zero_step", 0, 5, 0); }));
    }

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

bool test_binary_and_scalar_preserve_layout(ggml_backend_t cpu) {
    tensor::Context ctx(cpu);
    tensor::Tensor a = ctx.input<float>("a", {1, 16, 80});
    tensor::Tensor b = ctx.input<float>("b", {1, 16, 80});
    tensor::Tensor sum = a + b;
    tensor::Tensor scaled = a * 0.5f;
    tensor::Tensor shifted = a + 1.0f;
    tensor::Tensor neg = -a;
    TEST_CHECK(sum.raw()->ne[0] == 80 && sum.raw()->ne[1] == 16 && sum.raw()->ne[2] == 1 && sum.raw()->ne[3] == 1);
    TEST_CHECK(scaled.raw()->ne[0] == 80 && scaled.raw()->ne[1] == 16 && scaled.raw()->ne[2] == 1 && scaled.raw()->ne[3] == 1);
    TEST_CHECK(shifted.raw()->ne[0] == 80 && shifted.raw()->ne[1] == 16 && shifted.raw()->ne[2] == 1 && shifted.raw()->ne[3] == 1);
    TEST_CHECK(neg.raw()->ne[0] == 80 && neg.raw()->ne[1] == 16 && neg.raw()->ne[2] == 1 && neg.raw()->ne[3] == 1);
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
        ok = ok && test_pytorch_style_tensor_ops(cpu);
        ok = ok && test_binary_and_scalar_preserve_layout(cpu);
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
