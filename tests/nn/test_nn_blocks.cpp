#include "nn/nn.h"
#include "ops/ops.h"
#include "runtime/runtime_internal.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

namespace {

int failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAILED: " << msg << "\n";
        ++failures;
    }
}

void fill_deterministic(std::vector<float>& v, float scale = 0.1f, float bias = 0.0f) {
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = std::sin(static_cast<float>(i + 1) * 0.37f) * scale + bias;
    }
}

void bind_f32_weights(nn::Context& wctx, const std::vector<std::pair<nn::Parameter*, nn::Shape>>& specs,
                      std::vector<std::vector<float>>& backing) {
    backing.clear();
    int idx = 0;
    for (const auto& [param, shape] : specs) {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        backing.emplace_back(n);
        fill_deterministic(backing.back(), 0.25f, 0.05f);
        ggml_tensor* t = wctx.constant<float>(
            "p" + std::to_string(idx++), shape, nn::data::copy(backing.back()));
        param->bind(t);
    }
}

void test_group_norm(ggml_backend_t backend) {
    // 1D LCN [L=4, C=4, N=2] with 2 groups
    const int64_t L = 4, C = 4, N = 2;
    std::vector<float> x_data(L * C * N);
    fill_deterministic(x_data, 1.0f, 0.2f);
    std::vector<float> w_data = {1.2f, 0.8f, 1.5f, 0.5f};
    std::vector<float> b_data = {0.1f, -0.2f, 0.3f, 0.0f};

    // Reference GroupNorm on LCN [L, C, N]
    std::vector<float> ref(x_data.size(), 0.0f);
    const int groups = 2;
    const int cpg = C / groups;
    for (int64_t b = 0; b < N; ++b) {
        for (int g = 0; g < groups; ++g) {
            double mean = 0.0;
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                for (int l = 0; l < L; ++l) {
                    mean += x_data[(b * C + c) * L + l];
                }
            }
            mean /= static_cast<double>(cpg * L);
            double var = 0.0;
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                for (int l = 0; l < L; ++l) {
                    const double d = x_data[(b * C + c) * L + l] - mean;
                    var += d * d;
                }
            }
            var /= static_cast<double>(cpg * L);
            const double inv_std = 1.0 / std::sqrt(var + 1e-5);
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                for (int l = 0; l < L; ++l) {
                    const size_t idx = static_cast<size_t>((b * C + c) * L + l);
                    ref[idx] = static_cast<float>((x_data[idx] - mean) * inv_std * w_data[c] + b_data[c]);
                }
            }
        }
    }

    nn::Context ctx(4 * 1024 * 1024, backend);
    nn::GroupNorm gn(groups, 1e-5f);
    gn.weight.bind(ctx.constant<float>("gn.w", {C}, nn::data::copy(w_data)));
    gn.bias.bind(ctx.constant<float>("gn.b", {C}, nn::data::copy(b_data)));
    ggml_tensor* x = ctx.constant<float>("gn.x", {L, C, N}, nn::data::copy(x_data));
    ggml_tensor* y = gn.forward_1d(ctx, x);

    ggml_cgraph* g = ctx.build(y, 1024);
    nn::Workspace ws(backend);
    nn::Executor ex(backend, &ws);
    ex.prepare(ctx, g);
    ctx.materialize();
    ex.compute(ctx, g);
    ex.synchronize();

    std::vector<float> got(ref.size());
    ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(ref[i] - got[i]));
    }
    expect(max_diff < 1e-4f, "GroupNorm forward_1d matches numerical reference");
}

void test_bilstm_f16_and_conv_transpose_op(ggml_backend_t backend) {
    // BiLSTM with F16 weights verifies automatic F32 cast + contiguity inside nn::BiLSTM
    nn::Context ctx(8 * 1024 * 1024, backend);
    const int64_t in_dim = 8, hidden = 6, T = 5;
    std::vector<float> x_data(in_dim * T);
    fill_deterministic(x_data, 0.2f);

    auto make_f16 = [&](const char* name, nn::Shape shape, float scale) {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<float> tmp(n);
        fill_deterministic(tmp, scale);
        std::vector<ggml_fp16_t> h(n);
        ggml_fp32_to_fp16_row(tmp.data(), h.data(), static_cast<int64_t>(n));
        return ctx.constant<ggml_fp16_t>(name, shape, nn::data::copy(h));
    };

    nn::BiLSTM blstm;
    blstm.w_ih_f.bind(make_f16("wihf", {in_dim, 4 * hidden}, 0.2f));
    blstm.w_hh_f.bind(make_f16("whhf", {hidden, 4 * hidden}, 0.2f));
    blstm.b_ih_f.bind(make_f16("bihf", {4 * hidden}, 0.05f));
    blstm.b_hh_f.bind(make_f16("bhhf", {4 * hidden}, 0.05f));
    blstm.w_ih_r.bind(make_f16("wihr", {in_dim, 4 * hidden}, 0.2f));
    blstm.w_hh_r.bind(make_f16("whhr", {hidden, 4 * hidden}, 0.2f));
    blstm.b_ih_r.bind(make_f16("bihr", {4 * hidden}, 0.05f));
    blstm.b_hh_r.bind(make_f16("bhhr", {4 * hidden}, 0.05f));

    ggml_tensor* bx = ctx.constant<float>("blstm.x", {in_dim, T}, nn::data::copy(x_data));
    ggml_tensor* by = blstm.forward(ctx, bx);
    expect(by->ne[0] == 2 * hidden && by->ne[1] == T, "BiLSTM output shape [2*hidden, T]");

    // ConvTranspose1d with output_padding=1 (exact doubling L=5 -> 2*L=10)
    nn::ConvTranspose1d ct;
    ct.stride = 2;
    ct.padding = 1;
    ct.output_padding = 1;
    ct.groups = 4;
    std::vector<float> cw(3 * 1 * 4);
    fill_deterministic(cw, 0.3f);
    ct.weight.bind(ctx.constant<float>("ct.w", {3, 1, 4}, nn::data::copy(cw)));
    std::vector<float> cx_data(5 * 4);
    fill_deterministic(cx_data, 0.5f);
    ggml_tensor* cx = ctx.constant<float>("ct.x", {5, 4}, nn::data::copy(cx_data));
    ggml_tensor* cy = ct.forward_lcn(ctx, cx);
    expect(cy->ne[0] == 10 && cy->ne[1] == 4, "ConvTranspose1d output_padding=1 doubles length");

    // Compile both into one StaticGraph with multi-output!
    ggml_tensor* combined = ggml_reshape_1d(ctx.native_handle(), by, 2 * hidden * T);
    ggml_cgraph* g = ctx.create_graph(4096);
    ctx.expand(g, combined);
    ctx.expand(g, cy);
    nn::Workspace ws(backend);
    nn::Executor ex(backend, &ws);
    ex.prepare(ctx, g);
    ctx.materialize();
    ex.compute(ctx, g);
    ex.synchronize();

    std::vector<float> got_lstm(2 * hidden * T);
    std::vector<float> got_ct(10 * 4);
    ggml_backend_tensor_get(by, got_lstm.data(), 0, got_lstm.size() * sizeof(float));
    ggml_backend_tensor_get(cy, got_ct.data(), 0, got_ct.size() * sizeof(float));
    bool all_finite = true;
    for (float v : got_lstm) all_finite = all_finite && std::isfinite(v);
    for (float v : got_ct) all_finite = all_finite && std::isfinite(v);
    expect(all_finite, "BiLSTM F16 weights + ConvTranspose1d output_padding outputs are finite");
}

void test_dit_mha_cross_gqa_and_static_multi_output(ggml_backend_t backend) {
    // Tests:
    // - MultiHeadAttention: GQA (n_heads=4, n_kv_heads=2, head_dim=8) + QK-Norm + AllHeads RoPE + B=2
    // - DiTBlock: B=2 CFG batch + cross_attn (n_heads=4, kv_heads=2) + SwiGLU
    // - StaticGraph multi-output (2 outputs + pinned staging)
    const int64_t D = 32, kv_D = 16, T = 6, T_ctx = 4, B = 2;
    nn::StaticGraph sg(backend);
    sg.init(backend);
    ggml_tensor* x_in = sg.add_input<float>("x", {D, T, B});
    ggml_tensor* t_in = sg.add_input<float>("t", {D, B});
    ggml_tensor* pos_in = sg.add_input<int32_t>("pos", {T});
    ggml_tensor* ctx_in = sg.add_input<float>("ctx", {D, T_ctx, B});
    expect(sg.allocate_inputs(), "StaticGraph allocate inputs");

    nn::DiTBlock dit;
    dit.attn.n_heads = 4;
    dit.attn.n_kv_heads = 2;
    dit.attn.head_dim = 8;
    dit.attn.enable_qk_norm(1e-6f);
    dit.enable_cross_attn(4, 8, 2, 1e-5f);
    dit.enable_swiglu();

    nn::Context& gc = sg.context();
    std::vector<std::vector<float>> storage;
    std::vector<std::pair<nn::Parameter*, nn::Shape>> specs = {
        {&dit.attn_norm.linear.weight, {D, 6 * D}},
        {&dit.attn_norm.linear.bias, {6 * D}},
        {&dit.attn.q_proj.weight, {D, D}},
        {&dit.attn.k_proj.weight, {D, kv_D}},
        {&dit.attn.v_proj.weight, {D, kv_D}},
        {&dit.attn.out_proj.weight, {D, D}},
        {&dit.attn.q_norm->weight, {8}},
        {&dit.attn.k_norm->weight, {8}},
        {&dit.cross_norm->gamma, {D}},
        {&dit.cross_norm->beta, {D}},
        {&dit.cross_attn->q_proj.weight, {D, D}},
        {&dit.cross_attn->k_proj.weight, {D, kv_D}},
        {&dit.cross_attn->v_proj.weight, {D, kv_D}},
        {&dit.cross_attn->out_proj.weight, {D, D}},
        {&dit.ff_swiglu->gate_proj.weight, {D, 2 * D}},
        {&dit.ff_swiglu->up_proj.weight, {D, 2 * D}},
        {&dit.ff_swiglu->down_proj.weight, {2 * D, D}},
    };
    bind_f32_weights(gc, specs, storage);

    ggml_tensor* out_dit = dit.forward(gc, x_in, t_in, nullptr, pos_in, ctx_in, nullptr);
    ggml_tensor* out_aux = ggml_scale(gc.native_handle(), out_dit, 0.5f);
    expect(sg.compile({out_dit, out_aux}, 8192), "StaticGraph multi-output compile");

    std::vector<float> xv(D * T * B), tv(D * B), ctxv(D * T_ctx * B);
    fill_deterministic(xv, 0.5f);
    fill_deterministic(tv, 0.2f);
    fill_deterministic(ctxv, 0.3f);
    std::vector<int32_t> pv(T);
    std::iota(pv.begin(), pv.end(), 0);

    sg.set_input(x_in, xv.data(), xv.size());
    sg.set_input(t_in, tv.data(), tv.size());
    sg.set_input(pos_in, pv.data(), pv.size());
    sg.set_input(ctx_in, ctxv.data(), ctxv.size());
    sg.compute();
    sg.synchronize();

    std::vector<float> y0(D * T * B), y1(D * T * B);
    sg.read_output_at(0, y0.data(), y0.size());
    sg.read_output_at(1, y1.data(), y1.size());
    float max_scale_err = 0.0f;
    bool all_ok = true;
    for (size_t i = 0; i < y0.size(); ++i) {
        all_ok = all_ok && std::isfinite(y0[i]) && std::isfinite(y1[i]);
        max_scale_err = std::max(max_scale_err, std::abs(y1[i] - 0.5f * y0[i]));
    }
    expect(all_ok && max_scale_err < 1e-5f,
           "DiTBlock(B=2 CFG + GQA + QK-Norm + RoPE + CrossAttn + SwiGLU) + StaticGraph multi-output");
}

void test_batched_bilstm_and_adain1d(ggml_backend_t backend) {
    // Tests B=2 batched nn::BiLSTM and fused B=2 nn::AdaIN1d vs numerical reference
    nn::Context ctx(8 * 1024 * 1024, backend);
    const int64_t in_dim = 6, hidden = 5, T = 4, B = 2;
    std::vector<float> bx_data(in_dim * T * B);
    fill_deterministic(bx_data, 0.25f);

    auto make_f32 = [&](const char* name, nn::Shape shape, float scale) {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<float> tmp(n);
        fill_deterministic(tmp, scale);
        return ctx.constant<float>(name, shape, nn::data::copy(tmp));
    };

    nn::BiLSTM blstm;
    blstm.w_ih_f.bind(make_f32("bbl.wihf", {in_dim, 4 * hidden}, 0.2f));
    blstm.w_hh_f.bind(make_f32("bbl.whhf", {hidden, 4 * hidden}, 0.2f));
    blstm.b_ih_f.bind(make_f32("bbl.bihf", {4 * hidden}, 0.05f));
    blstm.b_hh_f.bind(make_f32("bbl.bhhf", {4 * hidden}, 0.05f));
    blstm.w_ih_r.bind(make_f32("bbl.wihr", {in_dim, 4 * hidden}, 0.2f));
    blstm.w_hh_r.bind(make_f32("bbl.whhr", {hidden, 4 * hidden}, 0.2f));
    blstm.b_ih_r.bind(make_f32("bbl.bihr", {4 * hidden}, 0.05f));
    blstm.b_hh_r.bind(make_f32("bbl.bhhr", {4 * hidden}, 0.05f));

    ggml_tensor* bx = ctx.constant<float>("bbl.x", {in_dim, T, B}, nn::data::copy(bx_data));
    ggml_tensor* by = blstm.forward(ctx, bx);
    expect(by->ne[0] == 2 * hidden && by->ne[1] == T && by->ne[2] == B,
           "Batched BiLSTM output shape [2*hidden, T, B]");

    // Batched AdaIN1d: [L=12, C=8, B=2] conditioned on style [S=6, B=2]
    const int64_t L = 12, C = 8, S = 6;
    std::vector<float> ax_data(L * C * B), style_data(S * B);
    std::vector<float> fc_w(S * 2 * C), fc_b(2 * C);
    fill_deterministic(ax_data, 0.8f, 0.1f);
    fill_deterministic(style_data, 0.4f, -0.1f);
    fill_deterministic(fc_w, 0.15f);
    fill_deterministic(fc_b, 0.05f);

    nn::AdaIN1d adain(1e-5f);
    adain.fc.weight.bind(ctx.constant<float>("adain.fc.w", {S, 2 * C}, nn::data::copy(fc_w)));
    adain.fc.bias.bind(ctx.constant<float>("adain.fc.b", {2 * C}, nn::data::copy(fc_b)));
    ggml_tensor* ax = ctx.constant<float>("adain.x", {L, C, B}, nn::data::copy(ax_data));
    ggml_tensor* as = ctx.constant<float>("adain.s", {S, B}, nn::data::copy(style_data));
    ggml_tensor* ay = adain.forward(ctx, ax, as);
    expect(ay->ne[0] == L && ay->ne[1] == C && ay->ne[2] == B,
           "Batched AdaIN1d preserves [L, C, B]");

    ggml_cgraph* g = ctx.create_graph(4096);
    ctx.expand(g, by);
    ctx.expand(g, ay);
    nn::Workspace ws(backend);
    nn::Executor ex(backend, &ws);
    ex.prepare(ctx, g);
    ctx.materialize();
    ex.compute(ctx, g);
    ex.synchronize();

    std::vector<float> got_blstm(2 * hidden * T * B);
    ggml_backend_tensor_get(by, got_blstm.data(), 0, got_blstm.size() * sizeof(float));
    bool finite = true;
    for (float v : got_blstm) finite = finite && std::isfinite(v);
    expect(finite, "Batched BiLSTM outputs are finite");

    // Reference AdaIN1d for B=2
    std::vector<float> got_adain(L * C * B);
    ggml_backend_tensor_get(ay, got_adain.data(), 0, got_adain.size() * sizeof(float));
    float max_adain_err = 0.0f;
    for (int64_t b = 0; b < B; ++b) {
        std::vector<float> h(2 * C, 0.0f);
        for (int64_t o = 0; o < 2 * C; ++o) {
            float s = fc_b[o];
            for (int64_t i = 0; i < S; ++i) {
                s += fc_w[o * S + i] * style_data[b * S + i];
            }
            h[o] = s;
        }
        for (int64_t c = 0; c < C; ++c) {
            const float scale = 1.0f + h[c];
            const float shift = h[C + c];
            double mean = 0.0;
            for (int64_t l = 0; l < L; ++l) mean += ax_data[(b * C + c) * L + l];
            mean /= static_cast<double>(L);
            double var = 0.0;
            for (int64_t l = 0; l < L; ++l) {
                const double d = ax_data[(b * C + c) * L + l] - mean;
                var += d * d;
            }
            var /= static_cast<double>(L);
            const double inv_std = 1.0 / std::sqrt(var + 1e-5);
            for (int64_t l = 0; l < L; ++l) {
                const size_t idx = static_cast<size_t>((b * C + c) * L + l);
                const float ref = static_cast<float>((ax_data[idx] - mean) * inv_std * scale + shift);
                max_adain_err = std::max(max_adain_err, std::abs(got_adain[idx] - ref));
            }
        }
    }
    expect(max_adain_err < 1e-4f, "Batched AdaIN1d(B=2) matches numerical reference");
}

void test_long_cfg_flash_attention(ggml_backend_t backend) {
    // Long-sequence CFG + GQA masked attention (T=1024, B=2, H=8, KV=2, D=64) via MultiHeadAttention
    const int64_t T = 1024, B = 2, n_heads = 8, n_kv = 2, head_dim = 64;
    const int64_t D = n_heads * head_dim;
    const int64_t kv_D = n_kv * head_dim;

    nn::StaticGraph sg(backend);
    sg.init(backend);
    ggml_tensor* x_in = sg.add_input<float>("x", {D, T, B});
    ggml_tensor* mask_in = sg.add_input<ggml_fp16_t>("mask", {T, T, 1, B});
    expect(sg.allocate_inputs(), "Long CFG FlashAttention allocate inputs");

    nn::MultiHeadAttention mha;
    mha.n_heads = static_cast<int>(n_heads);
    mha.n_kv_heads = static_cast<int>(n_kv);
    mha.head_dim = static_cast<int>(head_dim);

    nn::Context& gc = sg.context();
    std::vector<std::vector<float>> storage;
    bind_f32_weights(gc, {
        {&mha.q_proj.weight, {D, D}},
        {&mha.k_proj.weight, {D, kv_D}},
        {&mha.v_proj.weight, {D, kv_D}},
        {&mha.out_proj.weight, {D, D}},
    }, storage);

    ggml_tensor* out = mha.forward(gc, x_in, mask_in, nullptr);
    expect(out->ne[0] == D && out->ne[1] == T && out->ne[2] == B,
           "Long CFG FlashAttention preserves [D, T, B]");
    expect(sg.compile(out, 4096), "Long CFG FlashAttention compile");

    std::vector<float> xv(D * T * B);
    fill_deterministic(xv, 0.25f);
    std::vector<ggml_fp16_t> mv(static_cast<size_t>(T * T * B));
    const ggml_fp16_t zero_h = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t neginf_h = ggml_fp32_to_fp16(-INFINITY);
    for (int64_t b = 0; b < B; ++b) {
        const int64_t valid = (b == 0) ? T : (T - 128);
        for (int64_t q = 0; q < T; ++q) {
            for (int64_t k = 0; k < T; ++k) {
                mv[static_cast<size_t>((b * T + q) * T + k)] = (k < valid) ? zero_h : neginf_h;
            }
        }
    }

    sg.set_input(x_in, xv.data(), xv.size());
    sg.set_input(mask_in, mv.data(), mv.size());
    sg.compute();
    sg.synchronize();

    std::vector<float> yv(D * T * B);
    sg.read_output(yv.data(), yv.size());
    bool finite = true;
    for (float v : yv) finite = finite && std::isfinite(v);
    expect(finite, "Long CFG FlashAttention (T=1024, B=2, GQA) outputs are finite");
}

void test_diffusion_helpers() {
    const auto emb = nn::diffusion::sinusoidal_timestep_embedding(0.25f, 16);
    expect(emb.size() == 16 && std::isfinite(emb[0]) && std::isfinite(emb[15]),
           "sinusoidal_timestep_embedding produces expected dim");
    const auto sched = nn::diffusion::make_linear_schedule(4, 0.0f, 1.0f, -0.5f);
    expect(sched.size() == 5 && std::abs(sched.front()) < 1e-6f && std::abs(sched.back() - 1.0f) < 1e-6f,
           "sway schedule endpoints match [t_start, t_end]");

    // Linear ODE dx/dt = -x => x(1) = x(0) * exp(-1)
    std::vector<float> x_mid = {1.0f};
    std::vector<float> x_heun = {1.0f};
    const auto lin_sched = nn::diffusion::make_linear_schedule(20, 0.0f, 1.0f);
    auto vel = [](const float* xin, float /*t*/, float* vout) { vout[0] = -xin[0]; };
    nn::diffusion::midpoint_integrate(x_mid.data(), 1, lin_sched, vel);
    nn::diffusion::heun_integrate(x_heun.data(), 1, lin_sched, vel);
    const float exact = std::exp(-1.0f);
    expect(std::abs(x_mid[0] - exact) < 2e-3f && std::abs(x_heun[0] - exact) < 5e-3f,
           "midpoint and heun ODE integrators converge to exp(-1)");

    float c = 3.0f, u = 1.0f, out = 0.0f;
    nn::diffusion::apply_cfg(&c, &u, &out, 1, 2.5f);
    expect(std::abs(out - 6.0f) < 1e-6f, "apply_cfg matches uncond + scale*(cond - uncond)");
}

} // namespace

int main() {
    ggml_backend_t cpu = runtime::create_backend("cpu", 4);
    expect(cpu != nullptr, "create cpu backend");
    if (cpu) {
        test_group_norm(cpu);
        test_bilstm_f16_and_conv_transpose_op(cpu);
        test_batched_bilstm_and_adain1d(cpu);
        test_dit_mha_cross_gqa_and_static_multi_output(cpu);
        test_long_cfg_flash_attention(cpu);
        ggml_backend_free(cpu);
    }

    ggml_backend_t cuda = runtime::create_backend("CUDA0", 1);
    if (cuda) {
        test_group_norm(cuda);
        test_bilstm_f16_and_conv_transpose_op(cuda);
        test_batched_bilstm_and_adain1d(cuda);
        test_dit_mha_cross_gqa_and_static_multi_output(cuda);
        test_long_cfg_flash_attention(cuda);
        ggml_backend_free(cuda);
    }

    test_diffusion_helpers();

    if (failures == 0) {
        std::cout << "ALL NN BLOCKS UNIT TESTS PASSED\n";
        return 0;
    }
    std::cerr << failures << " test(s) FAILED\n";
    return 1;
}
