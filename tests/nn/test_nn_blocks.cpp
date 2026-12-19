#include "nn/nn.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/runtime_internal.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <utility>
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

void bind_f32_weights(
    tensor::Context& wctx,
    const std::vector<std::pair<nn::Parameter*, tensor::Shape>>& specs,
    std::vector<std::vector<float>>& backing) {
    backing.clear();
    int idx = 0;
    for (const auto& [param, pt_shape] : specs) {
        size_t n = 1;
        for (int64_t d : pt_shape) n *= static_cast<size_t>(d);
        backing.emplace_back(n);
        fill_deterministic(backing.back(), 0.25f, 0.05f);
        tensor::Tensor t = wctx.constant<float>(
            "p" + std::to_string(idx++), pt_shape, backing.back());
        param->bind(t);
    }
}

void test_group_norm(ggml_backend_t backend) {
    const int64_t L = 4, C = 4, N = 2;
    std::vector<float> x_data(static_cast<size_t>(L * C * N));
    fill_deterministic(x_data, 1.0f, 0.2f);
    std::vector<float> w_data = {1.2f, 0.8f, 1.5f, 0.5f};
    std::vector<float> b_data = {0.1f, -0.2f, 0.3f, 0.0f};

    std::vector<float> ref(x_data.size(), 0.0f);
    const int groups = 2;
    const int cpg = C / groups;
    for (int64_t b = 0; b < N; ++b) {
        for (int g = 0; g < groups; ++g) {
            double mean = 0.0;
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                for (int l = 0; l < L; ++l) {
                    mean += x_data[static_cast<size_t>((b * C + c) * L + l)];
                }
            }
            mean /= static_cast<double>(cpg * L);
            double var = 0.0;
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                for (int l = 0; l < L; ++l) {
                    const double d = x_data[static_cast<size_t>((b * C + c) * L + l)] - mean;
                    var += d * d;
                }
            }
            var /= static_cast<double>(cpg * L);
            const double inv_std = 1.0 / std::sqrt(var + 1e-5);
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                for (int l = 0; l < L; ++l) {
                    const size_t idx = static_cast<size_t>((b * C + c) * L + l);
                    ref[idx] = static_cast<float>((x_data[idx] - mean) * inv_std * w_data[static_cast<size_t>(c)] + b_data[static_cast<size_t>(c)]);
                }
            }
        }
    }

    tensor::Context ctx(backend);
    nn::GroupNorm gn(groups, 1e-5f);
    gn.weight.bind(ctx.constant<float>("gn.w", {C}, w_data));
    gn.bias.bind(ctx.constant<float>("gn.b", {C}, b_data));
    tensor::Tensor x = ctx.constant<float>("gn.x", {N, C, L}, x_data);
    tensor::Tensor y = gn(x);

    runtime::Executor ex(backend);
    runtime::Graph graph = ex.build(ctx, y);
    graph.run();

    const std::vector<float> got = graph.read_output<float>(y);
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(ref[i] - got[i]));
    }
    expect(max_diff < 1e-4f, "GroupNorm forward matches numerical reference");
}

// group_size = L * (C / groups) >= 1024 exercises the large-group paths of the
// backend GroupNorm kernels (e.g. the SYCL >1024-element work-group reduction).
void test_group_norm_large(ggml_backend_t backend) {
    const int64_t L = 256, C = 8, N = 2;
    const int groups = 2; // group_size = 256 * (8 / 2) = 1024
    std::vector<float> x_data(static_cast<size_t>(L * C * N));
    fill_deterministic(x_data, 1.0f, 0.2f);
    std::vector<float> w_data(static_cast<size_t>(C));
    std::vector<float> b_data(static_cast<size_t>(C));
    for (int64_t c = 0; c < C; ++c) {
        w_data[static_cast<size_t>(c)] = 0.5f + 0.1f * static_cast<float>(c);
        b_data[static_cast<size_t>(c)] = -0.1f + 0.05f * static_cast<float>(c);
    }

    std::vector<float> ref(x_data.size(), 0.0f);
    const int cpg = static_cast<int>(C) / groups;
    for (int64_t b = 0; b < N; ++b) {
        for (int g = 0; g < groups; ++g) {
            double mean = 0.0;
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                for (int64_t l = 0; l < L; ++l) {
                    mean += x_data[static_cast<size_t>((b * C + c) * L + l)];
                }
            }
            mean /= static_cast<double>(cpg * L);
            double var = 0.0;
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                for (int64_t l = 0; l < L; ++l) {
                    const double d = x_data[static_cast<size_t>((b * C + c) * L + l)] - mean;
                    var += d * d;
                }
            }
            var /= static_cast<double>(cpg * L);
            const double inv_std = 1.0 / std::sqrt(var + 1e-5);
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                for (int64_t l = 0; l < L; ++l) {
                    const size_t idx = static_cast<size_t>((b * C + c) * L + l);
                    ref[idx] = static_cast<float>((x_data[idx] - mean) * inv_std *
                                                      w_data[static_cast<size_t>(c)] +
                                                  b_data[static_cast<size_t>(c)]);
                }
            }
        }
    }

    tensor::Context ctx(backend);
    nn::GroupNorm gn(groups, 1e-5f);
    gn.weight.bind(ctx.constant<float>("gnl.w", {C}, w_data));
    gn.bias.bind(ctx.constant<float>("gnl.b", {C}, b_data));
    tensor::Tensor x = ctx.constant<float>("gnl.x", {N, C, L}, x_data);
    tensor::Tensor y = gn(x);

    runtime::Executor ex(backend);
    runtime::Graph graph = ex.build(ctx, y);
    graph.run();

    const std::vector<float> got = graph.read_output<float>(y);
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(ref[i] - got[i]));
    }
    expect(max_diff < 1e-4f, "GroupNorm group_size=1024 matches numerical reference");
}

void test_bilstm_f16_and_conv_transpose_op(ggml_backend_t backend) {
    tensor::Context ctx(backend);
    const int64_t in_dim = 8, hidden = 6, T = 5;
    std::vector<float> x_data(static_cast<size_t>(in_dim * T));
    fill_deterministic(x_data, 0.2f);

    auto make_f16 = [&](const char* name, tensor::Shape pt_shape, float scale) {
        size_t n = 1;
        for (int64_t d : pt_shape) n *= static_cast<size_t>(d);
        std::vector<float> tmp(n);
        fill_deterministic(tmp, scale);
        std::vector<ggml_fp16_t> h(n);
        ggml_fp32_to_fp16_row(tmp.data(), h.data(), static_cast<int64_t>(n));
        return ctx.constant<ggml_fp16_t>(name, pt_shape, h);
    };

    nn::BiLSTM blstm;
    blstm.w_ih_f.bind(make_f16("wihf", {4 * hidden, in_dim}, 0.2f));
    blstm.w_hh_f.bind(make_f16("whhf", {4 * hidden, hidden}, 0.2f));
    blstm.b_ih_f.bind(make_f16("bihf", {4 * hidden}, 0.05f));
    blstm.b_hh_f.bind(make_f16("bhhf", {4 * hidden}, 0.05f));
    blstm.w_ih_r.bind(make_f16("wihr", {4 * hidden, in_dim}, 0.2f));
    blstm.w_hh_r.bind(make_f16("whhr", {4 * hidden, hidden}, 0.2f));
    blstm.b_ih_r.bind(make_f16("bihr", {4 * hidden}, 0.05f));
    blstm.b_hh_r.bind(make_f16("bhhr", {4 * hidden}, 0.05f));

    tensor::Tensor bx = ctx.constant<float>("blstm.x", {T, in_dim}, x_data);
    tensor::Tensor by = blstm(bx);
    expect((by.shape() == tensor::Shape{T, 2 * hidden}), "BiLSTM output shape [T, 2*hidden]");

    nn::ConvTranspose1d ct;
    ct.stride = 2;
    ct.padding = 1;
    ct.output_padding = 1;
    ct.groups = 4;
    std::vector<float> cw(3 * 1 * 4);
    fill_deterministic(cw, 0.3f);
    ct.weight.bind(ctx.constant<float>("ct.w", {4, 1, 3}, cw));
    std::vector<float> cx_data(5 * 4);
    fill_deterministic(cx_data, 0.5f);
    tensor::Tensor cx = ctx.constant<float>("ct.x", {4, 5}, cx_data);
    tensor::Tensor cy = ct(cx);
    expect((cy.shape() == tensor::Shape{4, 10}), "ConvTranspose1d output_padding=1 doubles length");

    runtime::Executor ex(backend);
    runtime::Graph graph = ex.build(ctx, {by, cy});
    graph.run();

    const std::vector<float> got_lstm = graph.read_output<float>(by);
    const std::vector<float> got_ct = graph.read_output<float>(cy);
    bool all_finite = true;
    for (float v : got_lstm) all_finite = all_finite && std::isfinite(v);
    for (float v : got_ct) all_finite = all_finite && std::isfinite(v);
    expect(all_finite, "BiLSTM F16 weights + ConvTranspose1d output_padding outputs are finite");
}

void test_dit_mha_cross_gqa_and_persistent_multi_output(ggml_backend_t backend) {
    const int64_t D = 32, kv_D = 16, T = 6, T_ctx = 4, B = 2;
    tensor::Context gc(backend);
    tensor::Tensor x_in = gc.input<float>("x", {B, T, D});
    tensor::Tensor t_in = gc.input<float>("t", {B, D});
    tensor::Tensor pos_in = gc.input<int32_t>("pos", {T});
    tensor::Tensor ctx_in = gc.input<float>("ctx", {B, T_ctx, D});

    nn::DiTBlock dit;
    dit.attn.n_heads = 4;
    dit.attn.n_kv_heads = 2;
    dit.attn.head_dim = 8;
    dit.attn.enable_qk_norm(1e-6f);
    dit.enable_cross_attn(4, 8, 2, 1e-5f);
    dit.enable_swiglu();

    std::vector<std::vector<float>> storage;
    std::vector<std::pair<nn::Parameter*, tensor::Shape>> specs = {
        {&dit.attn_norm.linear.weight, {6 * D, D}},
        {&dit.attn_norm.linear.bias, {6 * D}},
        {&dit.attn.q_proj.weight, {D, D}},
        {&dit.attn.k_proj.weight, {kv_D, D}},
        {&dit.attn.v_proj.weight, {kv_D, D}},
        {&dit.attn.out_proj.weight, {D, D}},
        {&dit.attn.q_norm->weight, {8}},
        {&dit.attn.k_norm->weight, {8}},
        {&dit.cross_norm->gamma, {D}},
        {&dit.cross_norm->beta, {D}},
        {&dit.cross_attn->q_proj.weight, {D, D}},
        {&dit.cross_attn->k_proj.weight, {kv_D, D}},
        {&dit.cross_attn->v_proj.weight, {kv_D, D}},
        {&dit.cross_attn->out_proj.weight, {D, D}},
        {&dit.ff_swiglu->gate_proj.weight, {2 * D, D}},
        {&dit.ff_swiglu->up_proj.weight, {2 * D, D}},
        {&dit.ff_swiglu->down_proj.weight, {D, 2 * D}},
    };
    bind_f32_weights(gc, specs, storage);

    tensor::Tensor out_dit = dit(x_in, t_in, tensor::Tensor{}, pos_in, ctx_in, tensor::Tensor{});
    tensor::Tensor out_aux = out_dit * 0.5f;

    runtime::Executor ex(backend);
    runtime::Graph graph = ex.build(gc, {out_dit, out_aux}, {.persistent = true});
    expect(graph.is_valid(), "Persistent Graph multi-output build");

    std::vector<float> xv(static_cast<size_t>(D * T * B));
    std::vector<float> tv(static_cast<size_t>(D * B));
    std::vector<float> ctxv(static_cast<size_t>(D * T_ctx * B));
    fill_deterministic(xv, 0.5f);
    fill_deterministic(tv, 0.2f);
    fill_deterministic(ctxv, 0.3f);
    std::vector<int32_t> pv(static_cast<size_t>(T));
    std::iota(pv.begin(), pv.end(), 0);

    graph.set_input(x_in, xv);
    graph.set_input(t_in, tv);
    graph.set_input(pos_in, pv);
    graph.set_input(ctx_in, ctxv);
    graph.run();

    const std::vector<float> y0 = graph.read_output<float>(out_dit);
    const std::vector<float> y1 = graph.read_output<float>(out_aux);
    float max_scale_err = 0.0f;
    bool all_ok = (y0.size() == static_cast<size_t>(B * T * D)) && (y1.size() == y0.size());
    for (size_t i = 0; i < y0.size(); ++i) {
        all_ok = all_ok && std::isfinite(y0[i]) && std::isfinite(y1[i]);
        max_scale_err = std::max(max_scale_err, std::abs(y1[i] - 0.5f * y0[i]));
    }
    expect(all_ok && max_scale_err < 1e-5f,
           "DiTBlock(B=2 CFG + GQA + QK-Norm + RoPE + CrossAttn + SwiGLU) + persistent Graph multi-output");
}

void test_batched_bilstm_and_adain1d(ggml_backend_t backend) {
    tensor::Context ctx(backend);
    const int64_t in_dim = 6, hidden = 5, T = 4, B = 2;
    std::vector<float> bx_data(static_cast<size_t>(in_dim * T * B));
    fill_deterministic(bx_data, 0.25f);

    auto make_f32 = [&](const char* name, tensor::Shape pt_shape, float scale) {
        size_t n = 1;
        for (int64_t d : pt_shape) n *= static_cast<size_t>(d);
        std::vector<float> tmp(n);
        fill_deterministic(tmp, scale);
        return ctx.constant<float>(name, pt_shape, tmp);
    };

    nn::BiLSTM blstm;
    blstm.w_ih_f.bind(make_f32("bbl.wihf", {4 * hidden, in_dim}, 0.2f));
    blstm.w_hh_f.bind(make_f32("bbl.whhf", {4 * hidden, hidden}, 0.2f));
    blstm.b_ih_f.bind(make_f32("bbl.bihf", {4 * hidden}, 0.05f));
    blstm.b_hh_f.bind(make_f32("bbl.bhhf", {4 * hidden}, 0.05f));
    blstm.w_ih_r.bind(make_f32("bbl.wihr", {4 * hidden, in_dim}, 0.2f));
    blstm.w_hh_r.bind(make_f32("bbl.whhr", {4 * hidden, hidden}, 0.2f));
    blstm.b_ih_r.bind(make_f32("bbl.bihr", {4 * hidden}, 0.05f));
    blstm.b_hh_r.bind(make_f32("bbl.bhhr", {4 * hidden}, 0.05f));

    tensor::Tensor bx = ctx.constant<float>("bbl.x", {B, T, in_dim}, bx_data);
    tensor::Tensor by = blstm(bx);
    expect((by.shape() == tensor::Shape{B, T, 2 * hidden}),
           "Batched BiLSTM output shape [B, T, 2*hidden]");

    const int64_t L = 12, C = 8, S = 6;
    std::vector<float> ax_data(static_cast<size_t>(L * C * B)), style_data(static_cast<size_t>(S * B));
    std::vector<float> fc_w(static_cast<size_t>(S * 2 * C)), fc_b(static_cast<size_t>(2 * C));
    fill_deterministic(ax_data, 0.8f, 0.1f);
    fill_deterministic(style_data, 0.4f, -0.1f);
    fill_deterministic(fc_w, 0.15f);
    fill_deterministic(fc_b, 0.05f);

    nn::AdaIN1d adain(1e-5f);
    adain.fc.weight.bind(ctx.constant<float>("adain.fc.w", {2 * C, S}, fc_w));
    adain.fc.bias.bind(ctx.constant<float>("adain.fc.b", {2 * C}, fc_b));
    tensor::Tensor ax = ctx.constant<float>("adain.x", {B, C, L}, ax_data);
    tensor::Tensor as = ctx.constant<float>("adain.s", {B, S}, style_data);
    tensor::Tensor ay = adain(ax, as);
    expect((ay.shape() == tensor::Shape{B, C, L}),
           "Batched AdaIN1d preserves [B, C, L]");

    runtime::Executor ex(backend);
    runtime::Graph graph = ex.build(ctx, {by, ay});
    graph.run();

    const std::vector<float> got_blstm = graph.read_output<float>(by);
    bool finite = true;
    for (float v : got_blstm) finite = finite && std::isfinite(v);
    expect(finite, "Batched BiLSTM outputs are finite");

    const std::vector<float> got_adain = graph.read_output<float>(ay);
    float max_adain_err = 0.0f;
    for (int64_t b = 0; b < B; ++b) {
        std::vector<float> h(static_cast<size_t>(2 * C), 0.0f);
        for (int64_t o = 0; o < 2 * C; ++o) {
            float s = fc_b[static_cast<size_t>(o)];
            for (int64_t i = 0; i < S; ++i) {
                s += fc_w[static_cast<size_t>(o * S + i)] * style_data[static_cast<size_t>(b * S + i)];
            }
            h[static_cast<size_t>(o)] = s;
        }
        for (int64_t c = 0; c < C; ++c) {
            const float scale = 1.0f + h[static_cast<size_t>(c)];
            const float shift = h[static_cast<size_t>(C + c)];
            double mean = 0.0;
            for (int64_t l = 0; l < L; ++l) mean += ax_data[static_cast<size_t>((b * C + c) * L + l)];
            mean /= static_cast<double>(L);
            double var = 0.0;
            for (int64_t l = 0; l < L; ++l) {
                const double d = ax_data[static_cast<size_t>((b * C + c) * L + l)] - mean;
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
    const int64_t T = 1024, B = 2, n_heads = 8, n_kv = 2, head_dim = 64;
    const int64_t D = n_heads * head_dim;
    const int64_t kv_D = n_kv * head_dim;

    tensor::Context gc(backend);
    tensor::Tensor x_in = gc.input<float>("x", {B, T, D});
    const std::string backend_name = ggml_backend_name(backend);
    const bool sycl_backend = backend_name.find("SYCL") != std::string::npos;
    // SYCL's composed attention path adds the mask to F32 scores through
    // ggml-sycl bin_bcast, which does not support mixed F32/F16 operands; use
    // an F32 mask there. CUDA keeps the F16 mask for the flash-attention path.
    tensor::Tensor mask_in = sycl_backend
        ? gc.input<float>("mask", {B, 1, T, T})
        : gc.input<ggml_fp16_t>("mask", {B, 1, T, T});

    nn::MultiHeadAttention mha;
    mha.n_heads = static_cast<int>(n_heads);
    mha.n_kv_heads = static_cast<int>(n_kv);
    mha.head_dim = static_cast<int>(head_dim);

    std::vector<std::vector<float>> storage;
    bind_f32_weights(gc, {
        {&mha.q_proj.weight, {D, D}},
        {&mha.k_proj.weight, {kv_D, D}},
        {&mha.v_proj.weight, {kv_D, D}},
        {&mha.out_proj.weight, {D, D}},
    }, storage);

    tensor::Tensor out = mha(x_in, mask_in);
    expect((out.shape() == tensor::Shape{B, T, D}),
           "Long CFG FlashAttention preserves [B, T, D]");

    runtime::Executor ex(backend);
    runtime::Graph graph = ex.build(gc, out, {.persistent = true});
    expect(graph.is_valid(), "Long CFG FlashAttention persistent build");

    std::vector<float> xv(static_cast<size_t>(D * T * B));
    fill_deterministic(xv, 0.25f);
    graph.set_input(x_in, xv);
    if (sycl_backend) {
        std::vector<float> mv(static_cast<size_t>(T * T * B));
        for (int64_t b = 0; b < B; ++b) {
            const int64_t valid = (b == 0) ? T : (T - 128);
            for (int64_t q = 0; q < T; ++q) {
                for (int64_t k = 0; k < T; ++k) {
                    mv[static_cast<size_t>((b * T + q) * T + k)] = (k < valid) ? 0.0f : -INFINITY;
                }
            }
        }
        graph.set_input(mask_in, mv);
    } else {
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
        graph.set_input(mask_in, mv);
    }
    graph.run();

    const std::vector<float> yv = graph.read_output<float>(out);
    bool finite = (yv.size() == static_cast<size_t>(B * T * D));
    for (float v : yv) finite = finite && std::isfinite(v);
    expect(finite, "Long CFG FlashAttention (T=1024, B=2, GQA) outputs are finite");
}

void test_diffusion_helpers() {
    const std::vector<float> emb = nn::diffusion::sinusoidal_timestep_embedding(0.25f, 16);
    expect(emb.size() == 16 && std::isfinite(emb[0]) && std::isfinite(emb[15]),
           "sinusoidal_timestep_embedding produces expected dim");
    const std::vector<float> sched = nn::diffusion::make_linear_schedule(4, 0.0f, 1.0f, -0.5f);
    expect(sched.size() == 5 && std::abs(sched.front()) < 1e-6f && std::abs(sched.back() - 1.0f) < 1e-6f,
           "sway schedule endpoints match [t_start, t_end]");

    std::vector<float> x_mid = {1.0f};
    std::vector<float> x_heun = {1.0f};
    const std::vector<float> lin_sched = nn::diffusion::make_linear_schedule(20, 0.0f, 1.0f);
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
    try {
        ggml_backend_t cpu = runtime::create_backend("cpu", 4);
        expect(cpu != nullptr, "create cpu backend");
        if (cpu) {
            test_group_norm(cpu);
            test_group_norm_large(cpu);
            test_bilstm_f16_and_conv_transpose_op(cpu);
            test_batched_bilstm_and_adain1d(cpu);
            test_dit_mha_cross_gqa_and_persistent_multi_output(cpu);
            test_long_cfg_flash_attention(cpu);
            ggml_backend_free(cpu);
        }

        ggml_backend_t cuda = runtime::create_backend("CUDA0", 1);
        if (cuda) {
            test_group_norm(cuda);
            test_group_norm_large(cuda);
            test_bilstm_f16_and_conv_transpose_op(cuda);
            test_batched_bilstm_and_adain1d(cuda);
            test_dit_mha_cross_gqa_and_persistent_multi_output(cuda);
            test_long_cfg_flash_attention(cuda);
            ggml_backend_free(cuda);
        }

        ggml_backend_t sycl = runtime::create_backend("SYCL0", 1);
        if (sycl) {
            test_group_norm(sycl);
            test_group_norm_large(sycl);
            test_bilstm_f16_and_conv_transpose_op(sycl);
            test_batched_bilstm_and_adain1d(sycl);
            test_dit_mha_cross_gqa_and_persistent_multi_output(sycl);
            test_long_cfg_flash_attention(sycl);
            ggml_backend_free(sycl);
        }

        test_diffusion_helpers();
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        ++failures;
    }

    if (failures == 0) {
        std::cout << "ALL NN BLOCKS UNIT TESTS PASSED\n";
        return 0;
    }
    std::cerr << failures << " test(s) FAILED\n";
    return 1;
}
