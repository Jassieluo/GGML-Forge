#include "providers/indextts/models/s2mel.h"

#include "gguf.h"
#include "io/fs.h"
#include "io/gguf.h"
#include "io/load.h"
#include "nn/functional/activation.h"
#include "nn/functional/attention.h"
#include "nn/functional/interpolation.h"
#include "nn/functional/normalization.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/policy.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <span>

namespace indextts {
namespace {

void dump_s2mel_bin(const std::string& dir, const std::string& name, const float* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(io::utf8_to_path(dir));
    std::ofstream f(io::utf8_to_path(dir) / name, std::ios::binary);
    if (f) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

std::vector<float> make_sinusoidal_t(float t_val) {
    constexpr int half = 128;
    std::vector<float> emb(256);
    const double log_period = std::log(10000.0);
    for (int i = 0; i < half; ++i) {
        float freq = static_cast<float>(std::exp(-log_period * static_cast<double>(i) / half));
        // Match s2mel.pth checkpoint freqs (saved after BF16 round-to-nearest-even)
        uint32_t bits = 0;
        std::memcpy(&bits, &freq, sizeof(bits));
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        bits &= 0xFFFF0000u;
        std::memcpy(&freq, &bits, sizeof(freq));
        const float arg = 1000.0f * t_val * freq;
        emb[static_cast<size_t>(i)] = std::cos(arg);
        emb[static_cast<size_t>(half + i)] = std::sin(arg);
    }
    return emb;
}

} // namespace

tensor::Tensor cfm_euler_next(const tensor::Tensor& x_in, const tensor::Tensor& delta) {
    tensor::Context& context = tensor::require_same_context(x_in, delta);
    ggml_context* ctx = context.native_handle();
    ggml_tensor* next_raw = ggml_add(ctx, x_in.as_ggml_3d(), delta.as_ggml_3d());
    return tensor::Tensor::from_ggml(context, next_raw, x_in.shape());
}

tensor::Tensor S2MelLRBlock::forward(const tensor::Tensor& x_cl) {
    tensor::Context& context = tensor::require_context(x_cl);
    const tensor::Tensor h = c.forward(x_cl); // [C, L]
    const int64_t C = h.size(0);
    const tensor::Tensor normed = nn::functional::group_norm(
        h.unsqueeze(0), 1,
        context.wrap(nw.tensor(), {C}),
        context.wrap(nb.tensor(), {C}),
        1e-5f).squeeze(0);
    return nn::functional::mish(normed);
}

tensor::Tensor LengthRegulator::forward(
    const tensor::Tensor& feat_td,
    int target_len
) {
    const tensor::Tensor h_td = in_proj.forward(feat_td); // [T_in, 512]
    const tensor::Tensor up_td = nn::functional::interpolate_nearest(h_td, target_len); // [target_len, 512]
    tensor::Tensor h_cl = up_td.transpose(0, 1).contiguous();      // [512, target_len]
    for (size_t i = 0; i < b.size(); ++i) {
        h_cl = b[i].forward(h_cl);
    }
    h_cl = out.forward(h_cl);
    return h_cl.transpose(0, 1).contiguous();                      // [target_len, 512]
}

tensor::Tensor DiTAdaNorm::forward(
    const tensor::Tensor& x,
    const tensor::Tensor& emb
) {
    tensor::Context& context = tensor::require_same_context(x, emb);
    ggml_context* ctx = context.native_handle();
    // x: [B, S, D], emb: [B, 1, D] -> wb [B, 1, 2*D]
    const tensor::Tensor wb = proj.forward(emb);
    const tensor::Tensor w = wb.slice(2, 0, dim).contiguous();
    const tensor::Tensor b = wb.slice(2, dim, 2 * dim).contiguous();
    const tensor::Tensor n = nn::functional::rms_norm(
        x, context.wrap(nw.tensor(), {dim}), eps);
    ggml_tensor* n_raw = n.as_ggml_3d();
    ggml_tensor* modulated = ggml_add(
        ctx,
        ggml_mul(ctx, n_raw, ggml_repeat(ctx, w.as_ggml_3d(), n_raw)),
        ggml_repeat(ctx, b.as_ggml_3d(), n_raw));
    return tensor::Tensor::from_ggml(context, modulated, x.shape());
}

tensor::Tensor DiTBlock::forward(
    const tensor::Tensor& x_in,
    const tensor::Tensor& t_emb,
    const tensor::Tensor& pos_t,
    const tensor::Tensor& skip_x
) {
    tensor::Context& context = tensor::require_same_context(x_in, t_emb, pos_t, skip_x);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor x = x_in;
    if (skip_in && skip_x.defined()) {
        x = skip_in->forward(tensor::Tensor::cat({x, skip_x}, 2));
    }

    const int64_t B = x.size(0);
    const int64_t S = x.size(1);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const tensor::Tensor hn = an.forward(x, t_emb);
    const tensor::Tensor qkv = wqkv.forward(hn); // [B, S, 3*dim]
    tensor::Tensor q_t = qkv.slice(2, 0, dim).contiguous().reshape({B, S, n_head, head_dim});
    tensor::Tensor k_t = qkv.slice(2, dim, 2 * dim).contiguous().reshape({B, S, n_head, head_dim});
    const tensor::Tensor v_t = qkv.slice(2, 2 * dim, 3 * dim).contiguous().reshape({B, S, n_head, head_dim});

    // Interleaved RoPE matching gpt_fast/model.py::apply_rotary_emb
    ggml_context* ctx = context.native_handle();
    ggml_tensor* pos_raw = pos_t.as_ggml_1d();
    ggml_tensor* q_rope = ggml_rope_ext(
        ctx, q_t.as_ggml_4d(), pos_raw, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
        0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor* k_rope = ggml_rope_ext(
        ctx, k_t.as_ggml_4d(), pos_raw, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
        0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    q_t = tensor::Tensor::from_ggml(context, q_rope, {B, S, n_head, head_dim});
    k_t = tensor::Tensor::from_ggml(context, k_rope, {B, S, n_head, head_dim});

    const tensor::Tensor Q = q_t.permute({0, 2, 1, 3}).contiguous();
    const tensor::Tensor K = k_t.permute({0, 2, 1, 3}).contiguous();
    const tensor::Tensor V = v_t.permute({0, 2, 1, 3}).contiguous();

    const tensor::Tensor att = nn::functional::attention(Q, K, V, {}, nullptr, scale, -1)
                                   .permute({0, 2, 1, 3})
                                   .contiguous()
                                   .reshape({B, S, dim});
    const tensor::Tensor h = x + wo.forward(att);

    const tensor::Tensor fn_out = fn.forward(h, t_emb);
    const tensor::Tensor gate = w1.forward(fn_out).silu();
    const tensor::Tensor up = w3.forward(fn_out);
    const tensor::Tensor ff = w2.forward(gate * up);
    return h + ff;
}

tensor::Tensor S2MelWaveNet::forward(
    const tensor::Tensor& x_bcl,
    const tensor::Tensor& g_bcl
) {
    tensor::Context& context = tensor::require_same_context(x_bcl, g_bcl);
    ggml_context* ctx = context.native_handle();
    const int64_t T = x_bcl.size(2);
    const tensor::Tensor g_all = cond.forward(g_bcl); // [B, 2*hidden*n_layers, 1]
    tensor::Tensor output;
    tensor::Tensor x = x_bcl;

    const int n_layers = static_cast<int>(L.size());
    for (int i = 0; i < n_layers; ++i) {
        const tensor::Tensor padded = pad1d_cl(
            x, 2, 2, ggml_ops_ext::ops_pad_mode::reflect, 0.0f);
        const tensor::Tensor x_in = L[static_cast<size_t>(i)].in_c.forward(padded); // [B, 1024, T]

        const tensor::Tensor g_i = g_all.slice(
            1, static_cast<int64_t>(i) * 2 * hidden, static_cast<int64_t>(i + 1) * 2 * hidden
        ).contiguous(); // [B, 1024, 1]
        ggml_tensor* x_in_raw = x_in.as_ggml_3d();
        ggml_tensor* added_raw = ggml_add(ctx, x_in_raw, ggml_repeat(ctx, g_i.as_ggml_3d(), x_in_raw));
        const tensor::Tensor added_btc = tensor::Tensor::from_ggml(context, added_raw, x_in.shape())
                                             .permute({0, 2, 1})
                                             .contiguous(); // [B, T, 1024]

        const tensor::Tensor acts_btc = nn::functional::gated_tanh_sigmoid(added_btc, hidden); // [B, T, 512]
        const tensor::Tensor acts_bcl = acts_btc.permute({0, 2, 1}).contiguous(); // [B, 512, T]

        const tensor::Tensor rs = L[static_cast<size_t>(i)].rs_c.forward(acts_bcl);
        if (i < n_layers - 1) {
            const tensor::Tensor res_act = rs.slice(1, 0, hidden).contiguous();
            const tensor::Tensor skip_act = rs.slice(1, hidden, 2 * hidden).contiguous();
            x = x + res_act;
            output = output.defined() ? (output + skip_act) : skip_act;
        } else {
            output = output.defined() ? (output + rs) : rs;
        }
        (void)T;
    }
    return output;
}

IndexS2MelModel::IndexS2MelModel(const S2MelConfig& cfg)
    : tr_norm(cfg.hidden_dim, cfg.norm_eps),
      wn(cfg.wavenet_layers, cfg.wavenet_hidden),
      cfg_(cfg) {
    tr.reserve(static_cast<size_t>(std::max(0, cfg_.depth)));
    for (int i = 0; i < cfg_.depth; ++i) {
        const bool has_skip_in = (i > cfg_.depth / 2);
        tr.emplace_back(cfg_.hidden_dim, cfg_.num_heads, cfg_.rope_base, cfg_.norm_eps, has_skip_in);
    }
    conv2.stride = 1;
    conv2.padding = 0;
    conv2.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

bool IndexS2MelModel::load(const std::string& gguf_path, ggml_backend_t backend) {
    if (!backend) return false;
    try {
        io::GGUFSource source(gguf_path);
        const io::LoadResult loaded = io::load_into(*this, source, backend);
        if (!loaded) {
            std::cerr << "[IndexTTS S2Mel] load_into failed: " << loaded.error << std::endl;
            return false;
        }
        this->set_backend(backend);
        backend_ = backend;
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[IndexTTS S2Mel] load exception: " << e.what() << std::endl;
        return false;
    }
}

std::vector<float> IndexS2MelModel::regulate_length(
    const float* feat_1024,
    int n_in,
    int target_len,
    ggml_backend_t backend,
    runtime::Workspace* workspace
) const {
    if (!loaded_ || !feat_1024 || n_in <= 0 || target_len <= 0) return {};
    ggml_backend_t target = backend ? backend : backend_;

    runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    tensor::Context context(target, policy);

    IndexS2MelModel* self = const_cast<IndexS2MelModel*>(this);
    const tensor::Tensor feat = context.constant<float>(
        "lr.in", {n_in, cfg_.content_in_channels},
        std::span<const float>(feat_1024, static_cast<size_t>(n_in) * cfg_.content_in_channels));
    const tensor::Tensor cond = self->lr.forward(feat, target_len); // [target_len, 512]

    runtime::Executor executor(target, workspace, policy);
    runtime::Graph graph = executor.build(context, cond);
    graph.run();
    return graph.read_output<float>(cond);
}

std::vector<float> IndexS2MelModel::infer_cfm(
    const float* prompt_cond_512,
    int prompt_len,
    const float* gen_cond_512,
    int gen_len,
    const float* ref_mel_80,
    const std::vector<float>& style_192,
    int n_steps,
    float cfg_rate,
    std::mt19937_64& rng,
    ggml_backend_t backend,
    runtime::Workspace* workspace,
    const std::string& dump_dir
) const {
    (void)workspace;
    if (!loaded_ || gen_len <= 0 || prompt_len <= 0 || !prompt_cond_512 || !gen_cond_512 || !ref_mel_80) {
        return {};
    }
    ggml_backend_t target = backend ? backend : backend_;
    const int T = prompt_len + gen_len;
    const int C_mel = cfg_.in_channels;      // 80
    const int D_c = cfg_.content_channels;   // 512
    const int D_s = cfg_.style_dim;          // 192
    const int steps = std::max(1, n_steps);

    // Prepare static CFG inputs for Batch=2:
    // B=0 (conditional): prompt_x=[ref_mel, 0], cond=[prompt_cond, gen_cond], style=style_192
    // B=1 (null):        prompt_x=0, cond=0, style=0
    // Shapes for DiT linear layers: [B=2, T, C]
    std::vector<float> px_b2(static_cast<size_t>(2) * T * C_mel, 0.0f);
    for (int t = 0; t < prompt_len; ++t) {
        for (int m = 0; m < C_mel; ++m) {
            px_b2[static_cast<size_t>(t) * C_mel + m] = ref_mel_80[static_cast<size_t>(m) * prompt_len + t];
        }
    }

    std::vector<float> cond_b2(static_cast<size_t>(2) * T * D_c, 0.0f);
    std::memcpy(cond_b2.data(), prompt_cond_512, static_cast<size_t>(prompt_len) * D_c * sizeof(float));
    std::memcpy(cond_b2.data() + static_cast<size_t>(prompt_len) * D_c, gen_cond_512, static_cast<size_t>(gen_len) * D_c * sizeof(float));

    std::vector<float> style_b2(static_cast<size_t>(2) * D_s, 0.0f);
    std::memcpy(style_b2.data(), style_192.data(), static_cast<size_t>(D_s) * sizeof(float));

    // Initial Gaussian noise [T, 80] (C_mel fastest), with prompt region [:prompt_len] zeroed!
    std::vector<float> x_cur(static_cast<size_t>(T) * C_mel, 0.0f);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    for (int t = prompt_len; t < T; ++t) {
        for (int m = 0; m < C_mel; ++m) {
            x_cur[static_cast<size_t>(t) * C_mel + m] = ndist(rng);
        }
    }
    if (!dump_dir.empty()) {
        dump_s2mel_bin(dump_dir, "cfm_z_init.bin", x_cur.data(), x_cur.size());
    }

    // Build reusable GPU-resident CFM + CFG Euler step graph
    runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    tensor::Context context(target, policy);
    tensor::Context::BackendGuard guard = context.use_backend(target);
    ggml_context* ctx = context.native_handle();

    const float dt = 1.0f / static_cast<float>(steps);
    std::vector<int32_t> pos_vals(static_cast<size_t>(T));
    std::iota(pos_vals.begin(), pos_vals.end(), 0);
    std::vector<float> sr_zeros(static_cast<size_t>(D_s) * T * 2, 0.0f);
    std::vector<float> gen_mask(static_cast<size_t>(T), 0.0f);
    for (int t = prompt_len; t < T; ++t) {
        gen_mask[static_cast<size_t>(t)] = dt;
    }

    const tensor::Tensor x_in_t = context.input<float>("cfm.x_in", {1, T, C_mel});
    const tensor::Tensor t_freq_t = context.input<float>("cfm.t_freq", {2, 1, 256});
    const tensor::Tensor px_t = context.constant<float>("cfm.px", {2, T, C_mel}, std::span<const float>(px_b2));
    const tensor::Tensor cond_raw_t = context.constant<float>("cfm.cond_raw", {2, T, D_c}, std::span<const float>(cond_b2));
    const tensor::Tensor style_t = context.constant<float>("cfm.style", {2, 1, D_s}, std::span<const float>(style_b2));
    const tensor::Tensor pos_t = context.constant<int32_t>("cfm.pos", {T}, std::span<const int32_t>(pos_vals));
    const tensor::Tensor style_rep_target = context.constant<float>("cfm.style_rep", {2, T, D_s}, std::span<const float>(sr_zeros));
    const tensor::Tensor gen_mask_t = context.constant<float>("cfm.gen_mask", {1, T, 1}, std::span<const float>(gen_mask));

    ggml_tensor* x_in_b2_raw = ggml_repeat(ctx, x_in_t.as_ggml_3d(), px_t.as_ggml_3d()); // [2, T, 80]
    const tensor::Tensor x_in_b2 = tensor::Tensor::from_ggml(context, x_in_b2_raw, {2, T, C_mel});

    IndexS2MelModel* self = const_cast<IndexS2MelModel*>(this);
    const tensor::Tensor emb_t1 = self->t1.forward(t_freq_t);     // [2, 1, 512]
    const tensor::Tensor emb_t2 = self->t2.forward(t_freq_t);     // [2, 1, 512]
    const tensor::Tensor cond_p = self->cond_proj.forward(cond_raw_t); // [2, T, 512]
    ggml_tensor* style_rep_raw = ggml_repeat(ctx, style_t.as_ggml_3d(), style_rep_target.as_ggml_3d());
    const tensor::Tensor style_rep = tensor::Tensor::from_ggml(context, style_rep_raw, {2, T, D_s});

    const tensor::Tensor x_merged = tensor::Tensor::cat({x_in_b2, px_t, cond_p, style_rep}, 2); // [2, T, 864]
    tensor::Tensor h = self->merge.forward(x_merged);              // [2, T, 512]

    // 13-layer UViT Transformer
    std::vector<tensor::Tensor> skip_stack;
    const int mid = cfg_.depth / 2;
    for (int i = 0; i < cfg_.depth; ++i) {
        tensor::Tensor skip_x;
        if (i > mid && !skip_stack.empty()) {
            skip_x = skip_stack.back();
            skip_stack.pop_back();
        }
        h = self->tr[static_cast<size_t>(i)].forward(h, emb_t1, pos_t, skip_x);
        if (i < mid) {
            skip_stack.push_back(h);
        }
    }
    tensor::Tensor x_res = self->tr_norm.forward(h, emb_t1);        // [2, T, 512]
    x_res = self->skip_lin.forward(tensor::Tensor::cat({x_res, x_in_b2}, 2)); // [2, T, 512]

    // WaveNet post-net: [B, T, D] -> [B, D, T]
    const tensor::Tensor wn_in_bcl = self->conv1.forward(x_res).permute({0, 2, 1}).contiguous(); // [2, 512, T]
    const tensor::Tensor g_bcl = emb_t2.permute({0, 2, 1}).contiguous();                                  // [2, 512, 1]
    const tensor::Tensor wn_out_btc = self->wn.forward(wn_in_bcl, g_bcl).permute({0, 2, 1}).contiguous(); // [2, T, 512]
    const tensor::Tensor x_post = wn_out_btc + self->res_proj.forward(x_res);

    // FinalLayer: shift, scale = adaLN_modulation(silu(emb_t1)).chunk(2); x*(1+scale)+shift
    const tensor::Tensor fl_ss = self->fl_mod.forward(emb_t1.silu()); // [2, 1, 1024]
    const tensor::Tensor shift = fl_ss.slice(2, 0, D_c).contiguous();
    const tensor::Tensor scale_p = fl_ss.slice(2, D_c, 2 * D_c).contiguous();
    ggml_tensor* normed_raw = ggml_norm(ctx, x_post.as_ggml_3d(), 1e-6f);
    const tensor::Tensor scale_1 = scale_p + 1.0f;
    ggml_tensor* mod_x_raw = ggml_add(
        ctx,
        ggml_mul(ctx, normed_raw, ggml_repeat(ctx, scale_1.as_ggml_3d(), normed_raw)),
        ggml_repeat(ctx, shift.as_ggml_3d(), normed_raw));
    const tensor::Tensor mod_x = tensor::Tensor::from_ggml(context, mod_x_raw, x_post.shape());
    const tensor::Tensor fl_out = self->fl_lin.forward(mod_x);     // [2, T, 512]
    const tensor::Tensor out_bcl = self->conv2.forward(fl_out.permute({0, 2, 1}).contiguous()); // [2, 80, T]
    const tensor::Tensor out_btc = out_bcl.permute({0, 2, 1}).contiguous(); // [2, T, 80]
    const tensor::Tensor out_f32 = (out_btc.dtype() == GGML_TYPE_F32) ? out_btc : out_btc.cast(GGML_TYPE_F32);
    const tensor::Tensor d0 = out_f32.slice(0, 0, 1).contiguous();          // [1, T, 80]
    const tensor::Tensor d1 = out_f32.slice(0, 1, 2).contiguous();          // [1, T, 80]
    const tensor::Tensor cfg_v = d0 * (1.0f + cfg_rate) - d1 * cfg_rate;    // [1, T, 80]
    ggml_tensor* cfg_raw = cfg_v.as_ggml_3d();
    ggml_tensor* delta_raw = ggml_mul(ctx, cfg_raw, ggml_repeat(ctx, gen_mask_t.as_ggml_3d(), cfg_raw));
    const tensor::Tensor delta_t = tensor::Tensor::from_ggml(context, delta_raw, cfg_v.shape());
    const tensor::Tensor x_next = cfm_euler_next(x_in_t, delta_t); // [1, T, 80]

    runtime::Executor executor(target, nullptr, policy);
    runtime::Graph cfm_graph = executor.build(context, x_next, {.persistent = true});
    if (!cfm_graph.is_valid()) return {};
    cfm_graph.set_input(x_in_t, x_cur.data(), x_cur.size());

    // Precompute all sinusoidal timestep pairs before stepping on GPU.
    std::vector<std::vector<float>> tf_table(static_cast<size_t>(steps), std::vector<float>(512));
    for (int step = 0; step < steps; ++step) {
        const float t_val = static_cast<float>(step) * dt;
        const std::vector<float> tf = make_sinusoidal_t(t_val);
        std::memcpy(tf_table[static_cast<size_t>(step)].data(), tf.data(), 256 * sizeof(float));
        std::memcpy(tf_table[static_cast<size_t>(step)].data() + 256, tf.data(), 256 * sizeof(float));
    }

    for (int step = 0; step < steps; ++step) {
        cfm_graph.set_input(t_freq_t, tf_table[static_cast<size_t>(step)].data(), 512);
        cfm_graph.run();
        if (step + 1 < steps) {
            ggml_backend_tensor_copy(x_next.raw(), x_in_t.raw());
        }
    }
    cfm_graph.read_output(x_next, x_cur.data(), x_cur.size());

    // Transpose generated slice [gen_len, 80] (C_mel fastest) -> [80, gen_len] (gen_len fastest) for BigVGAN!
    std::vector<float> mel_gen(static_cast<size_t>(gen_len) * C_mel);
    for (int t = 0; t < gen_len; ++t) {
        for (int m = 0; m < C_mel; ++m) {
            mel_gen[static_cast<size_t>(m) * gen_len + t] = x_cur[static_cast<size_t>(prompt_len + t) * C_mel + m];
        }
    }
    return mel_gen;
}

} // namespace indextts
