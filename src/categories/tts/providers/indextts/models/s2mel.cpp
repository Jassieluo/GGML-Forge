#include "providers/indextts/models/s2mel.h"

#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>

namespace indextts {
namespace {

void dump_s2mel_bin(const std::string& dir, const std::string& name, const float* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(std::filesystem::u8path(dir));
    std::ofstream f(std::filesystem::u8path(dir) / name, std::ios::binary);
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

ggml_tensor* S2MelLRBlock::forward(nn::Context& context, ggml_tensor* x_lc, ggml_backend_t backend) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* h = conv1d_lcn_forward(context, c, x_lc, backend); // [L, C]
    const int64_t L = h->ne[0];
    const int64_t C = h->ne[1];
    // ggml_ops_group_norm normalizes across [ne[0], ne[1]] with ne[2] as channel axis
    ggml_tensor* h4 = ggml_reshape_4d(ctx, h, L, 1, C, 1);
    h4 = nn::functional::group_norm(ctx, h4, 1, nw.tensor(), nb.tensor(), 1e-5f);
    h = ggml_reshape_2d(ctx, h4, L, C);
    return nn::functional::mish(ctx, h, backend);
}

ggml_tensor* LengthRegulator::forward(
    nn::Context& context,
    ggml_tensor* feat_cl,
    int target_len,
    ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* h_cl = indextts_linear_forward(context, in_proj, feat_cl); // [512, T_in]
    h_cl = nn::functional::interpolate_nearest(context, h_cl, target_len);   // [512, target_len]
    ggml_tensor* h_lc = ggml_cont(ctx, ggml_transpose(ctx, h_cl));           // [target_len, 512]
    for (size_t i = 0; i < b.size(); ++i) {
        h_lc = b[i].forward(context, h_lc, backend);
    }
    h_lc = conv1d_lcn_forward(context, out, h_lc, backend);
    return ggml_cont(ctx, ggml_transpose(ctx, h_lc)); // [512, target_len]
}

ggml_tensor* DiTAdaNorm::forward(nn::Context& context, ggml_tensor* x, ggml_tensor* emb) {
    ggml_context* ctx = context.native_handle();
    // emb: [dim, 1, B] -> wb [2*dim, 1, B]
    ggml_tensor* wb = indextts_linear_forward(context, proj, emb);
    const int64_t B = wb->ne[2];
    ggml_tensor* w = ggml_cont(ctx, ggml_view_3d(ctx, wb, dim, 1, B, wb->nb[1], wb->nb[2], 0));
    ggml_tensor* b = ggml_cont(ctx, ggml_view_3d(ctx, wb, dim, 1, B, wb->nb[1], wb->nb[2],
                                                 static_cast<size_t>(dim) * sizeof(float)));
    ggml_tensor* n = nn::functional::rms_norm(ctx, x, nw.tensor(), eps);
    return ggml_add(ctx, ggml_mul(ctx, n, ggml_repeat(ctx, w, n)), ggml_repeat(ctx, b, n));
}

ggml_tensor* DiTBlock::forward(
    nn::Context& context,
    ggml_tensor* x,
    ggml_tensor* t_emb,
    ggml_tensor* pos_t,
    ggml_tensor* skip_x,
    ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    if (skip_in && skip_x) {
        x = indextts_linear_forward(context, *skip_in, ggml_concat(ctx, x, skip_x, 0));
    }

    const int64_t S = x->ne[1];
    const int64_t B = x->ne[2];
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    ggml_tensor* hn = an.forward(context, x, t_emb);
    ggml_tensor* qkv = indextts_linear_forward(context, wqkv, hn); // [3*dim, S, B]
    ggml_tensor* q_raw = ggml_cont(ctx, ggml_view_3d(ctx, qkv, dim, S, B, qkv->nb[1], qkv->nb[2], 0));
    ggml_tensor* k_raw = ggml_cont(ctx, ggml_view_3d(ctx, qkv, dim, S, B, qkv->nb[1], qkv->nb[2],
                                                     static_cast<size_t>(dim) * sizeof(float)));
    ggml_tensor* v_raw = ggml_cont(ctx, ggml_view_3d(ctx, qkv, dim, S, B, qkv->nb[1], qkv->nb[2],
                                                     static_cast<size_t>(2) * dim * sizeof(float)));

    ggml_tensor* q4 = ggml_reshape_4d(ctx, q_raw, head_dim, n_head, S, B);
    ggml_tensor* k4 = ggml_reshape_4d(ctx, k_raw, head_dim, n_head, S, B);
    ggml_tensor* v4 = ggml_reshape_4d(ctx, v_raw, head_dim, n_head, S, B);

    // Interleaved RoPE matching gpt_fast/model.py::apply_rotary_emb
    q4 = ggml_rope_ext(ctx, q4, pos_t, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                       0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k4 = ggml_rope_ext(ctx, k4, pos_t, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                       0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    ggml_tensor* Q = ggml_cont(ctx, ggml_permute(ctx, q4, 0, 2, 1, 3)); // [head_dim, S, n_head, B]
    ggml_tensor* K = ggml_cont(ctx, ggml_permute(ctx, k4, 0, 2, 1, 3));
    ggml_tensor* V = ggml_cont(ctx, ggml_permute(ctx, v4, 0, 2, 1, 3));

    ggml_tensor* att = ggml_ops_attention(ctx, Q, K, V, nullptr, nullptr, scale, -1, backend);
    att = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, att, 0, 2, 1, 3)), dim, S, B);
    ggml_tensor* h = ggml_add(ctx, x, indextts_linear_forward(context, wo, att));

    ggml_tensor* fn_out = fn.forward(context, h, t_emb);
    ggml_tensor* gate = ggml_silu(ctx, indextts_linear_forward(context, w1, fn_out));
    ggml_tensor* up = indextts_linear_forward(context, w3, fn_out);
    ggml_tensor* ff = indextts_linear_forward(context, w2, ggml_mul(ctx, gate, up));
    return ggml_add(ctx, h, ff);
}

ggml_tensor* S2MelTimestep::forward(nn::Context& context, ggml_tensor* t_freq) {
    ggml_context* ctx = context.native_handle();
    return indextts_linear_forward(context, l2, ggml_silu(ctx, indextts_linear_forward(context, l0, t_freq)));
}

ggml_tensor* S2MelWaveNet::forward(
    nn::Context& context,
    ggml_tensor* x_lc,
    ggml_tensor* g_lc,
    ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    const int64_t T = x_lc->ne[0];
    const int64_t B = x_lc->ne[2];
    ggml_tensor* g_all = conv1d_lcn_forward(context, cond, g_lc, backend); // [1, 8192, B]
    ggml_tensor* output = nullptr;
    ggml_tensor* x = x_lc;

    const int n_layers = static_cast<int>(L.size());
    for (int i = 0; i < n_layers; ++i) {
        ggml_tensor* padded = pad1d_lcn(context, x, 2, 2, ggml_ops_ext::ops_pad_mode::reflect, 0.0f, backend);
        ggml_tensor* x_in = conv1d_lcn_forward(context, L[static_cast<size_t>(i)].in_c, padded, backend); // [T, 1024, B]

        ggml_tensor* g_i = ggml_cont(ctx, ggml_view_3d(
            ctx, g_all, 1, 2 * hidden, B, g_all->nb[1], g_all->nb[2],
            static_cast<size_t>(i) * 2 * hidden * g_all->nb[1]));
        ggml_tensor* added_lc = ggml_add(ctx, x_in, ggml_repeat(ctx, g_i, x_in)); // [T, 1024, B]

        // gated_tanh_sigmoid requires channel dim on ne[0]: [1024, T, B] -> [512, T, B] -> [T, 512, B]
        ggml_tensor* added_cl = ggml_cont(ctx, ggml_permute(ctx, added_lc, 1, 0, 2, 3));
        ggml_tensor* acts_cl = nn::functional::gated_tanh_sigmoid(ctx, added_cl, hidden, backend);
        ggml_tensor* acts_lc = ggml_cont(ctx, ggml_permute(ctx, acts_cl, 1, 0, 2, 3));

        ggml_tensor* rs = conv1d_lcn_forward(context, L[static_cast<size_t>(i)].rs_c, acts_lc, backend);
        if (i < n_layers - 1) {
            ggml_tensor* res_act = ggml_cont(ctx, ggml_view_3d(
                ctx, rs, T, hidden, B, rs->nb[1], rs->nb[2], 0));
            ggml_tensor* skip_act = ggml_cont(ctx, ggml_view_3d(
                ctx, rs, T, hidden, B, rs->nb[1], rs->nb[2],
                static_cast<size_t>(hidden) * rs->nb[1]));
            x = ggml_add(ctx, x, res_act);
            output = output ? ggml_add(ctx, output, skip_act) : skip_act;
        } else {
            output = output ? ggml_add(ctx, output, rs) : rs;
        }
    }
    return output;
}

IndexS2MelModel::IndexS2MelModel(const S2MelConfig& cfg)
    : tr_norm(submodule<DiTAdaNorm>("tr_n", cfg.hidden_dim, cfg.norm_eps)),
      wn(submodule<S2MelWaveNet>("wn", cfg.wavenet_layers, cfg.wavenet_hidden)),
      cfg_(cfg) {
    for (int i = 0; i < cfg_.depth; ++i) {
        const bool has_skip_in = (i > cfg_.depth / 2);
        tr.emplace_back(cfg_.hidden_dim, cfg_.num_heads, cfg_.rope_base, cfg_.norm_eps, has_skip_in);
    }
    conv2.stride = 1;
    conv2.padding = 0;
}

bool IndexS2MelModel::load(const std::string& gguf_path, ggml_backend_t backend) {
    if (!backend) return false;
    try {
        nn::io::GGUFSource source(gguf_path);
        auto loaded = nn::io::load_into(*this, source, backend);
        if (!loaded) {
            std::cerr << "[IndexTTS S2Mel] load_into failed: " << loaded.error << std::endl;
            return false;
        }
        weights_ = loaded.state;
        this->to(backend);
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
    nn::Workspace* workspace
) const {
    if (!loaded_ || !feat_1024 || n_in <= 0 || target_len <= 0) return {};
    ggml_backend_t target = backend ? backend : backend_;

    nn::ComputePolicy policy = nn::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    nn::Context context(16 * 1024 * 1024);
    context.set_compute_policy(policy);

    auto* self = const_cast<IndexS2MelModel*>(this);
    ggml_tensor* feat = context.constant<float>(
        "lr.in", {cfg_.content_in_channels, n_in},
        nn::data::copy(feat_1024, static_cast<size_t>(n_in) * cfg_.content_in_channels));
    ggml_tensor* cond = self->lr.forward(context, feat, target_len, target); // [512, target_len]
    ggml_cgraph* graph = context.build(cond, 2048);

    nn::Workspace local_ws(target);
    nn::Workspace* ws = workspace ? workspace : &local_ws;
    nn::Executor executor(target, ws, policy);
    executor.prepare(context, graph);
    context.materialize();
    executor.compute(context, graph);
    executor.synchronize();

    std::vector<float> out(static_cast<size_t>(target_len) * cfg_.content_channels);
    ggml_backend_tensor_get(cond, out.data(), 0, out.size() * sizeof(float));
    return out;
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
    nn::Workspace* workspace,
    const std::string& dump_dir
) const {
    if (!loaded_ || gen_len <= 0 || prompt_len <= 0 || !prompt_cond_512 || !gen_cond_512 || !ref_mel_80) {
        return {};
    }
    ggml_backend_t target = backend ? backend : backend_;
    const int T = prompt_len + gen_len;
    const int C_mel = cfg_.in_channels; // 80
    const int D_c = cfg_.content_channels; // 512
    const int D_s = cfg_.style_dim; // 192
    const int steps = std::max(1, n_steps);

    // Prepare static CFG inputs for Batch=2:
    // B=0 (conditional): prompt_x=[ref_mel, 0], cond=[prompt_cond, gen_cond], style=style_192
    // B=1 (null):        prompt_x=0, cond=0, style=0
    // Shapes for DiT linear layers: [C, T, 2]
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

    // Initial Gaussian noise [80, T] (same x for B=0 and B=1), with prompt region [:prompt_len] zeroed!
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

    // Build reusable CFG estimator graph for (B=2, T)
    nn::ComputePolicy policy = nn::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    nn::Context context(64 * 1024 * 1024);
    context.set_compute_policy(policy);
    ggml_context* ctx = context.native_handle();

    struct CfmInputBuf {
        ggml_context* ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ~CfmInputBuf() {
            if (buf) ggml_backend_buffer_free(buf);
            if (ctx) ggml_free(ctx);
        }
    } in_buf;
    {
        ggml_init_params init{ggml_tensor_overhead() * 16, nullptr, true};
        in_buf.ctx = ggml_init(init);
        if (!in_buf.ctx) return {};
    }
    ggml_tensor* x_in_t = ggml_new_tensor_3d(in_buf.ctx, GGML_TYPE_F32, C_mel, T, 2);
    ggml_tensor* t_freq_t = ggml_new_tensor_3d(in_buf.ctx, GGML_TYPE_F32, 256, 1, 2);
    ggml_tensor* px_t = ggml_new_tensor_3d(in_buf.ctx, GGML_TYPE_F32, C_mel, T, 2);
    ggml_tensor* cond_raw_t = ggml_new_tensor_3d(in_buf.ctx, GGML_TYPE_F32, D_c, T, 2);
    ggml_tensor* style_t = ggml_new_tensor_3d(in_buf.ctx, GGML_TYPE_F32, D_s, 1, 2);
    ggml_tensor* pos_t = ggml_new_tensor_1d(in_buf.ctx, GGML_TYPE_I32, T);
    ggml_tensor* style_rep_target = ggml_new_tensor_3d(in_buf.ctx, GGML_TYPE_F32, D_s, T, 2);
    in_buf.buf = ggml_backend_alloc_ctx_tensors(in_buf.ctx, target);
    if (!in_buf.buf) return {};

    std::vector<int32_t> pos_vals(static_cast<size_t>(T));
    std::iota(pos_vals.begin(), pos_vals.end(), 0);
    std::vector<float> sr_zeros(static_cast<size_t>(D_s) * T * 2, 0.0f);
    ggml_backend_tensor_set(px_t, px_b2.data(), 0, px_b2.size() * sizeof(float));
    ggml_backend_tensor_set(cond_raw_t, cond_b2.data(), 0, cond_b2.size() * sizeof(float));
    ggml_backend_tensor_set(style_t, style_b2.data(), 0, style_b2.size() * sizeof(float));
    ggml_backend_tensor_set(pos_t, pos_vals.data(), 0, pos_vals.size() * sizeof(int32_t));
    ggml_backend_tensor_set(style_rep_target, sr_zeros.data(), 0, sr_zeros.size() * sizeof(float));

    auto* self = const_cast<IndexS2MelModel*>(this);
    ggml_tensor* emb_t1 = self->t1.forward(context, t_freq_t); // [512, 1, 2]
    ggml_tensor* emb_t2 = self->t2.forward(context, t_freq_t); // [512, 1, 2]
    ggml_tensor* cond_p = indextts_linear_forward(context, self->cond_proj, cond_raw_t); // [512, T, 2]
    ggml_tensor* style_rep = ggml_repeat(ctx, style_t, style_rep_target);

    ggml_tensor* x_merged = ggml_concat(ctx, ggml_concat(ctx, x_in_t, px_t, 0), ggml_concat(ctx, cond_p, style_rep, 0), 0); // [864, T, 2]
    ggml_tensor* h = indextts_linear_forward(context, self->merge, x_merged); // [512, T, 2]

    // 13-layer UViT Transformer
    std::vector<ggml_tensor*> skip_stack;
    const int mid = cfg_.depth / 2;
    for (int i = 0; i < cfg_.depth; ++i) {
        ggml_tensor* skip_x = nullptr;
        if (i > mid && !skip_stack.empty()) {
            skip_x = skip_stack.back();
            skip_stack.pop_back();
        }
        h = self->tr[static_cast<size_t>(i)].forward(context, h, emb_t1, pos_t, skip_x, target);
        if (i < mid) {
            skip_stack.push_back(h);
        }
    }
    ggml_tensor* x_res = self->tr_norm.forward(context, h, emb_t1); // [512, T, 2]
    x_res = indextts_linear_forward(context, self->skip_lin, ggml_concat(ctx, x_res, x_in_t, 0)); // [512, T, 2]

    // WaveNet post-net: convert [D, T, B] -> [T, D, B]
    ggml_tensor* wn_in_cl = indextts_linear_forward(context, self->conv1, x_res); // [512, T, 2]
    ggml_tensor* wn_in_lc = ggml_cont(ctx, ggml_permute(ctx, wn_in_cl, 1, 0, 2, 3)); // [T, 512, 2]
    ggml_tensor* g_lc = ggml_cont(ctx, ggml_permute(ctx, emb_t2, 1, 0, 2, 3)); // [1, 512, 2]
    ggml_tensor* wn_out_lc = self->wn.forward(context, wn_in_lc, g_lc, target); // [T, 512, 2]
    ggml_tensor* wn_out_cl = ggml_cont(ctx, ggml_permute(ctx, wn_out_lc, 1, 0, 2, 3)); // [512, T, 2]
    ggml_tensor* x_post = ggml_add(ctx, wn_out_cl, indextts_linear_forward(context, self->res_proj, x_res));

    // FinalLayer: shift, scale = adaLN_modulation(silu(emb_t1)).chunk(2); x*(1+scale)+shift
    ggml_tensor* fl_ss = indextts_linear_forward(context, self->fl_mod, ggml_silu(ctx, emb_t1)); // [1024, 1, 2]
    ggml_tensor* shift = ggml_cont(ctx, ggml_view_3d(ctx, fl_ss, D_c, 1, 2, fl_ss->nb[1], fl_ss->nb[2], 0));
    ggml_tensor* scale_p = ggml_cont(ctx, ggml_view_3d(ctx, fl_ss, D_c, 1, 2, fl_ss->nb[1], fl_ss->nb[2],
                                                       static_cast<size_t>(D_c) * sizeof(float)));
    ggml_tensor* normed = ggml_norm(ctx, x_post, 1e-6f);
    ggml_tensor* scale_1 = nn::functional::add_scalar(ctx, scale_p, 1.0f);
    ggml_tensor* mod_x = ggml_add(ctx, ggml_mul(ctx, normed, ggml_repeat(ctx, scale_1, normed)),
                                  ggml_repeat(ctx, shift, normed));
    ggml_tensor* fl_out = indextts_linear_forward(context, self->fl_lin, mod_x); // [512, T, 2]
    ggml_tensor* out_lc = conv1d_lcn_forward(
        context, self->conv2, ggml_cont(ctx, ggml_permute(ctx, fl_out, 1, 0, 2, 3)), target); // [T, 80, 2]
    ggml_tensor* out_cl = ggml_cont(ctx, ggml_permute(ctx, out_lc, 1, 0, 2, 3)); // [80, T, 2]
    ggml_set_output(out_cl);

    ggml_cgraph* graph = context.build(out_cl, 8192);
    nn::Workspace local_ws(target);
    nn::Workspace* ws = workspace ? workspace : &local_ws;
    nn::Executor executor(target, ws, policy);
    executor.prepare(context, graph);
    context.materialize();

    // Note style_rep needs zeros for repeat shape target? Actually ggml_repeat only inspects target shape!
    // Wait: make sure all inputs (x_in_t, t_freq_t) are uploaded before each step:
    std::vector<float> x_b2(static_cast<size_t>(2) * T * C_mel);
    std::vector<float> tf_b2(2 * 256);
    std::vector<float> dphi_b2(static_cast<size_t>(2) * T * C_mel);

    const float dt = 1.0f / static_cast<float>(steps);
    for (int step = 0; step < steps; ++step) {
        const float t_val = static_cast<float>(step) * dt;
        const auto tf = make_sinusoidal_t(t_val);
        std::memcpy(tf_b2.data(), tf.data(), 256 * sizeof(float));
        std::memcpy(tf_b2.data() + 256, tf.data(), 256 * sizeof(float));

        const size_t half_sz = static_cast<size_t>(T) * C_mel;
        std::memcpy(x_b2.data(), x_cur.data(), half_sz * sizeof(float));
        std::memcpy(x_b2.data() + half_sz, x_cur.data(), half_sz * sizeof(float));

        ggml_backend_tensor_set(x_in_t, x_b2.data(), 0, x_b2.size() * sizeof(float));
        ggml_backend_tensor_set(t_freq_t, tf_b2.data(), 0, tf_b2.size() * sizeof(float));
        executor.compute(context, graph);
        executor.synchronize();
        ggml_backend_tensor_get(out_cl, dphi_b2.data(), 0, dphi_b2.size() * sizeof(float));

        const float* d0 = dphi_b2.data();
        const float* d1 = dphi_b2.data() + half_sz;
        for (int t = prompt_len; t < T; ++t) {
            for (int m = 0; m < C_mel; ++m) {
                const size_t idx = static_cast<size_t>(t) * C_mel + m;
                const float cfg_v = (1.0f + cfg_rate) * d0[idx] - cfg_rate * d1[idx];
                x_cur[idx] += dt * cfg_v;
            }
        }
    }

    // Transpose generated slice [gen_len, 80] (C_mel fastest) -> [gen_len, 80] with gen_len fastest for BigVGAN ([L, 80])!
    std::vector<float> mel_gen(static_cast<size_t>(gen_len) * C_mel);
    for (int t = 0; t < gen_len; ++t) {
        for (int m = 0; m < C_mel; ++m) {
            mel_gen[static_cast<size_t>(m) * gen_len + t] = x_cur[static_cast<size_t>(prompt_len + t) * C_mel + m];
        }
    }
    return mel_gen;
}

} // namespace indextts
