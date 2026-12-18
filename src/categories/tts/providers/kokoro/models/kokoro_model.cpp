#include "providers/kokoro/models/kokoro_model.h"

#include "ggml-alloc.h"
#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"
#include "ops/ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>

namespace kokoro {
namespace {

constexpr double kPi = 3.14159265358979323846;

bool read_gguf_u32(const gguf_context* ctx, const char* key, int& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_UINT32) { out = static_cast<int>(gguf_get_val_u32(ctx, idx)); return true; }
    if (t == GGUF_TYPE_INT32) { out = gguf_get_val_i32(ctx, idx); return true; }
    return false;
}

bool read_gguf_str(const gguf_context* ctx, const char* key, std::string& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_STRING) return false;
    out = gguf_get_val_str(ctx, idx);
    return true;
}

void dump_f32(const std::string& dir, const std::string& name, const float* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(std::filesystem::u8path(dir));
    std::ofstream f(std::filesystem::u8path(dir) / name, std::ios::binary);
    if (f) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

void dump_i32(const std::string& dir, const std::string& name, const int32_t* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(std::filesystem::u8path(dir));
    std::ofstream f(std::filesystem::u8path(dir) / name, std::ios::binary);
    if (f) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(int32_t)));
}

std::vector<float> hann_periodic_20() {
    std::vector<float> w(20);
    for (int n = 0; n < 20; ++n) {
        w[n] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * n / 20.0)));
    }
    return w;
}

int reflect_index(int idx, int n) {
    if (n <= 1) return 0;
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * (n - 1) - idx;
    }
    return idx;
}

void read_param_f32(const nn::Parameter& p, std::vector<float>& out) {
    ggml_tensor* t = p.tensor();
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    out.resize(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n);
        ggml_backend_tensor_get(t, tmp.data(), 0, n * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(tmp.data(), out.data(), static_cast<int64_t>(n));
    } else if (t->type == GGML_TYPE_Q8_0) {
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        const auto* traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
        if (traits && traits->to_float) {
            traits->to_float(raw.data(), out.data(), static_cast<int64_t>(n));
        }
    }
}

} // namespace

KokoroBiLSTM::KokoroBiLSTM() {
    w_ih_f.set_sensitivity(nn::Parameter::Sensitivity::high);
    w_hh_f.set_sensitivity(nn::Parameter::Sensitivity::high);
    w_ih_r.set_sensitivity(nn::Parameter::Sensitivity::high);
    w_hh_r.set_sensitivity(nn::Parameter::Sensitivity::high);
}

ggml_tensor* KokoroBiLSTM::forward(nn::Context& context, ggml_tensor* x, ggml_backend_t backend) {
    ggml_context* ctx = context.native_handle();
    auto ensure_f32 = [&](ggml_tensor* t) -> ggml_tensor* {
        if (!t) return nullptr;
        if (t->type != GGML_TYPE_F32) {
            t = ggml_cast(ctx, t, GGML_TYPE_F32);
        }
        if (!ggml_is_contiguous(t)) {
            t = ggml_cont(ctx, t);
        }
        return t;
    };
    ggml_tensor* xf = ensure_f32(x);
    ggml_tensor* fw = ggml_ops_lstm(
        ctx, xf,
        ensure_f32(w_ih_f.tensor()), ensure_f32(w_hh_f.tensor()),
        ensure_f32(b_ih_f.tensor()), ensure_f32(b_hh_f.tensor()),
        nullptr, nullptr, false, backend);
    ggml_tensor* bw = ggml_ops_lstm(
        ctx, xf,
        ensure_f32(w_ih_r.tensor()), ensure_f32(w_hh_r.tensor()),
        ensure_f32(b_ih_r.tensor()), ensure_f32(b_hh_r.tensor()),
        nullptr, nullptr, true, backend);
    if (!fw || !bw) {
        throw std::runtime_error("KokoroBiLSTM: ggml_ops_lstm returned null");
    }
    return ggml_concat(ctx, fw, bw, 0);
}

void KokoroAlbert::configure(int layers, int hidden, int heads, float eps) {
    num_layers = layers;
    hidden_size = hidden;
    num_heads = heads;
    eln.eps = eps;
    att_ln.eps = eps;
    full_ln.eps = eps;

    we.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    pe.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    te.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    eproj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

ggml_tensor* KokoroAlbert::forward(
    nn::Context& context, ggml_tensor* input_ids, int64_t seq_len, ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();

    std::vector<int32_t> pos_vals(static_cast<size_t>(seq_len));
    std::iota(pos_vals.begin(), pos_vals.end(), 0);
    ggml_tensor* pos_ids = context.constant<int32_t>("albert.pos", {seq_len}, nn::data::copy(pos_vals));
    std::vector<int32_t> type_vals(static_cast<size_t>(seq_len), 0);
    ggml_tensor* type_ids = context.constant<int32_t>("albert.tok_type", {seq_len}, nn::data::copy(type_vals));

    ggml_tensor* h = we.forward(context, input_ids);
    h = ggml_add(ctx, h, pe.forward(context, pos_ids));
    h = ggml_add(ctx, h, te.forward(context, type_ids));
    h = eln.forward(context, h);
    h = eproj.forward(context, h); // [768, T]

    const int head_dim = hidden_size / num_heads; // 64
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    for (int l = 0; l < num_layers; ++l) {
        ggml_tensor* Q = q.forward(context, h);
        ggml_tensor* K = k.forward(context, h);
        ggml_tensor* V = v.forward(context, h);

        Q = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, Q, head_dim, num_heads, seq_len), 0, 2, 1, 3));
        K = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, K, head_dim, num_heads, seq_len), 0, 2, 1, 3));
        V = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, V, head_dim, num_heads, seq_len), 0, 2, 1, 3));

        // Bidirectional self-attention (mask == nullptr)
        ggml_tensor* att = ggml_ops_attention(ctx, Q, K, V, nullptr, nullptr, scale, -1, backend);
        att = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, att, 0, 2, 1, 3)), hidden_size, seq_len);
        att = dense.forward(context, att);
        h = att_ln.forward(context, ggml_add(ctx, att, h));

        ggml_tensor* ff = ffn_out.forward(context, ggml_gelu(ctx, ffn.forward(context, h)));
        h = full_ln.forward(context, ggml_add(ctx, ff, h));
    }
    return h; // [768, T]
}

void KokoroTextEncoder::configure(int kernel_size) {
    emb.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    const int pad = (kernel_size - 1) / 2;
    c0.stride = 1; c0.padding = pad; c0.dilation = 1; c0.groups = 1;
    c1.stride = 1; c1.padding = pad; c1.dilation = 1; c1.groups = 1;
    c2.stride = 1; c2.padding = pad; c2.dilation = 1; c2.groups = 1;
    n0.eps = 1e-5f;
    n1.eps = 1e-5f;
    n2.eps = 1e-5f;
}

ggml_tensor* KokoroTextEncoder::forward(
    nn::Context& context, ggml_tensor* input_ids, ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    // emb.forward -> [512, T]; switch to LCN [T, 512] for Conv1d
    ggml_tensor* x = ggml_cont(ctx, ggml_transpose(ctx, emb.forward(context, input_ids)));

    auto run_block = [&](nn::Conv1d& conv, nn::LayerNorm& norm, ggml_tensor* in_lcn) {
        ggml_tensor* h = conv.forward_lcn(context, in_lcn); // [T, 512]
        // Channel-wise LayerNorm expects normalized axis in ne[0]
        h = ggml_cont(ctx, ggml_transpose(ctx, h));         // [512, T]
        h = norm.forward(context, h);
        h = ggml_leaky_relu(ctx, h, 0.2f, false);
        return ggml_cont(ctx, ggml_transpose(ctx, h));      // [T, 512]
    };

    x = run_block(c0, n0, x);
    x = run_block(c1, n1, x);
    x = run_block(c2, n2, x);

    // BiLSTM expects [512, T]
    x = ggml_cont(ctx, ggml_transpose(ctx, x));
    return lstm.forward(context, x, backend); // [512, T]
}

ggml_tensor* KokoroAdaLayerNorm::forward(nn::Context& context, ggml_tensor* x, ggml_tensor* style) {
    ggml_context* ctx = context.native_handle();
    const int64_t C = x->ne[0];
    ggml_tensor* h = fc.forward(context, ggml_reshape_2d(ctx, style, style->ne[0], 1)); // [2*C, 1]
    const size_t eb = ggml_element_size(h);
    ggml_tensor* gamma = ggml_reshape_1d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, h, C, 1, h->nb[1], 0)), C);
    ggml_tensor* beta = ggml_reshape_1d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, h, C, 1, h->nb[1], static_cast<size_t>(C) * eb)), C);

    ggml_tensor* ones = context.constant<float>(
        "adain.one", {C}, nn::data::copy(std::vector<float>(static_cast<size_t>(C), 1.0f)));
    ggml_tensor* scale = ggml_add(ctx, gamma, ones);
    ggml_tensor* normed = ggml_norm(ctx, x, eps); // along ne[0] == C
    ggml_tensor* scaled = ggml_mul(ctx, normed, ggml_reshape_2d(ctx, scale, C, 1));
    return ggml_add(ctx, scaled, ggml_reshape_2d(ctx, beta, C, 1));
}

ggml_tensor* KokoroAdaIN1d::forward(
    nn::Context& context, ggml_tensor* x, ggml_tensor* style, ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    const int64_t C = x->ne[1];
    ggml_tensor* h = fc.forward(context, ggml_reshape_2d(ctx, style, style->ne[0], 1)); // [2*C, 1]
    const size_t eb = ggml_element_size(h);
    ggml_tensor* gamma = ggml_reshape_1d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, h, C, 1, h->nb[1], 0)), C);
    ggml_tensor* beta = ggml_reshape_1d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, h, C, 1, h->nb[1], static_cast<size_t>(C) * eb)), C);
    ggml_tensor* ones = context.constant<float>(
        "adain1d.ones", {C}, nn::data::copy(std::vector<float>(static_cast<size_t>(C), 1.0f)));
    ggml_tensor* scale = ggml_add(ctx, gamma, ones);
    return ggml_ops_instance_norm(ctx, x, scale, beta, eps, backend);
}

ggml_tensor* KokoroDurationEncoder::forward(
    nn::Context& context, ggml_tensor* d_en, ggml_tensor* style, ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    const int64_t T = d_en->ne[1];
    const int64_t S = style->ne[0]; // 128
    ggml_tensor* s_broad = ggml_repeat_4d(ctx, ggml_reshape_2d(ctx, style, S, 1), S, T, 1, 1);

    ggml_tensor* x = ggml_concat(ctx, d_en, s_broad, 0); // [640, T]
    x = l0.forward(context, x, backend);                 // [512, T]
    x = n0.forward(context, x, style);                   // [512, T]
    x = ggml_concat(ctx, x, s_broad, 0);                 // [640, T]

    x = l1.forward(context, x, backend);
    x = n1.forward(context, x, style);
    x = ggml_concat(ctx, x, s_broad, 0);

    x = l2.forward(context, x, backend);
    x = n2.forward(context, x, style);
    return ggml_concat(ctx, x, s_broad, 0);              // [640, T]
}

void KokoroAdainResBlk1d::configure(int in_c, int out_c, bool do_upsample) {
    dim_in = in_c;
    dim_out = out_c;
    upsample = do_upsample;

    conv1.stride = 1; conv1.padding = 1; conv1.dilation = 1; conv1.groups = 1;
    conv2.stride = 1; conv2.padding = 1; conv2.dilation = 1; conv2.groups = 1;

    if (in_c != out_c) {
        conv1x1 = &submodule<nn::Conv1d>("c1x1");
        conv1x1->stride = 1; conv1x1->padding = 0; conv1x1->dilation = 1; conv1x1->groups = 1;
    } else {
        conv1x1 = nullptr;
    }
    if (upsample) {
        pool = &submodule<nn::ConvTranspose1d>("pool");
        pool->stride = 2; pool->padding = 1; pool->dilation = 1; pool->groups = in_c;
        pool->weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    } else {
        pool = nullptr;
    }
}

ggml_tensor* KokoroAdainResBlk1d::forward(
    nn::Context& context, ggml_tensor* x, ggml_tensor* style, ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    const int64_t L = x->ne[0];

    // Residual branch
    ggml_tensor* r = norm1.forward(context, x, style, backend);
    r = ggml_leaky_relu(ctx, r, 0.2f, false);
    if (upsample && pool) {
        // PyTorch ConvTranspose1d(stride=2, padding=1, output_padding=1, groups=C) ==
        // right-pad 1 zero, run ConvTranspose1d(stride=2, padding=1, groups=C) -> 2*L+1, take first 2*L!
        ggml_ops_ext::ops_pad_nd_config pcfg;
        pcfg.spatial_dims = 1;
        pcfg.input_size[0] = static_cast<int32_t>(L);
        pcfg.padding_before[0] = 0;
        pcfg.padding_after[0] = 1;
        pcfg.mode = ggml_ops_ext::ops_pad_mode::constant;
        pcfg.value = 0.0f;
        r = nn::functional::pad1d(ctx, r, pcfg, backend);
        r = pool->forward_lcn(context, r); // [2*L + 1, dim_in]
        r = ggml_cont(ctx, ggml_view_2d(ctx, r, 2 * L, dim_in, r->nb[1], 0));
    }
    r = conv1.forward_lcn(context, r);
    r = norm2.forward(context, r, style, backend);
    r = ggml_leaky_relu(ctx, r, 0.2f, false);
    r = conv2.forward_lcn(context, r);

    // Shortcut branch
    ggml_tensor* sc = x;
    if (upsample) {
        ggml_ops_ext::ops_resize_nd_config rcfg;
        rcfg.spatial_dims = 1;
        rcfg.input_size[0] = static_cast<int32_t>(L);
        rcfg.output_size[0] = static_cast<int32_t>(2 * L);
        rcfg.mode = ggml_ops_ext::ops_resize_mode::nearest;
        sc = nn::functional::resize1d(ctx, sc, rcfg, backend);
    }
    if (conv1x1) {
        sc = conv1x1->forward_lcn(context, sc);
    }

    return ggml_scale(ctx, ggml_add(ctx, r, sc), 0.7071067811865475f); // 1 / sqrt(2)
}

void KokoroProsodyPredictor::configure(int hidden_dim) {
    const int half = hidden_dim / 2;
    dproj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

    f0_0.configure(hidden_dim, hidden_dim, false);
    f0_1.configure(hidden_dim, half, true);
    f0_2.configure(half, half, false);

    n_0.configure(hidden_dim, hidden_dim, false);
    n_1.configure(hidden_dim, half, true);
    n_2.configure(half, half, false);

    f0_proj.stride = 1; f0_proj.padding = 0; f0_proj.dilation = 1; f0_proj.groups = 1;
    f0_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    n_proj.stride = 1; n_proj.padding = 0; n_proj.dilation = 1; n_proj.groups = 1;
    n_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

void KokoroProsodyPredictor::forward_f0n(
    nn::Context& context,
    ggml_tensor* en,
    ggml_tensor* style,
    ggml_tensor*& out_f0,
    ggml_tensor*& out_n,
    ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* x = shared.forward(context, en, backend); // [512, F]
    ggml_tensor* x_lcn = ggml_cont(ctx, ggml_transpose(ctx, x)); // [F, 512]

    ggml_tensor* f0 = f0_0.forward(context, x_lcn, style, backend);
    f0 = f0_1.forward(context, f0, style, backend);
    f0 = f0_2.forward(context, f0, style, backend);
    out_f0 = f0_proj.forward_lcn(context, f0); // [2*F, 1]

    ggml_tensor* n = n_0.forward(context, x_lcn, style, backend);
    n = n_1.forward(context, n, style, backend);
    n = n_2.forward(context, n, style, backend);
    out_n = n_proj.forward_lcn(context, n); // [2*F, 1]
}

void KokoroAdaINResBlock1::configure(int kernel_size, const int dilations[3], bool high_sens_conv) {
    c1.clear();
    c2.clear();
    n1.clear();
    n2.clear();
    a1.append(nn::Parameter::required(std::nullopt, nn::Parameter::Usage::generic)).set_sensitivity(nn::Parameter::Sensitivity::high);
    a1.append(nn::Parameter::required(std::nullopt, nn::Parameter::Usage::generic)).set_sensitivity(nn::Parameter::Sensitivity::high);
    a1.append(nn::Parameter::required(std::nullopt, nn::Parameter::Usage::generic)).set_sensitivity(nn::Parameter::Sensitivity::high);
    a2.append(nn::Parameter::required(std::nullopt, nn::Parameter::Usage::generic)).set_sensitivity(nn::Parameter::Sensitivity::high);
    a2.append(nn::Parameter::required(std::nullopt, nn::Parameter::Usage::generic)).set_sensitivity(nn::Parameter::Sensitivity::high);
    a2.append(nn::Parameter::required(std::nullopt, nn::Parameter::Usage::generic)).set_sensitivity(nn::Parameter::Sensitivity::high);

    for (int i = 0; i < 3; ++i) {
        auto& cv1 = c1.emplace_back();
        cv1.stride = 1;
        cv1.dilation = dilations[i];
        cv1.padding = (kernel_size * dilations[i] - dilations[i]) / 2;
        cv1.groups = 1;
        if (high_sens_conv) cv1.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

        auto& cv2 = c2.emplace_back();
        cv2.stride = 1;
        cv2.dilation = 1;
        cv2.padding = (kernel_size - 1) / 2;
        cv2.groups = 1;
        if (high_sens_conv) cv2.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

        n1.emplace_back();
        n2.emplace_back();
    }
}

ggml_tensor* KokoroAdaINResBlock1::forward(
    nn::Context& context, ggml_tensor* x, ggml_tensor* style, ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    for (int i = 0; i < 3; ++i) {
        ggml_tensor* xt = n1[i].forward(context, x, style, backend);
        ggml_tensor* alpha1 = a1[i].tensor();
        xt = ggml_ops_snake_beta(ctx, xt, alpha1, alpha1, backend);
        xt = c1[i].forward_lcn(context, xt);

        xt = n2[i].forward(context, xt, style, backend);
        ggml_tensor* alpha2 = a2[i].tensor();
        xt = ggml_ops_snake_beta(ctx, xt, alpha2, alpha2, backend);
        xt = c2[i].forward_lcn(context, xt);
        x = ggml_add(ctx, xt, x);
    }
    return x;
}

void KokoroGenerator::configure(const KokoroConfig& cfg) {
    src_lin.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    ups.clear();
    nc.clear();
    nr.clear();
    rb.clear();

    const int num_ups = 2;
    const int dils[3] = {1, 3, 5};
    for (int i = 0; i < num_ups; ++i) {
        auto& up = ups.emplace_back();
        up.stride = cfg.upsample_rates[i];
        up.padding = (cfg.upsample_kernels[i] - cfg.upsample_rates[i]) / 2;
        up.dilation = 1;
        up.groups = 1;
        if (i == 1) up.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

        for (int j = 0; j < 3; ++j) {
            auto& block = rb.emplace_back();
            block.configure(cfg.resblock_kernels[j], cfg.resblock_dilations[j], i == 1);
        }

        auto& noise_c = nc.emplace_back();
        if (i + 1 < num_ups) {
            const int stride_f0 = cfg.upsample_rates[i + 1]; // 6
            noise_c.stride = stride_f0;
            noise_c.padding = (stride_f0 + 1) / 2;
        } else {
            noise_c.stride = 1;
            noise_c.padding = 0;
        }
        noise_c.dilation = 1;
        noise_c.groups = 1;

        auto& noise_r = nr.emplace_back();
        noise_r.configure(i == 0 ? 7 : 11, dils, i == 1);
    }

    cpost.stride = 1; cpost.padding = 3; cpost.dilation = 1; cpost.groups = 1;
    cpost.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

ggml_tensor* KokoroGenerator::forward(
    nn::Context& context,
    ggml_tensor* x,
    ggml_tensor* har,
    ggml_tensor* style,
    ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    for (int i = 0; i < 2; ++i) {
        x = ggml_leaky_relu(ctx, x, 0.1f, false);
        ggml_tensor* xs_src = nc[i].forward_lcn(context, har);
        xs_src = nr[i].forward(context, xs_src, style, backend);

        x = ups[i].forward_lcn(context, x);
        if (i == 1) {
            // ReflectionPad1d((1, 0)) matches istftnet.py:312
            ggml_ops_ext::ops_pad_nd_config pcfg;
            pcfg.spatial_dims = 1;
            pcfg.input_size[0] = static_cast<int32_t>(x->ne[0]);
            pcfg.padding_before[0] = 1;
            pcfg.padding_after[0] = 0;
            pcfg.mode = ggml_ops_ext::ops_pad_mode::reflect;
            x = nn::functional::pad1d(ctx, x, pcfg, backend);
        }
        x = ggml_add(ctx, x, xs_src);

        ggml_tensor* sum = rb[i * 3].forward(context, x, style, backend);
        sum = ggml_add(ctx, sum, rb[i * 3 + 1].forward(context, x, style, backend));
        sum = ggml_add(ctx, sum, rb[i * 3 + 2].forward(context, x, style, backend));
        x = ggml_scale(ctx, sum, 1.0f / 3.0f);
    }

    // Note: PyTorch Generator.forward uses F.leaky_relu(x) (default negative_slope = 0.01) before conv_post!
    x = ggml_leaky_relu(ctx, x, 0.01f, false);
    return cpost.forward_lcn(context, x); // [120*F + 1, 22]
}

void KokoroDecoder::configure(const KokoroConfig& cfg) {
    f0c.stride = 2; f0c.padding = 1; f0c.dilation = 1; f0c.groups = 1;
    f0c.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    nc.stride = 2; nc.padding = 1; nc.dilation = 1; nc.groups = 1;
    nc.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    asr.stride = 1; asr.padding = 0; asr.dilation = 1; asr.groups = 1;

    enc.configure(cfg.hidden_dim + 2, 1024, false);
    d0.configure(1024 + 2 + 64, 1024, false);
    d1.configure(1024 + 2 + 64, 1024, false);
    d2.configure(1024 + 2 + 64, 1024, false);
    d3.configure(1024 + 2 + 64, 512, true);
    gen.configure(cfg);
}

ggml_tensor* KokoroDecoder::forward_features(
    nn::Context& context,
    ggml_tensor* asr_lcn,
    ggml_tensor* f0_2f,
    ggml_tensor* n_2f,
    ggml_tensor* style,
    ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* F0 = f0c.forward_lcn(context, f0_2f); // [F, 1]
    ggml_tensor* N = nc.forward_lcn(context, n_2f);    // [F, 1]

    ggml_tensor* x = ggml_concat(ctx, ggml_concat(ctx, asr_lcn, F0, 1), N, 1); // [F, 514]
    x = enc.forward(context, x, style, backend); // [F, 1024]

    ggml_tensor* asr_res = asr.forward_lcn(context, asr_lcn); // [F, 64]
    auto cat_skip = [&](ggml_tensor* cur) {
        ggml_tensor* t = ggml_concat(ctx, cur, asr_res, 1);
        t = ggml_concat(ctx, t, F0, 1);
        return ggml_concat(ctx, t, N, 1); // [F, 1090]
    };

    x = d0.forward(context, cat_skip(x), style, backend);
    x = d1.forward(context, cat_skip(x), style, backend);
    x = d2.forward(context, cat_skip(x), style, backend);
    x = d3.forward(context, cat_skip(x), style, backend); // upsample -> [2*F, 512]
    return x;
}

bool KokoroVoiceBank::load(const std::string& voices_gguf_path, std::string& error) {
    voices_.clear();
    default_voice_.clear();
    try {
        nn::io::GGUFSource source(voices_gguf_path);
        const gguf_context* gctx = source.metadata_context();
        if (gctx) {
            read_gguf_str(gctx, "kokoro.default_voice", default_voice_);
        }
        for (size_t i = 0; i < source.size(); ++i) {
            const auto& info = source.info(i);
            size_t n_elems = info.storage_shape.empty() ? 0 : 1;
            for (int64_t dim : info.storage_shape) n_elems *= static_cast<size_t>(dim);
            if (n_elems == 0 || n_elems % 256 != 0) continue;
            std::vector<float> buf(n_elems);
            if (info.storage_type == GGML_TYPE_F32) {
                if (!source.read(i, 0, buf.data(), n_elems * sizeof(float))) continue;
            } else if (info.storage_type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> tmp(n_elems);
                if (!source.read(i, 0, tmp.data(), n_elems * sizeof(ggml_fp16_t))) continue;
                ggml_fp16_to_fp32_row(tmp.data(), buf.data(), static_cast<int64_t>(n_elems));
            } else {
                continue;
            }
            if (default_voice_.empty()) default_voice_ = info.name;
            voices_.emplace(info.name, std::move(buf));
        }
        if (voices_.empty()) {
            error = "no voices found in GGUF: " + voices_gguf_path;
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        error = std::string("failed to load Kokoro voice bank: ") + e.what();
        return false;
    }
}

std::vector<std::string> KokoroVoiceBank::speaker_names() const {
    std::vector<std::string> names;
    names.reserve(voices_.size());
    for (const auto& [k, _] : voices_) names.push_back(k);
    std::sort(names.begin(), names.end());
    return names;
}

bool KokoroVoiceBank::resolve_style(
    const std::string& speaker_spec, int phoneme_count, std::vector<float>& out_256
) const {
    if (voices_.empty()) return false;
    out_256.assign(256, 0.0f);

    std::vector<std::string> requested;
    std::stringstream ss(speaker_spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = 0;
        while (a < item.size() && std::isspace(static_cast<unsigned char>(item[a]))) ++a;
        size_t b = item.size();
        while (b > a && std::isspace(static_cast<unsigned char>(item[b - 1]))) --b;
        const std::string clean = item.substr(a, b - a);
        if (!clean.empty()) requested.push_back(clean);
    }
    if (requested.empty() && !default_voice_.empty()) requested.push_back(default_voice_);

    const int row = std::clamp(phoneme_count - 1, 0, 509);
    int matched = 0;
    for (const auto& name : requested) {
        auto it = voices_.find(name);
        if (it == voices_.end()) {
            std::cerr << "[Kokoro] Unknown speaker '" << name << "', falling back to '" << default_voice_ << "'\n";
            it = voices_.find(default_voice_);
            if (it == voices_.end()) continue;
        }
        const int max_rows = static_cast<int>(it->second.size() / 256);
        const int r = std::min(row, max_rows - 1);
        const float* src = it->second.data() + static_cast<size_t>(r) * 256;
        for (int k = 0; k < 256; ++k) out_256[k] += src[k];
        ++matched;
    }
    if (matched == 0) return false;
    if (matched > 1) {
        const float inv = 1.0f / static_cast<float>(matched);
        for (float& v : out_256) v *= inv;
    }
    return true;
}

KokoroModel::KokoroModel() {
    configure(config);
}

KokoroModel::KokoroModel(const KokoroConfig& cfg) {
    configure(cfg);
}

void KokoroModel::configure(const KokoroConfig& cfg) {
    config = cfg;
    clear_submodules();

    bert = &submodule<KokoroAlbert>("bert");
    bert->configure(cfg.albert_num_layers, cfg.albert_hidden, cfg.albert_heads, cfg.albert_ln_eps);

    bert_enc = &submodule<nn::Linear>("bert_enc");
    te = &submodule<KokoroTextEncoder>("te");
    te->configure(cfg.text_encoder_kernel_size);

    pred = &submodule<KokoroProsodyPredictor>("pred");
    pred->configure(cfg.hidden_dim);

    dec = &submodule<KokoroDecoder>("dec");
    dec->configure(cfg);
}

bool KokoroModel::load(const std::string& gguf_path, ggml_backend_t target_backend) {
    if (!target_backend) return false;
    loaded_ = false;
    vocab_.clear();
    default_speaker_.clear();
    src_lin_ready_ = false;
    weights_.reset();

    try {
        nn::io::GGUFSource source(gguf_path);
        const gguf_context* gctx = source.metadata_context();
        KokoroConfig cfg = config;
        if (gctx) {
            read_gguf_u32(gctx, "kokoro.sample_rate", cfg.sample_rate);
            read_gguf_u32(gctx, "kokoro.hidden_dim", cfg.hidden_dim);
            read_gguf_u32(gctx, "kokoro.style_dim", cfg.style_dim);
            read_gguf_u32(gctx, "kokoro.n_layer", cfg.n_layer);
            read_gguf_u32(gctx, "kokoro.n_token", cfg.n_token);
            read_gguf_u32(gctx, "kokoro.max_dur", cfg.max_dur);
            read_gguf_u32(gctx, "kokoro.text_encoder_kernel_size", cfg.text_encoder_kernel_size);
            read_gguf_u32(gctx, "kokoro.albert_hidden", cfg.albert_hidden);
            read_gguf_u32(gctx, "kokoro.albert_heads", cfg.albert_heads);
            read_gguf_u32(gctx, "kokoro.albert_num_layers", cfg.albert_num_layers);
            read_gguf_str(gctx, "kokoro.default_speaker", default_speaker_);

            const int64_t tok_idx = gguf_find_key(gctx, "kokoro.vocab_tokens");
            const int64_t id_idx = gguf_find_key(gctx, "kokoro.vocab_ids");
            if (tok_idx >= 0 && id_idx >= 0 &&
                gguf_get_kv_type(gctx, tok_idx) == GGUF_TYPE_ARRAY &&
                gguf_get_kv_type(gctx, id_idx) == GGUF_TYPE_ARRAY) {
                const size_t n = std::min(gguf_get_arr_n(gctx, tok_idx), gguf_get_arr_n(gctx, id_idx));
                const gguf_type id_t = gguf_get_arr_type(gctx, id_idx);
                const void* id_data = gguf_get_arr_data(gctx, id_idx);
                for (size_t i = 0; i < n; ++i) {
                    const char* s = gguf_get_arr_str(gctx, tok_idx, i);
                    int32_t id = 0;
                    if (id_t == GGUF_TYPE_INT32) id = static_cast<const int32_t*>(id_data)[i];
                    else if (id_t == GGUF_TYPE_UINT32) id = static_cast<int32_t>(static_cast<const uint32_t*>(id_data)[i]);
                    if (s) vocab_.emplace(s, id);
                }
            }
        }
        configure(cfg);

        auto loaded = nn::io::load_into(*this, source, target_backend);
        if (!loaded) {
            std::cerr << "[Kokoro] load_into failed: " << loaded.error << "\n";
            return false;
        }
        this->to(target_backend);
        weights_ = std::move(loaded.state);
        backend_ = target_backend;

        // Cache tiny SourceModuleHnNSF.l_linear [1, 9] + [1] on host
        read_param_f32(dec->gen.src_lin.weight, src_lin_w_);
        std::vector<float> bvec;
        if (dec->gen.src_lin.bias.is_bound()) {
            read_param_f32(dec->gen.src_lin.bias, bvec);
        }
        src_lin_b_ = bvec.empty() ? 0.0f : bvec[0];
        src_lin_ready_ = (src_lin_w_.size() == 9);
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[Kokoro] load error: " << e.what() << "\n";
        return false;
    }
}

void KokoroModel::build_harmonic_stft_input(
    const float* f0_2f,
    int F,
    std::mt19937_64& rng,
    bool deterministic_zero_noise,
    std::vector<float>& out_har_lcn
) const {
    // 1. SineGen + SourceModuleHnNSF (istftnet.py:123-255, sr=24000, upsample_scale=300, harmonic_num=8, sine_amp=0.1, voiced_thresh=10)
    const int L2 = 2 * F;
    const int upsample_scale = 300;
    const int N = L2 * upsample_scale; // 600 * F samples @ 24 kHz
    const int harmonics = 9;
    const float sr = 24000.0f;
    const float sine_amp = 0.1f;

    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    const float noise_std = 0.003f;
    float rand_ini[9]{};
    for (int h = 1; h < harmonics; ++h) {
        rand_ini[h] = deterministic_zero_noise ? 0.0f : u01(rng);
    }

    // Nearest-neighbor upsample F0 -> [N]
    std::vector<float> f0_up(static_cast<size_t>(N));
    for (int i = 0; i < L2; ++i) {
        const float v = f0_2f[i];
        std::fill_n(f0_up.data() + static_cast<size_t>(i) * upsample_scale, upsample_scale, v);
    }

    // Coarsened rad_values[L2, 9] matching SineGen._f02sine non-pulse mode:
    // PyTorch F.interpolate(..., scale_factor=1/300, mode='linear') samples at x_j = 300*j + 149.5
    // (within constant block j).
    std::vector<double> rad_down(static_cast<size_t>(L2) * harmonics, 0.0);

    // At index n = 0: rad0 has + rand_ini[h], at n >= 1: rad = fmod((f0_up[n] * (h+1)) / sr, 1.0).
    // With F.interpolate(..., scale_factor=1/300, mode='linear', align_corners=False):
    // For out index j in 0..L2-1: in_pos = (j + 0.5) * 300.0 - 0.5 = 300*j + 149.5 -> midpoint between index 300*j+149 and 300*j+150 (both >= 1 in block j!).
    for (int j = 0; j < L2; ++j) {
        const float f0 = f0_2f[j];
        for (int h = 0; h < harmonics; ++h) {
            const double val = std::fmod(static_cast<double>(f0) * (h + 1) / sr, 1.0);
            rad_down[static_cast<size_t>(j) * harmonics + h] = (val < 0.0) ? (val + 1.0) : val;
        }
    }

    // phase_down = cumsum(rad_down, dim=t) * 2*pi * 300 -> then linear upsample back *300 -> N
    std::vector<double> phase_down(static_cast<size_t>(L2) * harmonics, 0.0);
    for (int h = 0; h < harmonics; ++h) {
        double acc = 0.0;
        for (int j = 0; j < L2; ++j) {
            acc += rad_down[static_cast<size_t>(j) * harmonics + h];
            phase_down[static_cast<size_t>(j) * harmonics + h] = acc * (2.0 * kPi) * static_cast<double>(upsample_scale);
        }
    }

    std::vector<float> har_source(static_cast<size_t>(N), 0.0f);
    for (int n = 0; n < N; ++n) {
        // align_corners=False linear upsampling from L2 -> N
        const double src_pos = (static_cast<double>(n) + 0.5) / static_cast<double>(upsample_scale) - 0.5;
        const int idx0 = std::clamp(static_cast<int>(std::floor(src_pos)), 0, L2 - 1);
        const int idx1 = std::min(idx0 + 1, L2 - 1);
        const double w1 = std::max(0.0, src_pos - static_cast<double>(idx0));
        const double w0 = 1.0 - w1;
        const float uv = (f0_up[n] > 10.0f) ? 1.0f : 0.0f;
        const float noise_amp = uv * noise_std + (1.0f - uv) * (sine_amp / 3.0f);

        double lin = src_lin_b_;
        for (int h = 0; h < harmonics; ++h) {
            const double ph = w0 * phase_down[static_cast<size_t>(idx0) * harmonics + h] +
                              w1 * phase_down[static_cast<size_t>(idx1) * harmonics + h];
            float sw = static_cast<float>(std::sin(ph)) * sine_amp * uv;
            if (!deterministic_zero_noise) {
                sw += noise_amp * n01(rng);
            }
            lin += static_cast<double>(sw) * static_cast<double>(src_lin_w_[h]);
        }
        har_source[n] = std::tanh(static_cast<float>(lin));
    }

    // 2. Exact TorchSTFT.transform(n_fft=20, hop=5, win=20, hann_periodic, center=True, reflect) -> [T_stft, 22] LCN
    const auto win = hann_periodic_20();
    const int n_fft = 20;
    const int hop = 5;
    const int pad = n_fft / 2; // 10
    const int T_stft = N / hop + 1; // 120 * F + 1
    const int n_freqs = n_fft / 2 + 1; // 11

    out_har_lcn.resize(static_cast<size_t>(T_stft) * 22);
    for (int t = 0; t < T_stft; ++t) {
        const int base = t * hop - pad;
        float xw[20];
        for (int n = 0; n < 20; ++n) {
            xw[n] = har_source[reflect_index(base + n, N)] * win[n];
        }
        for (int k = 0; k < n_freqs; ++k) {
            double re = 0.0, im = 0.0;
            const double angle_step = 2.0 * kPi * k / 20.0;
            for (int n = 0; n < 20; ++n) {
                const double th = angle_step * n;
                re += static_cast<double>(xw[n]) * std::cos(th);
                im -= static_cast<double>(xw[n]) * std::sin(th);
            }
            const float mag = static_cast<float>(std::hypot(re, im));
            const float phs = static_cast<float>(std::atan2(im, re));
            out_har_lcn[static_cast<size_t>(t) + static_cast<size_t>(k) * T_stft] = mag;
            out_har_lcn[static_cast<size_t>(t) + static_cast<size_t>(11 + k) * T_stft] = phs;
        }
    }
}

std::vector<float> KokoroModel::generator_istft_post(
    const float* gen_out_lcn,
    int T_stft
) const {
    const auto win = hann_periodic_20();
    const int n_fft = 20;
    const int hop = 5;
    const int pad = n_fft / 2; // 10
    const int raw_len = (T_stft - 1) * hop + n_fft;
    const int out_len = raw_len - 2 * pad; // 600 * F

    std::vector<double> audio_buf(static_cast<size_t>(raw_len), 0.0);
    std::vector<double> win_sq_buf(static_cast<size_t>(raw_len), 0.0);

    for (int t = 0; t < T_stft; ++t) {
        double spec[11], ph[11], Xr[20]{}, Xi[20]{};
        for (int k = 0; k < 11; ++k) {
            spec[k] = std::exp(static_cast<double>(gen_out_lcn[static_cast<size_t>(t) + static_cast<size_t>(k) * T_stft]));
            ph[k] = std::sin(static_cast<double>(gen_out_lcn[static_cast<size_t>(t) + static_cast<size_t>(11 + k) * T_stft]));
            Xr[k] = spec[k] * std::cos(ph[k]);
            Xi[k] = spec[k] * std::sin(ph[k]);
        }
        // Hermitian mirror for bins k=11..19 (n_fft = 20 -> X[20-k] = conj(X[k]))
        for (int k = 11; k < 20; ++k) {
            Xr[k] = Xr[20 - k];
            Xi[k] = -Xi[20 - k];
        }

        const int off = t * hop;
        for (int n = 0; n < 20; ++n) {
            double val = 0.0;
            const double angle_step = 2.0 * kPi * n / 20.0;
            for (int k = 0; k < 20; ++k) {
                const double th = angle_step * k;
                val += Xr[k] * std::cos(th) - Xi[k] * std::sin(th);
            }
            val /= 20.0;
            const double wn = static_cast<double>(win[n]);
            audio_buf[static_cast<size_t>(off + n)] += val * wn;
            win_sq_buf[static_cast<size_t>(off + n)] += wn * wn;
        }
    }

    std::vector<float> pcm(static_cast<size_t>(std::max(0, out_len)), 0.0f);
    for (int i = 0; i < out_len; ++i) {
        const double denom = win_sq_buf[static_cast<size_t>(i + pad)];
        if (denom > 1e-11) {
            pcm[static_cast<size_t>(i)] = static_cast<float>(audio_buf[static_cast<size_t>(i + pad)] / denom);
        }
    }
    return pcm;
}

std::vector<float> KokoroModel::synthesize_tokens(
    const std::vector<int32_t>& input_ids,
    const std::vector<float>& ref_s_256,
    float speed,
    ggml_backend_t target_backend,
    std::mt19937_64& rng,
    nn::Workspace* workspace,
    bool deterministic_zero_noise,
    const std::string& dump_dir
) {
    if (!loaded_ || !src_lin_ready_ || input_ids.size() < 2 || ref_s_256.size() < 256) return {};
    ggml_backend_t target = target_backend ? target_backend : backend_;
    const float safe_speed = std::max(0.25f, speed);
    const int T = static_cast<int>(input_ids.size());
    const int D = config.hidden_dim;     // 512
    const int S_dim = config.style_dim;  // 128

    try {
        nn::ComputePolicy policy = nn::ComputePolicy::for_backend(target);
        policy.activation_type = GGML_TYPE_F32;

        // =========================================================================
        // Graph 1: CustomAlbert + bert_encoder + TextEncoder + DurationPredictor -> t_en, d, dur_logits
        // =========================================================================
        std::vector<float> t_en_host(static_cast<size_t>(D) * T);
        std::vector<float> d_host(static_cast<size_t>(D + S_dim) * T);
        std::vector<float> dur_logits_host(static_cast<size_t>(config.max_dur) * T);

        {
            nn::Context ctx(16 * 1024 * 1024, target);
            ctx.set_compute_policy(policy);
            ggml_context* gctx = ctx.native_handle();

            ggml_tensor* ids_t = ctx.constant<int32_t>("k.ids", {T}, nn::data::copy(input_ids));
            ggml_tensor* s_pros_t = ctx.constant<float>("k.s_pros", {S_dim}, nn::data::copy(ref_s_256.data() + 128, 128));

            ggml_tensor* bert_dur = bert->forward(ctx, ids_t, T, target); // [768, T]
            ggml_tensor* d_en = bert_enc->forward(ctx, bert_dur);          // [512, T]
            ggml_tensor* d_t = pred->de.forward(ctx, d_en, s_pros_t, target); // [640, T]
            ggml_tensor* lstm_x = pred->lstm.forward(ctx, d_t, target);    // [512, T]
            ggml_tensor* dur_logits = pred->dproj.forward(ctx, lstm_x);    // [50, T]
            ggml_tensor* t_en_t = te->forward(ctx, ids_t, target);         // [512, T]

            // Pack outputs along feature dim 0: [t_en (512), d (640), dur_logits (50)] -> [1202, T]
            ggml_tensor* packed = ggml_concat(gctx, ggml_concat(gctx, t_en_t, d_t, 0), dur_logits, 0);
            ggml_cgraph* graph = ctx.build(packed, 8192);
            nn::Executor ex(target, workspace, policy);
            ex.prepare(ctx, graph);
            ctx.materialize();
            ex.compute(ctx, graph);
            ex.synchronize();

            const int row_elems = D + (D + S_dim) + config.max_dur; // 512 + 640 + 50 = 1202
            std::vector<float> buf(static_cast<size_t>(row_elems) * T);
            ggml_backend_tensor_get(packed, buf.data(), 0, buf.size() * sizeof(float));

            for (int t = 0; t < T; ++t) {
                const float* col = buf.data() + static_cast<size_t>(t) * row_elems;
                std::memcpy(t_en_host.data() + static_cast<size_t>(t) * D, col, D * sizeof(float));
                std::memcpy(d_host.data() + static_cast<size_t>(t) * (D + S_dim), col + D, (D + S_dim) * sizeof(float));
                std::memcpy(dur_logits_host.data() + static_cast<size_t>(t) * config.max_dur, col + D + D + S_dim, config.max_dur * sizeof(float));
            }
        }

        // Compute predicted durations and repeat-interleave alignment on host
        std::vector<int32_t> pred_dur(static_cast<size_t>(T), 1);
        int F = 0;
        for (int t = 0; t < T; ++t) {
            const float* dl = dur_logits_host.data() + static_cast<size_t>(t) * config.max_dur;
            double sum_sig = 0.0;
            for (int k = 0; k < config.max_dur; ++k) {
                sum_sig += 1.0 / (1.0 + std::exp(-static_cast<double>(dl[k])));
            }
            const int d = std::max(1, static_cast<int>(std::llround(sum_sig / static_cast<double>(safe_speed))));
            pred_dur[static_cast<size_t>(t)] = d;
            F += d;
        }
        if (F <= 0) return {};
        if (!dump_dir.empty()) {
            dump_i32(dump_dir, "pred_dur.i32", pred_dur.data(), pred_dur.size());
        }

        // Expand en [640, F] (col-major per frame f) & asr_lcn [F, 512] (time in inner ne[0]!)
        std::vector<float> en_host(static_cast<size_t>(D + S_dim) * F);
        std::vector<float> asr_lcn_host(static_cast<size_t>(F) * D);
        int f_cur = 0;
        for (int t = 0; t < T; ++t) {
            const float* d_col = d_host.data() + static_cast<size_t>(t) * (D + S_dim);
            const float* te_col = t_en_host.data() + static_cast<size_t>(t) * D;
            const int rep = pred_dur[static_cast<size_t>(t)];
            for (int r = 0; r < rep; ++r) {
                std::memcpy(en_host.data() + static_cast<size_t>(f_cur) * (D + S_dim), d_col, (D + S_dim) * sizeof(float));
                for (int c = 0; c < D; ++c) {
                    asr_lcn_host[static_cast<size_t>(c) * F + f_cur] = te_col[c];
                }
                ++f_cur;
            }
        }

        // =========================================================================
        // Graph 2: Prosody F0/N + Decoder Encode/Decode[0..3] -> f0_2f, dec_feat_lcn
        // =========================================================================
        std::vector<float> f0_2f(static_cast<size_t>(2) * F);
        std::vector<float> dec_feat_lcn(static_cast<size_t>(2) * F * D); // [2*F, 512]

        {
            nn::Context ctx(32 * 1024 * 1024, target);
            ctx.set_compute_policy(policy);
            ggml_context* gctx = ctx.native_handle();

            ggml_tensor* en_t = ctx.constant<float>("k.en", {D + S_dim, F}, nn::data::copy(en_host));
            ggml_tensor* asr_t = ctx.constant<float>("k.asr", {F, D}, nn::data::copy(asr_lcn_host));
            ggml_tensor* s_pros_t = ctx.constant<float>("k.s_pros", {S_dim}, nn::data::copy(ref_s_256.data() + 128, 128));
            ggml_tensor* s_dec_t = ctx.constant<float>("k.s_dec", {S_dim}, nn::data::copy(ref_s_256.data(), 128));

            ggml_tensor* f0_t = nullptr;
            ggml_tensor* n_t = nullptr;
            pred->forward_f0n(ctx, en_t, s_pros_t, f0_t, n_t, target); // both [2*F, 1]

            ggml_tensor* feat_t = dec->forward_features(ctx, asr_t, f0_t, n_t, s_dec_t, target); // [2*F, 512]
            // Concatenate along channel dim 1 -> [2*F, 513] (channels 0..511 = dec_feat, channel 512 = f0_2f)
            ggml_tensor* packed = ggml_concat(gctx, feat_t, f0_t, 1);

            ggml_cgraph* graph = ctx.build(packed, 16384);
            nn::Executor ex(target, workspace, policy);
            ex.prepare(ctx, graph);
            ctx.materialize();
            ex.compute(ctx, graph);
            ex.synchronize();

            std::vector<float> buf(static_cast<size_t>(2) * F * (D + 1));
            ggml_backend_tensor_get(packed, buf.data(), 0, buf.size() * sizeof(float));
            const size_t feat_bytes = static_cast<size_t>(2) * F * D;
            std::memcpy(dec_feat_lcn.data(), buf.data(), feat_bytes * sizeof(float));
            std::memcpy(f0_2f.data(), buf.data() + feat_bytes, static_cast<size_t>(2) * F * sizeof(float));
        }

        if (!dump_dir.empty()) {
            dump_f32(dump_dir, "f0_pred.bin", f0_2f.data(), f0_2f.size());
        }

        // =========================================================================
        // Host Step B: SineGen + SourceModuleHnNSF + TorchSTFT (n_fft=20, hop=5)
        // =========================================================================
        std::vector<float> har_lcn;
        build_harmonic_stft_input(f0_2f.data(), F, rng, deterministic_zero_noise, har_lcn);
        const int T_stft = 120 * F + 1;

        // =========================================================================
        // Graph 3: iSTFTNet Generator -> [T_stft, 22] LCN
        // =========================================================================
        std::vector<float> gen_out_lcn(static_cast<size_t>(T_stft) * 22);
        {
            nn::Context ctx(64 * 1024 * 1024, target);
            ctx.set_compute_policy(policy);

            ggml_tensor* feat_t = ctx.constant<float>("k.gfeat", {2 * F, D}, nn::data::copy(dec_feat_lcn));
            ggml_tensor* har_t = ctx.constant<float>("k.har", {T_stft, 22}, nn::data::copy(har_lcn));
            ggml_tensor* s_dec_t = ctx.constant<float>("k.s_dec", {S_dim}, nn::data::copy(ref_s_256.data(), 128));

            ggml_tensor* out_t = dec->gen.forward(ctx, feat_t, har_t, s_dec_t, target); // [T_stft, 22]
            ggml_cgraph* graph = ctx.build(out_t, 16384);
            nn::Executor ex(target, workspace, policy);
            ex.prepare(ctx, graph);
            ctx.materialize();
            ex.compute(ctx, graph);
            ex.synchronize();

            ggml_backend_tensor_get(out_t, gen_out_lcn.data(), 0, gen_out_lcn.size() * sizeof(float));
        }

        // =========================================================================
        // Host Step C: Exact iSTFT post -> 24 kHz mono PCM
        // =========================================================================
        auto pcm = generator_istft_post(gen_out_lcn.data(), T_stft);
        if (!dump_dir.empty()) {
            dump_f32(dump_dir, "decoder_out.bin", pcm.data(), pcm.size());
        }
        return pcm;
    } catch (const std::exception& e) {
        std::cerr << "[Kokoro] synthesize_tokens error: " << e.what() << "\n";
        return {};
    }
}

} // namespace kokoro
