#include "providers/kokoro/models/kokoro_model.h"

#include "gguf.h"
#include "io/fs.h"
#include "io/gguf.h"
#include "io/gguf_metadata.h"
#include "io/load.h"
#include "nn/functional/attention.h"
#include "nn/functional/padding.h"
#include "nn/functional/interpolation.h"
#include "ops/ops.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace kokoro {
namespace {

constexpr double kPi = 3.14159265358979323846;

void dump_f32(const std::string& dir, const std::string& name, const float* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(io::utf8_to_path(dir));
    std::ofstream f(io::utf8_to_path(dir) / name, std::ios::binary);
    if (f) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

void dump_i32(const std::string& dir, const std::string& name, const int32_t* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(io::utf8_to_path(dir));
    std::ofstream f(io::utf8_to_path(dir) / name, std::ios::binary);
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
        const ggml_type_traits* traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
        if (traits && traits->to_float) {
            traits->to_float(raw.data(), out.data(), static_cast<int64_t>(n));
        }
    }
}

tensor::Tensor leaky_relu_t(tensor::Context& context, const tensor::Tensor& x, float slope) {
    ggml_tensor* out = ggml_leaky_relu(context.native_handle(), x.as_ggml_1d(), slope, false);
    if (!out) {
        throw std::runtime_error("kokoro leaky_relu returned nullptr");
    }
    return tensor::Tensor::from_ggml(context, out, x.shape());
}

} // namespace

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

tensor::Tensor KokoroAlbert::forward(
    tensor::Context& context, const tensor::Tensor& input_ids) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    const int64_t seq_len = input_ids.size(0);

    std::vector<int32_t> pos_vals(static_cast<size_t>(seq_len));
    std::iota(pos_vals.begin(), pos_vals.end(), 0);
    tensor::Tensor pos_ids = context.constant<int32_t>("albert.pos", {seq_len}, pos_vals);
    std::vector<int32_t> type_vals(static_cast<size_t>(seq_len), 0);
    tensor::Tensor type_ids = context.constant<int32_t>("albert.tok_type", {seq_len}, type_vals);

    tensor::Tensor h = we.forward(context, input_ids) +
        pe.forward(context, pos_ids) +
        te.forward(context, type_ids);
    h = eproj.forward(context, eln.forward(context, h)); // [T, 768]

    const int head_dim = hidden_size / num_heads; // 64
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const tensor::Tensor empty_mask;

    for (int l = 0; l < num_layers; ++l) {
        tensor::Tensor Q = q.forward(context, h).reshape({seq_len, num_heads, head_dim}).transpose(0, 1);
        tensor::Tensor K = k.forward(context, h).reshape({seq_len, num_heads, head_dim}).transpose(0, 1);
        tensor::Tensor V = v.forward(context, h).reshape({seq_len, num_heads, head_dim}).transpose(0, 1);

        tensor::Tensor att = nn::F::attention(context, Q, K, V, empty_mask, nullptr, scale, -1);
        att = att.transpose(0, 1).contiguous().reshape({seq_len, hidden_size});
        att = dense.forward(context, att);
        h = att_ln.forward(context, att + h);

        tensor::Tensor ff = ffn_out.forward(context, ffn.forward(context, h).gelu());
        h = full_ln.forward(context, ff + h);
    }
    return h; // [T, 768]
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

tensor::Tensor KokoroTextEncoder::forward(
    tensor::Context& context, const tensor::Tensor& input_ids) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    // emb.forward -> [T, 512]; switch to [C, T] = [512, T] for Conv1d
    tensor::Tensor x = emb.forward(context, input_ids).transpose(0, 1).contiguous();

    auto run_block = [&](nn::Conv1d& conv, nn::LayerNorm& norm, const tensor::Tensor& in_cl) {
        tensor::Tensor h = conv.forward(context, in_cl).transpose(0, 1).contiguous(); // [T, 512]
        h = norm.forward(context, h);
        h = leaky_relu_t(context, h, 0.2f);
        return h.transpose(0, 1).contiguous(); // [512, T]
    };

    x = run_block(c0, n0, x);
    x = run_block(c1, n1, x);
    x = run_block(c2, n2, x);

    // BiLSTM expects [T, 512]
    return lstm.forward(context, x.transpose(0, 1).contiguous()); // [T, 512]
}

tensor::Tensor KokoroAdaLayerNorm::forward(
    tensor::Context& context, const tensor::Tensor& x, const tensor::Tensor& style) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor h = fc.forward(context, style.unsqueeze(0)); // [1, 2*C]
    std::vector<tensor::Tensor> parts = h.chunk(2, -1);
    tensor::Tensor scale = parts[0] + 1.0f;
    ggml_tensor* normed_raw = ggml_norm(context.native_handle(), x.as_ggml_2d(), eps);
    if (!normed_raw) {
        throw std::runtime_error("KokoroAdaLayerNorm ggml_norm returned nullptr");
    }
    tensor::Tensor normed = tensor::Tensor::from_ggml(context, normed_raw, x.shape());
    return normed * scale + parts[1];
}

tensor::Tensor KokoroDurationEncoder::forward(
    tensor::Context& context, const tensor::Tensor& d_en, const tensor::Tensor& style) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    const int64_t T = d_en.size(0);
    const int64_t S = style.size(0); // 128
    ggml_tensor* s_broad_raw = ggml_repeat_4d(
        context.native_handle(), style.as_ggml_2d(), S, T, 1, 1);
    tensor::Tensor s_broad = tensor::Tensor::from_ggml(context, s_broad_raw, {T, S});

    tensor::Tensor x = tensor::Tensor::cat({d_en, s_broad}, 1); // [T, 640]
    x = l0.forward(context, x);                                 // [T, 512]
    x = n0.forward(context, x, style);                          // [T, 512]
    x = tensor::Tensor::cat({x, s_broad}, 1);                   // [T, 640]

    x = l1.forward(context, x);
    x = n1.forward(context, x, style);
    x = tensor::Tensor::cat({x, s_broad}, 1);

    x = l2.forward(context, x);
    x = n2.forward(context, x, style);
    return tensor::Tensor::cat({x, s_broad}, 1); // [T, 640]
}

void KokoroAdainResBlk1d::configure(int in_c, int out_c, bool do_upsample) {
    dim_in = in_c;
    dim_out = out_c;
    upsample = do_upsample;

    conv1.stride = 1; conv1.padding = 1; conv1.dilation = 1; conv1.groups = 1;
    conv2.stride = 1; conv2.padding = 1; conv2.dilation = 1; conv2.groups = 1;
    norm1.fc.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    norm2.fc.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

    if (in_c != out_c) {
        c1x1.emplace();
        c1x1->stride = 1; c1x1->padding = 0; c1x1->dilation = 1; c1x1->groups = 1;
    } else {
        c1x1.reset();
    }
    if (upsample) {
        pool.emplace();
        pool->stride = 2; pool->padding = 1; pool->output_padding = 1;
        pool->dilation = 1; pool->groups = in_c;
        pool->weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    } else {
        pool.reset();
    }
}

tensor::Tensor KokoroAdainResBlk1d::forward(
    tensor::Context& context, const tensor::Tensor& x, const tensor::Tensor& style) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    const int64_t L = x.size(1);

    // Residual branch: x is [C, L]
    tensor::Tensor r = norm1.forward(context, x, style);
    r = leaky_relu_t(context, r, 0.2f);
    if (upsample && pool.has_value()) {
        r = pool->forward(context, r); // [dim_in, 2*L]
    }
    r = conv1.forward(context, r);
    r = norm2.forward(context, r, style);
    r = leaky_relu_t(context, r, 0.2f);
    r = conv2.forward(context, r);

    // Shortcut branch
    tensor::Tensor sc = x;
    if (upsample) {
        ggml_ops_ext::ops_resize_nd_config rcfg;
        rcfg.spatial_dims = 1;
        rcfg.input_size[0] = static_cast<int32_t>(L);
        rcfg.output_size[0] = static_cast<int32_t>(2 * L);
        rcfg.mode = ggml_ops_ext::ops_resize_mode::nearest;
        sc = nn::F::resize1d(context, sc, rcfg);
    }
    if (c1x1.has_value()) {
        sc = c1x1->forward(context, sc);
    }

    return (r + sc) * 0.7071067811865475f; // 1 / sqrt(2)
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
    tensor::Context& context,
    const tensor::Tensor& en,
    const tensor::Tensor& style,
    tensor::Tensor& out_f0,
    tensor::Tensor& out_n) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor x = shared.forward(context, en);          // [F, 512]
    tensor::Tensor x_cl = x.transpose(0, 1).contiguous();    // [512, F]

    tensor::Tensor f0 = f0_0.forward(context, x_cl, style);
    f0 = f0_1.forward(context, f0, style);
    f0 = f0_2.forward(context, f0, style);
    out_f0 = f0_proj.forward(context, f0); // [1, 2*F]

    tensor::Tensor n = n_0.forward(context, x_cl, style);
    n = n_1.forward(context, n, style);
    n = n_2.forward(context, n, style);
    out_n = n_proj.forward(context, n); // [1, 2*F]
}

void KokoroAdaINResBlock1::configure(int kernel_size, const int dilations[3], bool high_sens_conv) {
    c1.clear();
    c2.clear();
    n1.clear();
    n2.clear();
    a1.clear();
    a2.clear();

    c1.resize(3);
    c2.resize(3);
    n1.resize(3);
    n2.resize(3);
    a1.reserve(3);
    a2.reserve(3);

    for (int i = 0; i < 3; ++i) {
        a1.push_back(nn::Parameter::required(std::nullopt, nn::Parameter::Usage::generic));
        a1.back().set_sensitivity(nn::Parameter::Sensitivity::high);
        a2.push_back(nn::Parameter::required(std::nullopt, nn::Parameter::Usage::generic));
        a2.back().set_sensitivity(nn::Parameter::Sensitivity::high);

        nn::Conv1d& cv1 = c1[static_cast<size_t>(i)];
        cv1.stride = 1;
        cv1.dilation = dilations[i];
        cv1.padding = (kernel_size * dilations[i] - dilations[i]) / 2;
        cv1.groups = 1;
        if (high_sens_conv) cv1.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

        nn::Conv1d& cv2 = c2[static_cast<size_t>(i)];
        cv2.stride = 1;
        cv2.dilation = 1;
        cv2.padding = (kernel_size - 1) / 2;
        cv2.groups = 1;
        if (high_sens_conv) cv2.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

        n1[static_cast<size_t>(i)].fc.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        n2[static_cast<size_t>(i)].fc.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    }
}

tensor::Tensor KokoroAdaINResBlock1::forward(
    tensor::Context& context, const tensor::Tensor& x_in, const tensor::Tensor& style) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);
    tensor::Tensor x = x_in;
    for (int i = 0; i < 3; ++i) {
        const size_t idx = static_cast<size_t>(i);
        tensor::Tensor xt = n1[idx].forward(context, x, style);
        ggml_tensor* alpha1 = a1[idx].tensor();
        ggml_tensor* s1 = ggml_ops_snake_beta(ctx, xt.as_ggml_2d(), alpha1, alpha1, b);
        if (!s1) throw std::runtime_error("KokoroAdaINResBlock1 snake_beta returned nullptr");
        xt = c1[idx].forward(context, tensor::Tensor::from_ggml(context, s1, xt.shape()));

        xt = n2[idx].forward(context, xt, style);
        ggml_tensor* alpha2 = a2[idx].tensor();
        ggml_tensor* s2 = ggml_ops_snake_beta(ctx, xt.as_ggml_2d(), alpha2, alpha2, b);
        if (!s2) throw std::runtime_error("KokoroAdaINResBlock1 snake_beta returned nullptr");
        xt = c2[idx].forward(context, tensor::Tensor::from_ggml(context, s2, xt.shape()));
        x = xt + x;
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
    ups.resize(static_cast<size_t>(num_ups));
    nc.resize(static_cast<size_t>(num_ups));
    nr.resize(static_cast<size_t>(num_ups));
    rb.resize(static_cast<size_t>(num_ups) * 3);

    for (int i = 0; i < num_ups; ++i) {
        nn::ConvTranspose1d& up = ups[static_cast<size_t>(i)];
        up.stride = cfg.upsample_rates[i];
        up.padding = (cfg.upsample_kernels[i] - cfg.upsample_rates[i]) / 2;
        up.dilation = 1;
        up.groups = 1;
        if (i == 1) up.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

        for (int j = 0; j < 3; ++j) {
            rb[static_cast<size_t>(i * 3 + j)].configure(
                cfg.resblock_kernels[j], cfg.resblock_dilations[j], i == 1);
        }

        nn::Conv1d& noise_c = nc[static_cast<size_t>(i)];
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

        nr[static_cast<size_t>(i)].configure(i == 0 ? 7 : 11, dils, i == 1);
    }

    cpost.stride = 1; cpost.padding = 3; cpost.dilation = 1; cpost.groups = 1;
    cpost.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

tensor::Tensor KokoroGenerator::forward(
    tensor::Context& context,
    const tensor::Tensor& x_in,
    const tensor::Tensor& har,
    const tensor::Tensor& style) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor x = x_in;
    for (int i = 0; i < 2; ++i) {
        const size_t idx = static_cast<size_t>(i);
        x = leaky_relu_t(context, x, 0.1f);
        tensor::Tensor xs_src = nc[idx].forward(context, har);
        xs_src = nr[idx].forward(context, xs_src, style);

        x = ups[idx].forward(context, x);
        if (i == 1) {
            // ReflectionPad1d((1, 0)) matches istftnet.py:312
            ggml_ops_ext::ops_pad_nd_config pcfg;
            pcfg.spatial_dims = 1;
            pcfg.input_size[0] = static_cast<int32_t>(x.size(1));
            pcfg.padding_before[0] = 1;
            pcfg.padding_after[0] = 0;
            pcfg.mode = ggml_ops_ext::ops_pad_mode::reflect;
            x = nn::F::pad1d(context, x, pcfg);
        }
        x = x + xs_src;

        tensor::Tensor sum = rb[idx * 3].forward(context, x, style) +
            rb[idx * 3 + 1].forward(context, x, style) +
            rb[idx * 3 + 2].forward(context, x, style);
        x = sum * (1.0f / 3.0f);
    }

    // PyTorch Generator.forward uses F.leaky_relu(x) (default negative_slope = 0.01) before conv_post.
    x = leaky_relu_t(context, x, 0.01f);
    return cpost.forward(context, x); // [22, 120*F + 1]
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

tensor::Tensor KokoroDecoder::forward_features(
    tensor::Context& context,
    const tensor::Tensor& asr_cl,
    const tensor::Tensor& f0_2f,
    const tensor::Tensor& n_2f,
    const tensor::Tensor& style) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor F0 = f0c.forward(context, f0_2f); // [1, F]
    tensor::Tensor N = nc.forward(context, n_2f);    // [1, F]

    tensor::Tensor x = tensor::Tensor::cat({asr_cl, F0, N}, 0); // [514, F]
    x = enc.forward(context, x, style); // [1024, F]

    tensor::Tensor asr_res = asr.forward(context, asr_cl); // [64, F]
    auto cat_skip = [&](const tensor::Tensor& cur) -> tensor::Tensor {
        return tensor::Tensor::cat({cur, asr_res, F0, N}, 0); // [1090, F]
    };

    x = d0.forward(context, cat_skip(x), style);
    x = d1.forward(context, cat_skip(x), style);
    x = d2.forward(context, cat_skip(x), style);
    x = d3.forward(context, cat_skip(x), style); // upsample -> [512, 2*F]
    return x;
}

bool KokoroVoiceBank::load(const std::string& voices_gguf_path, std::string& error) {
    voices_.clear();
    default_voice_.clear();
    try {
        io::GGUFSource source(voices_gguf_path);
        const gguf_context* gctx = source.metadata_context();
        if (gctx) {
            io::read_str(gctx, "kokoro.default_voice", default_voice_);
        }
        for (size_t i = 0; i < source.size(); ++i) {
            const io::TensorInfo& info = source.info(i);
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
    const std::string& speaker_spec, int phoneme_count, std::vector<float>& out_256) const {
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
    for (const std::string& name : requested) {
        std::unordered_map<std::string, std::vector<float>>::const_iterator it = voices_.find(name);
        if (it == voices_.end()) {
            std::cerr << "[Kokoro] Unknown speaker '" << name << "', falling back to '" << default_voice_ << "'\n";
            it = voices_.find(default_voice_);
            if (it == voices_.end()) continue;
        }
        const int max_rows = static_cast<int>(it->second.size() / 256);
        const int r = std::min(row, max_rows - 1);
        const float* src = it->second.data() + static_cast<size_t>(r) * 256;
        for (int k = 0; k < 256; ++k) out_256[static_cast<size_t>(k)] += src[k];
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
    bert.configure(cfg.albert_num_layers, cfg.albert_hidden, cfg.albert_heads, cfg.albert_ln_eps);
    te.configure(cfg.text_encoder_kernel_size);
    pred.configure(cfg.hidden_dim);
    dec.configure(cfg);
}

bool KokoroModel::load(const std::string& gguf_path, ggml_backend_t target_backend) {
    if (!target_backend) return false;
    loaded_ = false;
    vocab_.clear();
    default_speaker_.clear();
    src_lin_ready_ = false;
    weights_.reset();

    try {
        io::GGUFSource source(gguf_path);
        const gguf_context* gctx = source.metadata_context();
        KokoroConfig cfg = config;
        if (gctx) {
            io::read_u32(gctx, "kokoro.sample_rate", cfg.sample_rate);
            io::read_u32(gctx, "kokoro.hidden_dim", cfg.hidden_dim);
            io::read_u32(gctx, "kokoro.style_dim", cfg.style_dim);
            io::read_u32(gctx, "kokoro.n_layer", cfg.n_layer);
            io::read_u32(gctx, "kokoro.n_token", cfg.n_token);
            io::read_u32(gctx, "kokoro.max_dur", cfg.max_dur);
            io::read_u32(gctx, "kokoro.text_encoder_kernel_size", cfg.text_encoder_kernel_size);
            io::read_u32(gctx, "kokoro.albert_hidden", cfg.albert_hidden);
            io::read_u32(gctx, "kokoro.albert_heads", cfg.albert_heads);
            io::read_u32(gctx, "kokoro.albert_num_layers", cfg.albert_num_layers);
            io::read_str(gctx, "kokoro.default_speaker", default_speaker_);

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

        io::LoadResult loaded = io::load_into(*this, source, target_backend);
        if (!loaded) {
            std::cerr << "[Kokoro] load_into failed: " << loaded.error << "\n";
            return false;
        }
        this->to(target_backend);
        weights_ = std::move(loaded.state);
        backend_ = target_backend;

        // Cache tiny SourceModuleHnNSF.l_linear [1, 9] + [1] on host
        read_param_f32(dec.gen.src_lin.weight, src_lin_w_);
        std::vector<float> bvec;
        if (dec.gen.src_lin.bias.is_bound()) {
            read_param_f32(dec.gen.src_lin.bias, bvec);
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
    std::vector<float>& out_har_lcn) const {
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
    (void)rand_ini;

    std::vector<float> f0_up(static_cast<size_t>(N));
    for (int i = 0; i < L2; ++i) {
        const float v = f0_2f[i];
        std::fill_n(f0_up.data() + static_cast<size_t>(i) * upsample_scale, upsample_scale, v);
    }

    std::vector<double> rad_down(static_cast<size_t>(L2) * harmonics, 0.0);
    for (int j = 0; j < L2; ++j) {
        const float f0 = f0_2f[j];
        for (int h = 0; h < harmonics; ++h) {
            const double val = std::fmod(static_cast<double>(f0) * (h + 1) / sr, 1.0);
            rad_down[static_cast<size_t>(j) * harmonics + static_cast<size_t>(h)] =
                (val < 0.0) ? (val + 1.0) : val;
        }
    }

    std::vector<double> phase_down(static_cast<size_t>(L2) * harmonics, 0.0);
    for (int h = 0; h < harmonics; ++h) {
        double acc = 0.0;
        for (int j = 0; j < L2; ++j) {
            acc += rad_down[static_cast<size_t>(j) * harmonics + static_cast<size_t>(h)];
            phase_down[static_cast<size_t>(j) * harmonics + static_cast<size_t>(h)] =
                acc * (2.0 * kPi) * static_cast<double>(upsample_scale);
        }
    }

    std::vector<float> har_source(static_cast<size_t>(N), 0.0f);
    for (int n = 0; n < N; ++n) {
        const double src_pos = (static_cast<double>(n) + 0.5) / static_cast<double>(upsample_scale) - 0.5;
        const int idx0 = std::clamp(static_cast<int>(std::floor(src_pos)), 0, L2 - 1);
        const int idx1 = std::min(idx0 + 1, L2 - 1);
        const double w1 = std::max(0.0, src_pos - static_cast<double>(idx0));
        const double w0 = 1.0 - w1;
        const float uv = (f0_up[static_cast<size_t>(n)] > 10.0f) ? 1.0f : 0.0f;
        const float noise_amp = uv * noise_std + (1.0f - uv) * (sine_amp / 3.0f);

        double lin = src_lin_b_;
        for (int h = 0; h < harmonics; ++h) {
            const double ph =
                w0 * phase_down[static_cast<size_t>(idx0) * harmonics + static_cast<size_t>(h)] +
                w1 * phase_down[static_cast<size_t>(idx1) * harmonics + static_cast<size_t>(h)];
            float sw = static_cast<float>(std::sin(ph)) * sine_amp * uv;
            if (!deterministic_zero_noise) {
                sw += noise_amp * n01(rng);
            }
            lin += static_cast<double>(sw) * static_cast<double>(src_lin_w_[static_cast<size_t>(h)]);
        }
        har_source[static_cast<size_t>(n)] = std::tanh(static_cast<float>(lin));
    }

    const std::vector<float> win = hann_periodic_20();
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
            xw[n] = har_source[static_cast<size_t>(reflect_index(base + n, N))] * win[static_cast<size_t>(n)];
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
    int T_stft) const {
    const std::vector<float> win = hann_periodic_20();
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
            spec[k] = std::exp(static_cast<double>(
                gen_out_lcn[static_cast<size_t>(t) + static_cast<size_t>(k) * T_stft]));
            ph[k] = std::sin(static_cast<double>(
                gen_out_lcn[static_cast<size_t>(t) + static_cast<size_t>(11 + k) * T_stft]));
            Xr[k] = spec[k] * std::cos(ph[k]);
            Xi[k] = spec[k] * std::sin(ph[k]);
        }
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
            const double wn = static_cast<double>(win[static_cast<size_t>(n)]);
            audio_buf[static_cast<size_t>(off + n)] += val * wn;
            win_sq_buf[static_cast<size_t>(off + n)] += wn * wn;
        }
    }

    std::vector<float> pcm(static_cast<size_t>(std::max(0, out_len)), 0.0f);
    for (int i = 0; i < out_len; ++i) {
        const double denom = win_sq_buf[static_cast<size_t>(i + pad)];
        if (denom > 1e-11) {
            pcm[static_cast<size_t>(i)] = static_cast<float>(
                audio_buf[static_cast<size_t>(i + pad)] / denom);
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
    runtime::Workspace* workspace,
    bool deterministic_zero_noise,
    const std::string& dump_dir) {
    if (!loaded_ || !src_lin_ready_ || input_ids.size() < 2 || ref_s_256.size() < 256) return {};
    ggml_backend_t target = target_backend ? target_backend : backend_;
    const float safe_speed = std::max(0.25f, speed);
    const int T = static_cast<int>(input_ids.size());
    const int D = config.hidden_dim;     // 512
    const int S_dim = config.style_dim;  // 128

    try {
        runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(target);
        policy.activation_type = GGML_TYPE_F32;

        // =========================================================================
        // Graph 1: CustomAlbert + bert_encoder + TextEncoder + DurationPredictor
        // =========================================================================
        std::vector<float> t_en_host;
        std::vector<float> d_host;
        std::vector<float> dur_logits_host;
        {
            tensor::Context ctx(target, policy);
            tensor::Tensor ids_t = ctx.constant<int32_t>("k.ids", {T}, input_ids);
            std::vector<float> s_pros_vec(ref_s_256.begin() + 128, ref_s_256.begin() + 256);
            tensor::Tensor s_pros_t = ctx.constant<float>("k.s_pros", {S_dim}, s_pros_vec);

            tensor::Tensor bert_dur = bert.forward(ctx, ids_t);        // [T, 768]
            tensor::Tensor d_en = bert_enc.forward(ctx, bert_dur);     // [T, 512]
            tensor::Tensor d_t = pred.de.forward(ctx, d_en, s_pros_t); // [T, 640]
            tensor::Tensor lstm_x = pred.lstm.forward(ctx, d_t);       // [T, 512]
            tensor::Tensor dur_logits = pred.dproj.forward(ctx, lstm_x); // [T, 50]
            tensor::Tensor t_en_t = te.forward(ctx, ids_t);            // [T, 512]

            runtime::Executor ex(target, workspace, policy);
            runtime::Graph graph = ex.build(ctx, {t_en_t, d_t, dur_logits});
            graph.run();

            t_en_host = graph.read_output<float>(t_en_t);
            d_host = graph.read_output<float>(d_t);
            dur_logits_host = graph.read_output<float>(dur_logits);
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

        // Expand en [F, 640] & asr_cl [512, F]
        std::vector<float> en_host(static_cast<size_t>(F) * (D + S_dim));
        std::vector<float> asr_lcn_host(static_cast<size_t>(D) * F);
        int f_cur = 0;
        for (int t = 0; t < T; ++t) {
            const float* d_col = d_host.data() + static_cast<size_t>(t) * (D + S_dim);
            const float* te_col = t_en_host.data() + static_cast<size_t>(t) * D;
            const int rep = pred_dur[static_cast<size_t>(t)];
            for (int r = 0; r < rep; ++r) {
                std::memcpy(
                    en_host.data() + static_cast<size_t>(f_cur) * (D + S_dim),
                    d_col,
                    static_cast<size_t>(D + S_dim) * sizeof(float));
                for (int c = 0; c < D; ++c) {
                    asr_lcn_host[static_cast<size_t>(c) * F + static_cast<size_t>(f_cur)] = te_col[c];
                }
                ++f_cur;
            }
        }

        // =========================================================================
        // Graph 2: Prosody F0/N + Decoder Encode/Decode[0..3]
        // =========================================================================
        std::vector<float> f0_2f;
        std::vector<float> dec_feat_lcn; // [512, 2*F]
        {
            tensor::Context ctx(target, policy);
            tensor::Tensor en_t = ctx.constant<float>("k.en", {F, D + S_dim}, en_host);
            tensor::Tensor asr_t = ctx.constant<float>("k.asr", {D, F}, asr_lcn_host);
            std::vector<float> s_pros_vec(ref_s_256.begin() + 128, ref_s_256.begin() + 256);
            std::vector<float> s_dec_vec(ref_s_256.begin(), ref_s_256.begin() + 128);
            tensor::Tensor s_pros_t = ctx.constant<float>("k.s_pros", {S_dim}, s_pros_vec);
            tensor::Tensor s_dec_t = ctx.constant<float>("k.s_dec", {S_dim}, s_dec_vec);

            tensor::Tensor f0_t;
            tensor::Tensor n_t;
            pred.forward_f0n(ctx, en_t, s_pros_t, f0_t, n_t); // both [1, 2*F]
            tensor::Tensor feat_t = dec.forward_features(ctx, asr_t, f0_t, n_t, s_dec_t); // [512, 2*F]

            runtime::Executor ex(target, workspace, policy);
            runtime::Graph graph = ex.build(ctx, {feat_t, f0_t});
            graph.run();

            dec_feat_lcn = graph.read_output<float>(feat_t);
            f0_2f = graph.read_output<float>(f0_t);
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
        // Graph 3: iSTFTNet Generator -> [22, T_stft]
        // =========================================================================
        std::vector<float> gen_out_lcn;
        {
            tensor::Context ctx(target, policy);
            tensor::Tensor feat_t = ctx.constant<float>("k.gfeat", {D, 2 * F}, dec_feat_lcn);
            tensor::Tensor har_t = ctx.constant<float>("k.har", {22, T_stft}, har_lcn);
            std::vector<float> s_dec_vec(ref_s_256.begin(), ref_s_256.begin() + 128);
            tensor::Tensor s_dec_t = ctx.constant<float>("k.s_dec", {S_dim}, s_dec_vec);

            tensor::Tensor out_t = dec.gen.forward(ctx, feat_t, har_t, s_dec_t); // [22, T_stft]
            runtime::Executor ex(target, workspace, policy);
            runtime::Graph graph = ex.build(ctx, out_t);
            graph.run();

            gen_out_lcn = graph.read_output<float>(out_t);
        }

        // =========================================================================
        // Host Step C: Exact iSTFT post -> 24 kHz mono PCM
        // =========================================================================
        std::vector<float> pcm = generator_istft_post(gen_out_lcn.data(), T_stft);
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
