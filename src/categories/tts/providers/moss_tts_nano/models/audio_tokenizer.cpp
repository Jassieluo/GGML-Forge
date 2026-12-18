#include "providers/moss_tts_nano/models/audio_tokenizer.h"

#include "ggml-alloc.h"
#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>

namespace moss_tts_nano {
namespace {

bool read_gguf_u32(const gguf_context* ctx, const char* key, int& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_UINT32) { out = static_cast<int>(gguf_get_val_u32(ctx, idx)); return true; }
    if (t == GGUF_TYPE_INT32) { out = gguf_get_val_i32(ctx, idx); return true; }
    return false;
}

bool read_gguf_f32(const gguf_context* ctx, const char* key, float& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_FLOAT32) { out = gguf_get_val_f32(ctx, idx); return true; }
    if (t == GGUF_TYPE_FLOAT64) { out = static_cast<float>(gguf_get_val_f64(ctx, idx)); return true; }
    return false;
}

void dump_f32(const std::string& dir, const std::string& name, const float* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(std::filesystem::u8path(dir));
    std::ofstream f(std::filesystem::u8path(dir) / name, std::ios::binary);
    if (f) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

std::vector<float> make_causal_window_mask(int64_t T, int window) {
    std::vector<float> m(static_cast<size_t>(T) * T, -INFINITY);
    for (int64_t q = 0; q < T; ++q) {
        const int64_t k_start = (window > 0) ? std::max<int64_t>(0, q - window + 1) : 0;
        for (int64_t k = k_start; k <= q; ++k) {
            m[static_cast<size_t>(q) * T + k] = 0.0f;
        }
    }
    return m;
}

ggml_tensor* patch_encode(ggml_context* ctx, ggml_tensor* x, int patch_size) {
    const int64_t D = x->ne[0];
    const int64_t T = x->ne[1];
    const int64_t Tp = T / patch_size;
    ggml_tensor* r3 = ggml_reshape_3d(ctx, x, D, patch_size, Tp);
    ggml_tensor* p3 = ggml_cont(ctx, ggml_permute(ctx, r3, 1, 0, 2, 3)); // [patch_size, D, Tp]
    return ggml_reshape_2d(ctx, p3, D * patch_size, Tp);
}

ggml_tensor* patch_decode(ggml_context* ctx, ggml_tensor* x, int patch_size) {
    const int64_t Dh = x->ne[0];
    const int64_t Tp = x->ne[1];
    const int64_t D = Dh / patch_size;
    ggml_tensor* r3 = ggml_reshape_3d(ctx, x, patch_size, D, Tp);
    ggml_tensor* p3 = ggml_cont(ctx, ggml_permute(ctx, r3, 1, 0, 2, 3)); // [D, patch_size, Tp]
    return ggml_reshape_2d(ctx, p3, D, patch_size * Tp);
}

void read_param_f32(const nn::Parameter& param, std::vector<float>& out) {
    ggml_tensor* t = param.tensor();
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    out.resize(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n);
        ggml_backend_tensor_get(t, tmp.data(), 0, n * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(tmp.data(), out.data(), static_cast<int64_t>(n));
    } else {
        throw std::runtime_error("Unsupported quantizer tensor storage type");
    }
}

// Host FP32 linear: out[t, out_dim] = sum_k x[t, in_dim] * w[out_idx, k] + b[out_idx]
// Note: GGML stores Linear weight with ne[0]=in_dim, ne[1]=out_dim (row-major [out_dim, in_dim]).
void linear_host_f32(
    const float* x, int T, int in_dim,
    const float* w, const float* b, int out_dim,
    float* out) {
    for (int t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * in_dim;
        float* yt = out + static_cast<size_t>(t) * out_dim;
        for (int o = 0; o < out_dim; ++o) {
            const float* wo = w + static_cast<size_t>(o) * in_dim;
            double sum = b ? static_cast<double>(b[o]) : 0.0;
            for (int k = 0; k < in_dim; ++k) {
                sum += static_cast<double>(xt[k]) * static_cast<double>(wo[k]);
            }
            yt[o] = static_cast<float>(sum);
        }
    }
}

} // namespace

ggml_tensor* CodecTransformerLayer::forward(
    nn::Context& context,
    ggml_tensor* x,
    ggml_tensor* pos_tensor,
    ggml_tensor* mask,
    ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    const int64_t T = x->ne[1];
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    ggml_tensor* h = norm1.forward(context, x);
    ggml_tensor* qkv = in_proj.forward(context, h); // [3 * d_model, T]
    const size_t eb = ggml_element_size(qkv);
    ggml_tensor* q = ggml_cont(ctx, ggml_view_2d(ctx, qkv, d_model, T, qkv->nb[1], 0));
    ggml_tensor* k = ggml_cont(ctx, ggml_view_2d(ctx, qkv, d_model, T, qkv->nb[1], static_cast<size_t>(d_model) * eb));
    ggml_tensor* v = ggml_cont(ctx, ggml_view_2d(ctx, qkv, d_model, T, qkv->nb[1], static_cast<size_t>(2) * d_model * eb));

    q = ggml_reshape_3d(ctx, q, head_dim, num_heads, T);
    k = ggml_reshape_3d(ctx, k, head_dim, num_heads, T);
    v = ggml_reshape_3d(ctx, v, head_dim, num_heads, T);

    q = ggml_rope_ext(
        ctx, q, pos_tensor, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
        0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(
        ctx, k, pos_tensor, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
        0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    ggml_tensor* Q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3)); // [head_dim, T, num_heads]
    ggml_tensor* K = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    ggml_tensor* V = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));

    ggml_tensor* att = ggml_ops_attention(ctx, Q, K, V, mask, nullptr, scale, -1, selected_backend);
    att = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, att, 0, 2, 1, 3)), d_model, T);
    att = ls1.forward(context, out_proj.forward(context, att));
    x = ggml_add(ctx, x, att);

    ggml_tensor* h2 = norm2.forward(context, x);
    ggml_tensor* f = ffn2.forward(context, ggml_gelu_erf(ctx, ffn0.forward(context, h2)));
    f = ls2.forward(context, f);
    return ggml_add(ctx, x, f);
}

void CodecProjectedTransformer::configure(int num_layers, int d, int heads, int ctx_win, float theta) {
    d_model = d;
    num_heads = heads;
    context_window = ctx_win;
    rope_theta = theta;
    layers.clear();
    for (int i = 0; i < num_layers; ++i) {
        auto& l = layers.emplace_back(d, heads, ctx_win, theta);
        l.norm1.eps = 1e-5f;
        l.norm2.eps = 1e-5f;
    }
}

ggml_tensor* CodecProjectedTransformer::forward(
    nn::Context& context,
    ggml_tensor* x,
    ggml_backend_t selected_backend
) {
    const int64_t T = x->ne[1];
    ggml_tensor* h = input_proj.forward(context, x); // [d_model, T]

    std::vector<int32_t> pos_vals(static_cast<size_t>(T));
    std::iota(pos_vals.begin(), pos_vals.end(), 0);
    ggml_tensor* pos_t = context.constant<int32_t>("codec.pos", {T}, nn::data::copy(pos_vals));
    const auto mask_vals = make_causal_window_mask(T, context_window);
    ggml_tensor* mask_t = context.constant<float>("codec.mask", {T, T}, nn::data::copy(mask_vals));

    for (size_t i = 0; i < layers.size(); ++i) {
        h = layers[i].forward(context, h, pos_t, mask_t, selected_backend);
    }
    return output_proj.forward(context, h);
}

void ResidualLFQ::configure(int n_vq) {
    quantizers.clear();
    for (int i = 0; i < n_vq; ++i) {
        auto& q = quantizers.emplace_back();
        // Keep RLFQ stages F32 (tiny ~3 MB total)
        q.in_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        q.out_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        q.codebook.set_sensitivity(nn::Parameter::Sensitivity::high);
    }
    input_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    output_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

MossAudioTokenizerModel::MossAudioTokenizerModel() {
    configure(config);
}

MossAudioTokenizerModel::MossAudioTokenizerModel(const AudioTokenizerConfig& cfg) {
    configure(cfg);
}

void MossAudioTokenizerModel::configure(const AudioTokenizerConfig& cfg) {
    config = cfg;
    clear_submodules();

    // Encoder stage Transformer configs (matching config.json):
    // enc.1 (4L, ctx 1600 @ 400Hz), enc.3 (2L, ctx 1200 @ 200Hz), enc.5 (2L, ctx 800 @ 100Hz), enc.7 (4L, ctx 500 @ 50Hz)
    static constexpr int kEncLayers[4] = {4, 2, 2, 4};
    static constexpr int kEncCtx[4] = {1600, 1200, 800, 500};
    static constexpr const char* kEncNames[4] = {"enc1", "enc3", "enc5", "enc7"};
    for (int i = 0; i < 4; ++i) {
        enc[i] = &submodule<CodecProjectedTransformer>(kEncNames[i]);
        enc[i]->configure(kEncLayers[i], 256, 4, kEncCtx[i], config.rope_theta);
    }

    quantizer = &submodule<ResidualLFQ>("q");
    quantizer->configure(config.n_vq);

    // Decoder stage Transformer configs (mirror):
    // dec.1 (4L, ctx 500 @ 50Hz), dec.3 (2L, ctx 800 @ 100Hz), dec.5 (2L, ctx 1200 @ 200Hz), dec.7 (4L, ctx 1600 @ 400Hz)
    static constexpr int kDecLayers[4] = {4, 2, 2, 4};
    static constexpr int kDecCtx[4] = {500, 800, 1200, 1600};
    static constexpr const char* kDecNames[4] = {"dec1", "dec3", "dec5", "dec7"};
    for (int i = 0; i < 4; ++i) {
        dec[i] = &submodule<CodecProjectedTransformer>(kDecNames[i]);
        dec[i]->configure(kDecLayers[i], 256, 4, kDecCtx[i], config.rope_theta);
    }
}

bool MossAudioTokenizerModel::load(
    const std::string& gguf_path,
    ggml_backend_t decode_backend,
    ggml_backend_t encode_backend
) {
    if (!decode_backend) return false;
    ggml_backend_t enc_b = encode_backend ? encode_backend : decode_backend;
    try {
        nn::io::GGUFSource source(gguf_path);
        const gguf_context* gctx = source.metadata_context();
        if (gctx) {
            AudioTokenizerConfig cfg = config;
            read_gguf_u32(gctx, "moss_audio.sample_rate", cfg.sample_rate);
            read_gguf_u32(gctx, "moss_audio.downsample_rate", cfg.downsample_rate);
            read_gguf_u32(gctx, "moss_audio.channels", cfg.channels);
            read_gguf_u32(gctx, "moss_audio.n_vq", cfg.n_vq);
            read_gguf_u32(gctx, "moss_audio.codebook_size", cfg.codebook_size);
            read_gguf_u32(gctx, "moss_audio.codebook_dim", cfg.codebook_dim);
            read_gguf_u32(gctx, "moss_audio.rvq_dim", cfg.rvq_dim);
            read_gguf_u32(gctx, "moss_audio.code_dim", cfg.code_dim);
            read_gguf_f32(gctx, "moss_audio.rope_theta", cfg.rope_theta);
            configure(cfg);
        }

        auto loaded = nn::io::load_into(*this, source, [&](std::string_view p) {
            return (enc_b != decode_backend && p.rfind("enc", 0) == 0) ? enc_b : decode_backend;
        });
        if (!loaded) {
            std::cerr << "[MOSS AudioTokenizer] load_into failed: " << loaded.error << "\n";
            return false;
        }
        backend_ = decode_backend;
        encode_backend_ = enc_b;

        for (int i = 0; i < 4; ++i) {
            enc[i]->to(enc_b);
            dec[i]->to(decode_backend);
        }
        quantizer->to(decode_backend);
        cache_host_quantizer();

        weights_ = std::move(loaded.state);
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[MOSS AudioTokenizer] load error: " << e.what() << "\n";
        return false;
    }
}

void MossAudioTokenizerModel::cache_host_quantizer() {
    read_param_f32(quantizer->input_proj.weight, q_in_w_);
    read_param_f32(quantizer->input_proj.bias, q_in_b_);
    read_param_f32(quantizer->output_proj.weight, q_out_w_);
    read_param_f32(quantizer->output_proj.bias, q_out_b_);

    host_stages_.resize(quantizer->quantizers.size());
    for (size_t i = 0; i < quantizer->quantizers.size(); ++i) {
        auto& q = quantizer->quantizers[i];
        auto& hs = host_stages_[i];
        read_param_f32(q.in_proj.weight, hs.in_w);
        read_param_f32(q.in_proj.bias, hs.in_b);
        read_param_f32(q.out_proj.weight, hs.out_w);
        read_param_f32(q.out_proj.bias, hs.out_b);
        read_param_f32(q.codebook, hs.cb_raw);

        const int K = config.codebook_size;
        const int Dc = config.codebook_dim;
        hs.cb_norm.resize(hs.cb_raw.size());
        for (int k = 0; k < K; ++k) {
            const float* src = hs.cb_raw.data() + static_cast<size_t>(k) * Dc;
            float* dst = hs.cb_norm.data() + static_cast<size_t>(k) * Dc;
            double sq = 0.0;
            for (int d = 0; d < Dc; ++d) sq += static_cast<double>(src[d]) * src[d];
            const float inv = 1.0f / static_cast<float>(std::max(1e-12, std::sqrt(sq)));
            for (int d = 0; d < Dc; ++d) dst[d] = src[d] * inv;
        }
    }
    host_q_ready_ = true;
}

std::vector<float> MossAudioTokenizerModel::quantize_host(
    const float* enc_latents_768_t, int T, int nq, std::vector<int32_t>& out_codes
) const {
    const int D_code = config.code_dim;   // 768
    const int D_rvq = config.rvq_dim;     // 512
    const int Dc = config.codebook_dim;   // 8
    const int K = config.codebook_size;   // 1024
    const int eff_nq = std::min(nq, static_cast<int>(host_stages_.size()));

    // Transpose input [D_code, T] col-major -> [T, D_code] row-major
    std::vector<float> x_t(static_cast<size_t>(T) * D_code);
    for (int t = 0; t < T; ++t) {
        std::memcpy(x_t.data() + static_cast<size_t>(t) * D_code,
                    enc_latents_768_t + static_cast<size_t>(t) * D_code,
                    D_code * sizeof(float));
    }

    std::vector<float> residual(static_cast<size_t>(T) * D_rvq);
    linear_host_f32(x_t.data(), T, D_code, q_in_w_.data(), q_in_b_.data(), D_rvq, residual.data());

    std::vector<float> quantized(static_cast<size_t>(T) * D_rvq, 0.0f);
    std::vector<float> z_e(static_cast<size_t>(T) * Dc);
    std::vector<float> z_q_cb(static_cast<size_t>(T) * Dc);
    std::vector<float> z_q_out(static_cast<size_t>(T) * D_rvq);
    out_codes.assign(static_cast<size_t>(T) * eff_nq, 0);

    for (int s = 0; s < eff_nq; ++s) {
        const auto& hs = host_stages_[s];
        linear_host_f32(residual.data(), T, D_rvq, hs.in_w.data(), hs.in_b.data(), Dc, z_e.data());
        for (int t = 0; t < T; ++t) {
            const float* e = z_e.data() + static_cast<size_t>(t) * Dc;
            double sq = 0.0;
            for (int d = 0; d < Dc; ++d) sq += static_cast<double>(e[d]) * e[d];
            const float inv = 1.0f / static_cast<float>(std::max(1e-12, std::sqrt(sq)));
            float en[16]{};
            for (int d = 0; d < Dc; ++d) en[d] = e[d] * inv;

            int best_k = 0;
            float best_dot = -1e30f;
            for (int k = 0; k < K; ++k) {
                const float* cb = hs.cb_norm.data() + static_cast<size_t>(k) * Dc;
                float dot = 0.0f;
                for (int d = 0; d < Dc; ++d) dot += en[d] * cb[d];
                if (dot > best_dot) {
                    best_dot = dot;
                    best_k = k;
                }
            }
            out_codes[static_cast<size_t>(t) * eff_nq + s] = best_k;
            std::memcpy(z_q_cb.data() + static_cast<size_t>(t) * Dc,
                        hs.cb_raw.data() + static_cast<size_t>(best_k) * Dc,
                        Dc * sizeof(float));
        }
        linear_host_f32(z_q_cb.data(), T, Dc, hs.out_w.data(), hs.out_b.data(), D_rvq, z_q_out.data());
        for (size_t i = 0; i < residual.size(); ++i) {
            quantized[i] += z_q_out[i];
            residual[i] -= z_q_out[i];
        }
    }

    std::vector<float> out_latents(static_cast<size_t>(T) * D_code);
    linear_host_f32(quantized.data(), T, D_rvq, q_out_w_.data(), q_out_b_.data(), D_code, out_latents.data());
    return out_latents;
}

std::vector<float> MossAudioTokenizerModel::dequantize_host(
    const int32_t* codes_t_nq, int T, int stride_nq, int nq
) const {
    const int D_code = config.code_dim;
    const int D_rvq = config.rvq_dim;
    const int Dc = config.codebook_dim;
    const int K = config.codebook_size;
    const int eff_nq = std::min(nq, static_cast<int>(host_stages_.size()));

    std::vector<float> emb(static_cast<size_t>(T) * D_rvq, 0.0f);
    std::vector<float> z_q_cb(static_cast<size_t>(T) * Dc);
    std::vector<float> z_q_out(static_cast<size_t>(T) * D_rvq);

    for (int s = 0; s < eff_nq; ++s) {
        const auto& hs = host_stages_[s];
        for (int t = 0; t < T; ++t) {
            int code = codes_t_nq[static_cast<size_t>(t) * stride_nq + s];
            if (code < 0 || code >= K) code = 0;
            std::memcpy(z_q_cb.data() + static_cast<size_t>(t) * Dc,
                        hs.cb_raw.data() + static_cast<size_t>(code) * Dc,
                        Dc * sizeof(float));
        }
        linear_host_f32(z_q_cb.data(), T, Dc, hs.out_w.data(), hs.out_b.data(), D_rvq, z_q_out.data());
        for (size_t i = 0; i < emb.size(); ++i) emb[i] += z_q_out[i];
    }

    std::vector<float> out_latents(static_cast<size_t>(T) * D_code);
    linear_host_f32(emb.data(), T, D_rvq, q_out_w_.data(), q_out_b_.data(), D_code, out_latents.data());
    return out_latents;
}

std::vector<int32_t> MossAudioTokenizerModel::encode_pcm(
    const float* audio_48k,
    size_t sample_count_per_ch,
    int in_channels,
    int& out_frames,
    int nq,
    ggml_backend_t selected_backend,
    nn::Workspace* workspace,
    const std::string& dump_dir
) {
    out_frames = 0;
    if (!loaded_ || !host_q_ready_ || !audio_48k || sample_count_per_ch == 0) return {};
    ggml_backend_t target = selected_backend ? selected_backend : (encode_backend_ ? encode_backend_ : backend_);

    const int ch_interleave = config.channels; // 2
    const int ds_per_ch = config.downsample_rate; // 3840 stereo samples/frame @ 48 kHz (12.5 Hz)
    const int ds_flat = ds_per_ch * ch_interleave; // 7680 interleaved scalars/frame
    const size_t pad_per_ch = ((sample_count_per_ch + ds_per_ch - 1) / ds_per_ch) * ds_per_ch;
    const size_t flat_len = pad_per_ch * ch_interleave;

    std::vector<float> flat(flat_len, 0.0f);
    if (in_channels == 1) {
        for (size_t t = 0; t < sample_count_per_ch; ++t) {
            flat[2 * t] = audio_48k[t];
            flat[2 * t + 1] = audio_48k[t];
        }
    } else {
        for (size_t t = 0; t < sample_count_per_ch; ++t) {
            flat[2 * t] = audio_48k[2 * t];
            flat[2 * t + 1] = audio_48k[2 * t + 1];
        }
    }

    const int T_codes = static_cast<int>(flat_len / ds_flat);
    out_frames = T_codes;

    const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(target);
    nn::Context ctx(8 * 1024 * 1024, target);
    ctx.set_compute_policy(policy);
    ggml_context* gctx = ctx.native_handle();

    ggml_tensor* x = ctx.constant<float>("codec.in", {1, static_cast<int64_t>(flat_len)}, nn::data::copy(flat));
    x = patch_encode(gctx, x, 240);
    x = enc[0]->forward(ctx, x, target);
    x = patch_encode(gctx, x, 2);
    x = enc[1]->forward(ctx, x, target);
    x = patch_encode(gctx, x, 2);
    x = enc[2]->forward(ctx, x, target);
    x = patch_encode(gctx, x, 2);
    x = enc[3]->forward(ctx, x, target);
    x = patch_encode(gctx, x, 4); // [768, T_codes]

    ggml_cgraph* graph = ctx.build(x, 8192);
    nn::Workspace local_ws(target);
    nn::Workspace* ws = workspace ? workspace : &local_ws;
    nn::Executor ex(target, ws, policy);
    ex.prepare(ctx, graph);
    ctx.materialize();
    ex.compute(ctx, graph);
    ex.synchronize();

    std::vector<float> latents(static_cast<size_t>(T_codes) * config.code_dim);
    ggml_backend_tensor_get(x, latents.data(), 0, latents.size() * sizeof(float));
    dump_f32(dump_dir, "codec_enc_latents.bin", latents.data(), latents.size());

    std::vector<int32_t> codes;
    quantize_host(latents.data(), T_codes, nq, codes);
    return codes;
}

std::vector<float> MossAudioTokenizerModel::decode_codes(
    const int32_t* codes_t_nq,
    int n_frames,
    int codes_stride_nq,
    int nq,
    bool downmix_mono,
    ggml_backend_t selected_backend,
    nn::Workspace* workspace,
    const std::string& dump_dir
) {
    if (!loaded_ || !host_q_ready_ || !codes_t_nq || n_frames <= 0) return {};
    ggml_backend_t target = selected_backend ? selected_backend : backend_;

    const std::vector<float> latents = dequantize_host(codes_t_nq, n_frames, codes_stride_nq, nq);
    dump_f32(dump_dir, "codec_dec_latents.bin", latents.data(), latents.size());

    const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(target);
    nn::Context ctx(8 * 1024 * 1024, target);
    ctx.set_compute_policy(policy);
    ggml_context* gctx = ctx.native_handle();

    ggml_tensor* x = ctx.constant<float>(
        "codec.lat", {config.code_dim, n_frames}, nn::data::copy(latents));
    x = patch_decode(gctx, x, 4);
    x = dec[0]->forward(ctx, x, target);
    x = patch_decode(gctx, x, 2);
    x = dec[1]->forward(ctx, x, target);
    x = patch_decode(gctx, x, 2);
    x = dec[2]->forward(ctx, x, target);
    x = patch_decode(gctx, x, 2);
    x = dec[3]->forward(ctx, x, target);
    x = patch_decode(gctx, x, 240); // [1, n_frames * 3840]

    ggml_cgraph* graph = ctx.build(x, 8192);
    nn::Workspace local_ws(target);
    nn::Workspace* ws = workspace ? workspace : &local_ws;
    nn::Executor ex(target, ws, policy);
    ex.prepare(ctx, graph);
    ctx.materialize();
    ex.compute(ctx, graph);
    ex.synchronize();

    const size_t flat_n = static_cast<size_t>(ggml_nelements(x));
    std::vector<float> flat(flat_n);
    ggml_backend_tensor_get(x, flat.data(), 0, flat_n * sizeof(float));
    dump_f32(dump_dir, "codec_dec_stereo.bin", flat.data(), flat.size());

    if (!downmix_mono) {
        return flat;
    }
    const size_t frames_out = flat.size() / 2;
    std::vector<float> mono(frames_out);
    for (size_t i = 0; i < frames_out; ++i) {
        mono[i] = 0.5f * (flat[2 * i] + flat[2 * i + 1]);
    }
    return mono;
}

} // namespace moss_tts_nano
