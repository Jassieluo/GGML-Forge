#include "providers/moss_tts_nano/models/audio_tokenizer.h"

#include "gguf.h"
#include "io/fs.h"
#include "io/gguf.h"
#include "io/gguf_metadata.h"
#include "io/load.h"
#include "nn/functional/attention.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/policy.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace moss_tts_nano {
namespace {

void dump_f32(const std::string& dir, const std::string& name, const float* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(io::utf8_to_path(dir));
    std::ofstream f(io::utf8_to_path(dir) / name, std::ios::binary);
    if (f) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

std::vector<float> make_causal_window_mask(int64_t T, int window) {
    std::vector<float> m(static_cast<size_t>(T) * T, -INFINITY);
    for (int64_t q = 0; q < T; ++q) {
        const int64_t k_start = (window > 0) ? std::max<int64_t>(0, q - window + 1) : 0;
        for (int64_t k = k_start; k <= q; ++k) {
            m[static_cast<size_t>(q) * static_cast<size_t>(T) + static_cast<size_t>(k)] = 0.0f;
        }
    }
    return m;
}

tensor::Tensor patch_encode(const tensor::Tensor& x, int patch_size) {
    const int64_t T = x.size(0);
    const int64_t D = x.size(1);
    const int64_t Tp = T / patch_size;
    return x.reshape({Tp, patch_size, D}).transpose(1, 2).reshape({Tp, D * patch_size});
}

tensor::Tensor patch_decode(const tensor::Tensor& x, int patch_size) {
    const int64_t Tp = x.size(0);
    const int64_t Dh = x.size(1);
    const int64_t D = Dh / patch_size;
    return x.reshape({Tp, D, patch_size}).transpose(1, 2).reshape({Tp * patch_size, D});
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

tensor::Tensor CodecTransformerLayer::forward(
    tensor::Context& context,
    const tensor::Tensor& x,
    const tensor::Tensor& pos_tensor,
    const tensor::Tensor& mask) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    ggml_context* ctx = context.native_handle();
    const int64_t T = x.size(0);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    tensor::Tensor h = norm1.forward(context, x);
    tensor::Tensor qkv = in_proj.forward(context, h); // [T, 3 * d_model]
    std::vector<tensor::Tensor> parts = qkv.chunk(3, -1);
    tensor::Tensor q = parts[0].reshape({T, num_heads, head_dim});
    tensor::Tensor k = parts[1].reshape({T, num_heads, head_dim});
    tensor::Tensor v = parts[2].reshape({T, num_heads, head_dim});

    ggml_tensor* q_rope = ggml_rope_ext(
        ctx, q.as_ggml_3d(), pos_tensor.as_ggml_1d(), nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
        0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor* k_rope = ggml_rope_ext(
        ctx, k.as_ggml_3d(), pos_tensor.as_ggml_1d(), nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
        0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    tensor::Tensor Q = tensor::Tensor::from_ggml(context, q_rope, {T, num_heads, head_dim}).transpose(0, 1);
    tensor::Tensor K = tensor::Tensor::from_ggml(context, k_rope, {T, num_heads, head_dim}).transpose(0, 1);
    tensor::Tensor V = v.transpose(0, 1);

    tensor::Tensor att = nn::F::attention(context, Q, K, V, mask, nullptr, scale, -1);
    att = att.transpose(0, 1).contiguous().reshape({T, d_model});
    att = ls1.forward(context, out_proj.forward(context, att));
    tensor::Tensor x1 = x + att;

    tensor::Tensor h2 = norm2.forward(context, x1);
    tensor::Tensor f0 = ffn0.forward(context, h2);
    ggml_tensor* gelu_raw = ggml_gelu_erf(ctx, f0.as_ggml_1d());
    tensor::Tensor f = ffn2.forward(context, tensor::Tensor::from_ggml(context, gelu_raw, f0.shape()));
    f = ls2.forward(context, f);
    return x1 + f;
}

void CodecProjectedTransformer::configure(int num_layers, int d, int heads, int ctx_win, float theta) {
    d_model = d;
    num_heads = heads;
    context_window = ctx_win;
    rope_theta = theta;
    layers.clear();
    layers.reserve(static_cast<size_t>(num_layers));
    for (int i = 0; i < num_layers; ++i) {
        layers.emplace_back(d, heads, ctx_win, theta);
        layers.back().norm1.eps = 1e-5f;
        layers.back().norm2.eps = 1e-5f;
    }
}

tensor::Tensor CodecProjectedTransformer::forward(
    tensor::Context& context, const tensor::Tensor& x) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    const int64_t T = x.size(0);
    tensor::Tensor h = input_proj.forward(context, x); // [T, d_model]

    std::vector<int32_t> pos_vals(static_cast<size_t>(T));
    std::iota(pos_vals.begin(), pos_vals.end(), 0);
    tensor::Tensor pos_t = context.constant<int32_t>("codec.pos", {T}, pos_vals);
    const std::vector<float> mask_vals = make_causal_window_mask(T, context_window);
    tensor::Tensor mask_t = context.constant<float>("codec.mask", {T, T}, mask_vals);

    for (CodecTransformerLayer& layer : layers) {
        h = layer.forward(context, h, pos_t, mask_t);
    }
    return output_proj.forward(context, h);
}

void ResidualLFQ::configure(int n_vq) {
    quantizers.clear();
    quantizers.resize(static_cast<size_t>(n_vq));
    for (RLFQStage& q : quantizers) {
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

    static constexpr int kEncLayers[4] = {4, 2, 2, 4};
    static constexpr int kEncCtx[4] = {1600, 1200, 800, 500};
    for (size_t i = 0; i < 4; ++i) {
        enc[i].configure(kEncLayers[i], 256, 4, kEncCtx[i], config.rope_theta);
    }

    quantizer.configure(config.n_vq);

    static constexpr int kDecLayers[4] = {4, 2, 2, 4};
    static constexpr int kDecCtx[4] = {500, 800, 1200, 1600};
    for (size_t i = 0; i < 4; ++i) {
        dec[i].configure(kDecLayers[i], 256, 4, kDecCtx[i], config.rope_theta);
    }
}

bool MossAudioTokenizerModel::load(
    const std::string& gguf_path,
    ggml_backend_t decode_backend,
    ggml_backend_t encode_backend) {
    if (!decode_backend) return false;
    ggml_backend_t enc_b = encode_backend ? encode_backend : decode_backend;
    try {
        io::GGUFSource source(gguf_path);
        const gguf_context* gctx = source.metadata_context();
        if (gctx) {
            AudioTokenizerConfig cfg = config;
            io::read_u32(gctx, "moss_audio.sample_rate", cfg.sample_rate);
            io::read_u32(gctx, "moss_audio.downsample_rate", cfg.downsample_rate);
            io::read_u32(gctx, "moss_audio.channels", cfg.channels);
            io::read_u32(gctx, "moss_audio.n_vq", cfg.n_vq);
            io::read_u32(gctx, "moss_audio.codebook_size", cfg.codebook_size);
            io::read_u32(gctx, "moss_audio.codebook_dim", cfg.codebook_dim);
            io::read_u32(gctx, "moss_audio.rvq_dim", cfg.rvq_dim);
            io::read_u32(gctx, "moss_audio.code_dim", cfg.code_dim);
            io::read_f32(gctx, "moss_audio.rope_theta", cfg.rope_theta);
            configure(cfg);
        }

        io::LoadResult loaded = io::load_into(*this, source, [&](std::string_view p) {
            return (enc_b != decode_backend && p.rfind("enc", 0) == 0) ? enc_b : decode_backend;
        });
        if (!loaded) {
            std::cerr << "[MOSS AudioTokenizer] load_into failed: " << loaded.error << "\n";
            return false;
        }
        backend_ = decode_backend;
        encode_backend_ = enc_b;

        for (size_t i = 0; i < 4; ++i) {
            enc[i].to(enc_b);
            dec[i].to(decode_backend);
        }
        quantizer.to(decode_backend);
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
    read_param_f32(quantizer.input_proj.weight, q_in_w_);
    read_param_f32(quantizer.input_proj.bias, q_in_b_);
    read_param_f32(quantizer.output_proj.weight, q_out_w_);
    read_param_f32(quantizer.output_proj.bias, q_out_b_);

    host_stages_.resize(quantizer.quantizers.size());
    for (size_t i = 0; i < quantizer.quantizers.size(); ++i) {
        RLFQStage& q = quantizer.quantizers[i];
        HostStage& hs = host_stages_[i];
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
    const float* enc_latents_768_t, int T, int nq, std::vector<int32_t>& out_codes) const {
    const int D_code = config.code_dim;   // 768
    const int D_rvq = config.rvq_dim;     // 512
    const int Dc = config.codebook_dim;   // 8
    const int K = config.codebook_size;   // 1024
    const int eff_nq = std::min(nq, static_cast<int>(host_stages_.size()));

    std::vector<float> x_t(static_cast<size_t>(T) * D_code);
    for (int t = 0; t < T; ++t) {
        std::memcpy(
            x_t.data() + static_cast<size_t>(t) * D_code,
            enc_latents_768_t + static_cast<size_t>(t) * D_code,
            static_cast<size_t>(D_code) * sizeof(float));
    }

    std::vector<float> residual(static_cast<size_t>(T) * D_rvq);
    linear_host_f32(x_t.data(), T, D_code, q_in_w_.data(), q_in_b_.data(), D_rvq, residual.data());

    std::vector<float> quantized(static_cast<size_t>(T) * D_rvq, 0.0f);
    std::vector<float> z_e(static_cast<size_t>(T) * Dc);
    std::vector<float> z_q_cb(static_cast<size_t>(T) * Dc);
    std::vector<float> z_q_out(static_cast<size_t>(T) * D_rvq);
    out_codes.assign(static_cast<size_t>(T) * eff_nq, 0);

    for (int s = 0; s < eff_nq; ++s) {
        const HostStage& hs = host_stages_[static_cast<size_t>(s)];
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
            out_codes[static_cast<size_t>(t) * eff_nq + static_cast<size_t>(s)] = best_k;
            std::memcpy(
                z_q_cb.data() + static_cast<size_t>(t) * Dc,
                hs.cb_raw.data() + static_cast<size_t>(best_k) * Dc,
                static_cast<size_t>(Dc) * sizeof(float));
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
    const int32_t* codes_t_nq, int T, int stride_nq, int nq) const {
    const int D_code = config.code_dim;
    const int D_rvq = config.rvq_dim;
    const int Dc = config.codebook_dim;
    const int K = config.codebook_size;
    const int eff_nq = std::min(nq, static_cast<int>(host_stages_.size()));

    std::vector<float> emb(static_cast<size_t>(T) * D_rvq, 0.0f);
    std::vector<float> z_q_cb(static_cast<size_t>(T) * Dc);
    std::vector<float> z_q_out(static_cast<size_t>(T) * D_rvq);

    for (int s = 0; s < eff_nq; ++s) {
        const HostStage& hs = host_stages_[static_cast<size_t>(s)];
        for (int t = 0; t < T; ++t) {
            int code = codes_t_nq[static_cast<size_t>(t) * stride_nq + s];
            if (code < 0 || code >= K) code = 0;
            std::memcpy(
                z_q_cb.data() + static_cast<size_t>(t) * Dc,
                hs.cb_raw.data() + static_cast<size_t>(code) * Dc,
                static_cast<size_t>(Dc) * sizeof(float));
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
    runtime::Workspace* workspace,
    const std::string& dump_dir) {
    out_frames = 0;
    if (!loaded_ || !host_q_ready_ || !audio_48k || sample_count_per_ch == 0) return {};
    ggml_backend_t target = selected_backend ? selected_backend : (encode_backend_ ? encode_backend_ : backend_);

    const int ch_interleave = config.channels; // 2
    const int ds_per_ch = config.downsample_rate; // 3840 stereo samples/frame @ 48 kHz (12.5 Hz)
    const int ds_flat = ds_per_ch * ch_interleave; // 7680 interleaved scalars/frame
    const size_t pad_per_ch = ((sample_count_per_ch + ds_per_ch - 1) / ds_per_ch) * ds_per_ch;
    const size_t flat_len = pad_per_ch * static_cast<size_t>(ch_interleave);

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

    const int T_codes = static_cast<int>(flat_len / static_cast<size_t>(ds_flat));
    out_frames = T_codes;

    const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(target);
    tensor::Context ctx(target, policy);
    tensor::Tensor x = ctx.constant<float>("codec.in", {static_cast<int64_t>(flat_len), 1}, flat);
    x = patch_encode(x, 240);
    x = enc[0].forward(ctx, x);
    x = patch_encode(x, 2);
    x = enc[1].forward(ctx, x);
    x = patch_encode(x, 2);
    x = enc[2].forward(ctx, x);
    x = patch_encode(x, 2);
    x = enc[3].forward(ctx, x);
    x = patch_encode(x, 4); // [T_codes, 768]

    runtime::Executor ex(target, workspace, policy);
    runtime::Graph graph = ex.build(ctx, x);
    graph.run();

    std::vector<float> latents = graph.read_output<float>(x);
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
    runtime::Workspace* workspace,
    const std::string& dump_dir) {
    if (!loaded_ || !host_q_ready_ || !codes_t_nq || n_frames <= 0) return {};
    ggml_backend_t target = selected_backend ? selected_backend : backend_;

    const std::vector<float> latents = dequantize_host(codes_t_nq, n_frames, codes_stride_nq, nq);
    dump_f32(dump_dir, "codec_dec_latents.bin", latents.data(), latents.size());

    const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(target);
    tensor::Context ctx(target, policy);
    tensor::Tensor x = ctx.constant<float>("codec.lat", {n_frames, config.code_dim}, latents);
    x = patch_decode(x, 4);
    x = dec[0].forward(ctx, x);
    x = patch_decode(x, 2);
    x = dec[1].forward(ctx, x);
    x = patch_decode(x, 2);
    x = dec[2].forward(ctx, x);
    x = patch_decode(x, 2);
    x = dec[3].forward(ctx, x);
    x = patch_decode(x, 240); // [n_frames * 3840, 1]

    runtime::Executor ex(target, workspace, policy);
    runtime::Graph graph = ex.build(ctx, x);
    graph.run();

    std::vector<float> flat = graph.read_output<float>(x);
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
