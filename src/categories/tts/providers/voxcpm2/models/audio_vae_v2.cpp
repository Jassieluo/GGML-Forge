#include "providers/voxcpm2/models/audio_vae_v2.h"

#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>

namespace voxcpm2 {
namespace {

bool read_vae_u32(const gguf_context* ctx, const char* key, int& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_UINT32) {
        out = static_cast<int>(gguf_get_val_u32(ctx, idx));
        return true;
    }
    if (t == GGUF_TYPE_INT32) {
        out = gguf_get_val_i32(ctx, idx);
        return true;
    }
    return false;
}

bool read_vae_bool(const gguf_context* ctx, const char* key, bool& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_BOOL) return false;
    out = gguf_get_val_bool(ctx, idx);
    return true;
}

void read_vae_i32_array(const gguf_context* ctx, const char* key, std::vector<int>& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_ARRAY) return;
    const gguf_type at = gguf_get_arr_type(ctx, idx);
    const size_t n = gguf_get_arr_n(ctx, idx);
    const void* data = gguf_get_arr_data(ctx, idx);
    std::vector<int> parsed(n);
    if (at == GGUF_TYPE_INT32) {
        std::memcpy(parsed.data(), data, n * sizeof(int32_t));
    } else if (at == GGUF_TYPE_UINT32) {
        const auto* u = static_cast<const uint32_t*>(data);
        for (size_t i = 0; i < n; ++i) parsed[i] = static_cast<int>(u[i]);
    } else {
        return;
    }
    out = std::move(parsed);
}

int bucketize_sr(int sr, const std::vector<int>& boundaries) {
    int idx = 0;
    for (int b : boundaries) {
        if (sr > b) {
            ++idx;
        }
    }
    return idx;
}

} // namespace

void CausalResidualUnit::configure(int dilation, int groups) {
    conv1.left_pad = 6 * dilation;
    conv1.conv.stride = 1;
    conv1.conv.padding = 0;
    conv1.conv.dilation = dilation;
    conv1.conv.groups = groups;

    conv2.left_pad = 0;
    conv2.conv.stride = 1;
    conv2.conv.padding = 0;
    conv2.conv.dilation = 1;
    conv2.conv.groups = 1;
}

ggml_tensor* CausalResidualUnit::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    (void)selected_backend;
    ggml_tensor* h = act1.forward(context, input);
    h = conv1.forward(context, h);
    h = act2.forward(context, h);
    h = conv2.forward(context, h);
    return ggml_add(context.native_handle(), input, h);
}

void CausalEncoderBlock::configure(int stride, int in_dim, bool depthwise) {
    const int groups = depthwise ? in_dim : 1;
    res1.configure(1, groups);
    res2.configure(3, groups);
    res3.configure(9, groups);

    downconv.left_pad = stride;
    downconv.conv.stride = stride;
    downconv.conv.padding = 0;
    downconv.conv.dilation = 1;
    downconv.conv.groups = 1;
}

ggml_tensor* CausalEncoderBlock::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_tensor* h = res1.forward(context, input, selected_backend);
    h = res2.forward(context, h, selected_backend);
    h = res3.forward(context, h, selected_backend);
    h = act.forward(context, h);
    return downconv.forward(context, h);
}

void AudioVAECausalEncoder::configure(const AudioVAEV2Config& cfg) {
    conv_in.left_pad = 6;
    conv_in.conv.stride = 1;
    conv_in.conv.padding = 0;
    conv_in.conv.dilation = 1;
    conv_in.conv.groups = 1;
    conv_in.conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

    blocks.clear();
    int d = cfg.encoder_dim;
    for (int stride : cfg.encoder_rates) {
        const int in_dim = d;
        d *= 2;
        auto& blk = blocks.emplace_back();
        blk.configure(stride, in_dim, cfg.depthwise);
    }

    fc_mu.left_pad = 2;
    fc_mu.conv.stride = 1;
    fc_mu.conv.padding = 0;
    fc_mu.conv.dilation = 1;
    fc_mu.conv.groups = 1;
    fc_mu.conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

ggml_tensor* AudioVAECausalEncoder::forward(
    nn::Context& context, ggml_tensor* audio_lcn, ggml_backend_t selected_backend
) {
    ggml_tensor* h = conv_in.forward(context, audio_lcn);
    for (size_t i = 0; i < blocks.size(); ++i) {
        h = blocks[i].forward(context, h, selected_backend);
    }
    return fc_mu.forward(context, h);
}

ggml_tensor* SampleRateCondLayer::forward(
    nn::Context& context, ggml_tensor* input, ggml_tensor* sr_idx_tensor
) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* sc = scale_embed.forward(context, sr_idx_tensor); // [in_dim, 1]
    ggml_tensor* bs = bias_embed.forward(context, sr_idx_tensor);  // [in_dim, 1]
    const int64_t C = input->ne[1];
    sc = ggml_reshape_2d(ctx, sc, 1, C);
    bs = ggml_reshape_2d(ctx, bs, 1, C);
    return ggml_add(ctx, ggml_mul(ctx, input, sc), bs);
}

void CausalDecoderBlock::configure(int stride, int out_dim, bool depthwise) {
    upconv.right_trim = stride;
    upconv.conv.stride = stride;
    upconv.conv.padding = 0;
    upconv.conv.dilation = 1;
    upconv.conv.groups = 1;

    const int groups = depthwise ? out_dim : 1;
    res1.configure(1, groups);
    res2.configure(3, groups);
    res3.configure(9, groups);
}

ggml_tensor* CausalDecoderBlock::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_tensor* h = act.forward(context, input);
    h = upconv.forward(context, h);
    h = res1.forward(context, h, selected_backend);
    h = res2.forward(context, h, selected_backend);
    return res3.forward(context, h, selected_backend);
}

void AudioVAECausalDecoder::configure(const AudioVAEV2Config& cfg) {
    clear_submodules();
    conv_in = nullptr;
    conv_in_dw = nullptr;
    conv_in_pw = nullptr;
    sr_cond = nullptr;

    if (cfg.depthwise) {
        conv_in_dw = &submodule<nn::CausalConv1d>(
            "conv_in_dw", nn::CausalConv1d::fixed_pad, 1, 1, cfg.latent_dim, 6);
        conv_in_dw->conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        conv_in_pw = &submodule<nn::CausalConv1d>(
            "conv_in_pw", nn::CausalConv1d::fixed_pad, 1, 1, 1, 0);
        conv_in_pw->conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    } else {
        conv_in = &submodule<nn::CausalConv1d>(
            "conv_in", nn::CausalConv1d::fixed_pad, 1, 1, 1, 6);
        conv_in->conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    }

    blocks = &submodule<nn::ModuleList<CausalDecoderBlock>>("blocks");
    blocks->clear();
    const bool has_sr_cond = !cfg.sr_bin_boundaries.empty();
    if (has_sr_cond) {
        sr_cond = &submodule<nn::ModuleList<SampleRateCondLayer>>("sr_cond");
        sr_cond->clear();
    }

    int dim = cfg.decoder_dim;
    for (int stride : cfg.decoder_rates) {
        const int out_dim = dim / 2;
        if (has_sr_cond) {
            auto& cond = sr_cond->emplace_back();
            cond.in_dim = dim;
        }
        auto& blk = blocks->emplace_back();
        blk.configure(stride, out_dim, cfg.depthwise);
        dim = out_dim;
    }

    snake_out = &submodule<nn::SnakeBeta>("snake_out");
    conv_out = &submodule<nn::CausalConv1d>(
        "conv_out", nn::CausalConv1d::fixed_pad, 1, 1, 1, 6);
    conv_out->conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

ggml_tensor* AudioVAECausalDecoder::forward(
    nn::Context& context,
    ggml_tensor* latents_lcn,
    ggml_tensor* sr_idx_tensor,
    ggml_backend_t selected_backend
) {
    ggml_tensor* h = nullptr;
    if (conv_in_dw && conv_in_pw) {
        h = conv_in_dw->forward(context, latents_lcn);
        h = conv_in_pw->forward(context, h);
    } else {
        h = conv_in->forward(context, latents_lcn);
    }

    for (size_t i = 0; i < blocks->size(); ++i) {
        if (sr_cond && sr_idx_tensor) {
            h = (*sr_cond)[i].forward(context, h, sr_idx_tensor);
        }
        h = (*blocks)[i].forward(context, h, selected_backend);
    }

    h = snake_out->forward(context, h);
    h = conv_out->forward(context, h);
    return ggml_tanh(context.native_handle(), h);
}

AudioVAEV2::AudioVAEV2() {
    configure(config);
}

AudioVAEV2::AudioVAEV2(const AudioVAEV2Config& cfg) {
    configure(cfg);
}

void AudioVAEV2::configure(const AudioVAEV2Config& cfg) {
    config = cfg;
    config.encode_hop_length = 1;
    for (int r : config.encoder_rates) config.encode_hop_length *= r;
    config.decode_hop_length = 1;
    for (int r : config.decoder_rates) config.decode_hop_length *= r;

    clear_submodules();
    encoder = &submodule<AudioVAECausalEncoder>("encoder");
    decoder = &submodule<AudioVAECausalDecoder>("decoder");
    encoder->configure(config);
    decoder->configure(config);

    // Decoder latent-level upsampler (blocks.0.upconv, 33.5M params) stays high-SNR at Q4_K,
    // while encoder blocks remain Q6_K/Q8_0 so reference latent fidelity stays >31 dB.
    if (decoder->blocks && !decoder->blocks->empty()) {
        (*decoder->blocks)[0].upconv.conv.weight.set_sensitivity(nn::Parameter::Sensitivity::low);
    }
}

bool AudioVAEV2::load(
    const std::string& path,
    ggml_backend_t target_backend,
    ggml_backend_t encoder_backend
) {
    if (!target_backend) return false;
    ggml_backend_t enc_b = encoder_backend ? encoder_backend : target_backend;
    encoder_backend_ = enc_b;
    try {
        nn::io::GGUFSource source(path);
        const gguf_context* gctx = source.metadata_context();
        if (gctx) {
            AudioVAEV2Config cfg = config;
            read_vae_u32(gctx, "voxcpm2.vae.encoder_dim", cfg.encoder_dim);
            read_vae_i32_array(gctx, "voxcpm2.vae.encoder_rates", cfg.encoder_rates);
            read_vae_u32(gctx, "voxcpm2.vae.latent_dim", cfg.latent_dim);
            read_vae_u32(gctx, "voxcpm2.vae.decoder_dim", cfg.decoder_dim);
            read_vae_i32_array(gctx, "voxcpm2.vae.decoder_rates", cfg.decoder_rates);
            read_vae_bool(gctx, "voxcpm2.vae.depthwise", cfg.depthwise);
            read_vae_u32(gctx, "voxcpm2.vae.sample_rate", cfg.sample_rate);
            read_vae_u32(gctx, "voxcpm2.vae.out_sample_rate", cfg.out_sample_rate);
            const int64_t sr_b_idx = gguf_find_key(gctx, "voxcpm2.vae.sr_bin_boundaries");
            if (sr_b_idx >= 0) {
                cfg.sr_bin_boundaries.clear();
                read_vae_i32_array(gctx, "voxcpm2.vae.sr_bin_boundaries", cfg.sr_bin_boundaries);
            }
            configure(cfg);
        }

        nn::io::LoadResult loaded = nn::io::load_into(
            *this, source, [&](std::string_view p) {
                return (enc_b != target_backend && p.rfind("encoder.", 0) == 0) ? enc_b : target_backend;
            });
        if (!loaded) {
            std::cerr << "[VoxCPM2 AudioVAE] failed to load parameters from: " << path
                      << " (" << loaded.error << ")\n";
            return false;
        }
        this->to(target_backend);
        if (encoder) encoder->to(enc_b);
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[VoxCPM2 AudioVAE] load exception: " << e.what() << "\n";
        return false;
    }
}

std::vector<float> AudioVAEV2::encode(
    const float* audio_16k,
    size_t sample_count,
    int& out_frames,
    int align_samples,
    ggml_backend_t selected_backend,
    nn::Workspace* workspace
) {
    out_frames = 0;
    ggml_backend_t b = selected_backend ? selected_backend : (encoder_backend_ ? encoder_backend_ : backend);
    if (!b || !audio_16k || sample_count == 0) return {};

    const size_t align = static_cast<size_t>(std::max(1, align_samples));
    const size_t rem = sample_count % align;
    const size_t padded_samples = rem == 0 ? sample_count : (sample_count + (align - rem));
    std::vector<float> padded(padded_samples, 0.0f);
    std::memcpy(padded.data(), audio_16k, sample_count * sizeof(float));

    nn::ComputePolicy policy = nn::ComputePolicy::for_backend(b);
    policy.activation_type = GGML_TYPE_F32;
    nn::Context ctx(16 * 1024 * 1024, b);
    ctx.set_compute_policy(policy);
    ggml_context* gctx = ctx.native_handle();

    ggml_tensor* wav_t = ctx.constant<float>(
        "vae.enc.audio", {static_cast<int64_t>(padded_samples), 1},
        nn::data::copy(padded.data(), padded_samples));
    ggml_tensor* mu_lcn = encoder->forward(ctx, wav_t, b);                 // [T_frames, D]
    ggml_tensor* mu_ct = ggml_cont(gctx, ggml_transpose(gctx, mu_lcn));   // [D, T_frames]

    ggml_cgraph* graph = ctx.build(mu_ct);
    nn::Executor executor(b, workspace, policy);
    executor.prepare(ctx, graph);
    ctx.materialize();
    executor.compute(ctx, graph);
    executor.synchronize();

    const int frames = static_cast<int>(mu_ct->ne[1]);
    const int dim = static_cast<int>(mu_ct->ne[0]);
    std::vector<float> out(static_cast<size_t>(frames) * dim);
    ggml_backend_tensor_get(mu_ct, out.data(), 0, out.size() * sizeof(float));
    out_frames = frames;
    return out;
}

std::vector<float> AudioVAEV2::decode(
    const float* latents,
    int n_frames,
    int out_sample_rate,
    ggml_backend_t selected_backend,
    nn::Workspace* workspace,
    int chunk_frames,
    int left_context_frames
) {
    ggml_backend_t b = selected_backend ? selected_backend : backend;
    if (!b || !latents || n_frames <= 0) return {};

    const int D = config.latent_dim;
    const int hop = config.decode_hop_length;
    const int sr = out_sample_rate > 0 ? out_sample_rate : config.out_sample_rate;
    const int sr_idx = bucketize_sr(sr, config.sr_bin_boundaries);
    const int step = std::max(1, chunk_frames);
    const int lctx = std::max(0, left_context_frames);

    nn::ComputePolicy policy = nn::ComputePolicy::for_backend(b);
    policy.activation_type = GGML_TYPE_F32;

    std::vector<float> out_wav;
    out_wav.reserve(static_cast<size_t>(n_frames) * hop);

    int start = 0;
    while (start < n_frames) {
        const int end = std::min(start + step, n_frames);
        const int ctx_frames = std::min(start, lctx);
        const int chunk_start = start - ctx_frames;
        const int total_frames = end - chunk_start;

        nn::Context ctx(16 * 1024 * 1024, b);
        ctx.set_compute_policy(policy);
        ggml_context* gctx = ctx.native_handle();

        ggml_tensor* z_in = ctx.constant<float>(
            "vae.dec.z", {D, total_frames},
            nn::data::copy(latents + static_cast<size_t>(chunk_start) * D,
                           static_cast<size_t>(total_frames) * D));
        ggml_tensor* z_lcn = ggml_cont(gctx, ggml_transpose(gctx, z_in)); // [total_frames, D]

        ggml_tensor* sr_t = nullptr;
        if (!config.sr_bin_boundaries.empty()) {
            const int32_t sr_val = sr_idx;
            sr_t = ctx.constant<int32_t>("vae.dec.sr_idx", {1}, nn::data::copy(&sr_val, 1));
        }

        ggml_tensor* wav_t = decoder->forward(ctx, z_lcn, sr_t, b);
        ggml_cgraph* graph = ctx.build(wav_t);

        nn::Executor executor(b, workspace, policy);
        executor.prepare(ctx, graph);
        ctx.materialize();
        executor.compute(ctx, graph);
        executor.synchronize();

        const int64_t total_samples = ggml_nelements(wav_t);
        std::vector<float> chunk_wav(static_cast<size_t>(total_samples));
        ggml_backend_tensor_get(wav_t, chunk_wav.data(), 0, chunk_wav.size() * sizeof(float));

        const int64_t trim_left = static_cast<int64_t>(ctx_frames) * hop;
        const int64_t keep_samples = static_cast<int64_t>(end - start) * hop;
        if (trim_left < total_samples) {
            const int64_t avail = total_samples - trim_left;
            const int64_t n_copy = std::min(avail, keep_samples);
            out_wav.insert(out_wav.end(), chunk_wav.begin() + trim_left, chunk_wav.begin() + trim_left + n_copy);
        }

        start = end;
    }

    return out_wav;
}

} // namespace voxcpm2
