#include "providers/voxcpm2/models/audio_vae_v2.h"

#include "gguf.h"
#include "io/gguf.h"
#include "io/gguf_metadata.h"
#include "io/load.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/policy.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <span>

namespace voxcpm2 {
namespace {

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

tensor::Tensor CausalResidualUnit::forward(
    tensor::Context& context, const tensor::Tensor& input
) {
    tensor::Tensor h = act1.forward(context, input);
    h = conv1.forward(context, h);
    h = act2.forward(context, h);
    h = conv2.forward(context, h);
    return input + h;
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

tensor::Tensor CausalEncoderBlock::forward(
    tensor::Context& context, const tensor::Tensor& input
) {
    tensor::Tensor h = res1.forward(context, input);
    h = res2.forward(context, h);
    h = res3.forward(context, h);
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

    blocks.resize(cfg.encoder_rates.size());
    int d = cfg.encoder_dim;
    for (size_t i = 0; i < cfg.encoder_rates.size(); ++i) {
        const int stride = cfg.encoder_rates[i];
        const int in_dim = d;
        d *= 2;
        blocks[i].configure(stride, in_dim, cfg.depthwise);
    }

    fc_mu.left_pad = 2;
    fc_mu.conv.stride = 1;
    fc_mu.conv.padding = 0;
    fc_mu.conv.dilation = 1;
    fc_mu.conv.groups = 1;
    fc_mu.conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

tensor::Tensor AudioVAECausalEncoder::forward(
    tensor::Context& context, const tensor::Tensor& audio_c_l
) {
    tensor::Tensor h = conv_in.forward(context, audio_c_l);
    for (size_t i = 0; i < blocks.size(); ++i) {
        h = blocks[i].forward(context, h);
    }
    return fc_mu.forward(context, h);
}

tensor::Tensor SampleRateCondLayer::forward(
    tensor::Context& context, const tensor::Tensor& input, const tensor::Tensor& sr_idx_tensor
) {
    const int64_t C = input.size(0);
    const tensor::Tensor sc = scale_embed.forward(context, sr_idx_tensor).reshape({C, 1});
    const tensor::Tensor bs = bias_embed.forward(context, sr_idx_tensor).reshape({C, 1});
    ggml_context* ctx = context.native_handle();
    ggml_tensor* scaled = ggml_mul(ctx, input.as_ggml_2d(), sc.as_ggml_2d());
    ggml_tensor* shifted = ggml_add(ctx, scaled, bs.as_ggml_2d());
    return tensor::Tensor::from_ggml(context, shifted, input.shape());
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

tensor::Tensor CausalDecoderBlock::forward(
    tensor::Context& context, const tensor::Tensor& input
) {
    tensor::Tensor h = act.forward(context, input);
    h = upconv.forward(context, h);
    h = res1.forward(context, h);
    h = res2.forward(context, h);
    return res3.forward(context, h);
}

void AudioVAECausalDecoder::configure(const AudioVAEV2Config& cfg) {
    if (cfg.depthwise) {
        conv_in.reset();
        conv_in_dw.emplace(nn::CausalConv1d::fixed_pad, 1, 1, cfg.latent_dim, 6);
        conv_in_dw->conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        conv_in_pw.emplace(nn::CausalConv1d::fixed_pad, 1, 1, 1, 0);
        conv_in_pw->conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    } else {
        conv_in_dw.reset();
        conv_in_pw.reset();
        conv_in.emplace(nn::CausalConv1d::fixed_pad, 1, 1, 1, 6);
        conv_in->conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    }

    const size_t n_blocks = cfg.decoder_rates.size();
    blocks.resize(n_blocks);
    const bool has_sr_cond = !cfg.sr_bin_boundaries.empty();
    sr_cond.resize(has_sr_cond ? n_blocks : 0);

    int dim = cfg.decoder_dim;
    for (size_t i = 0; i < n_blocks; ++i) {
        const int stride = cfg.decoder_rates[i];
        const int out_dim = dim / 2;
        if (has_sr_cond) {
            sr_cond[i].in_dim = dim;
        }
        blocks[i].configure(stride, out_dim, cfg.depthwise);
        dim = out_dim;
    }

    conv_out = nn::CausalConv1d(nn::CausalConv1d::fixed_pad, 1, 1, 1, 6);
    conv_out.conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

tensor::Tensor AudioVAECausalDecoder::forward(
    tensor::Context& context,
    const tensor::Tensor& latents_c_l,
    const tensor::Tensor& sr_idx_tensor
) {
    tensor::Tensor h;
    if (conv_in_dw && conv_in_pw) {
        h = conv_in_dw->forward(context, latents_c_l);
        h = conv_in_pw->forward(context, h);
    } else if (conv_in) {
        h = conv_in->forward(context, latents_c_l);
    }

    for (size_t i = 0; i < blocks.size(); ++i) {
        if (!sr_cond.empty() && sr_idx_tensor.defined()) {
            h = sr_cond[i].forward(context, h, sr_idx_tensor);
        }
        h = blocks[i].forward(context, h);
    }

    h = snake_out.forward(context, h);
    h = conv_out.forward(context, h);
    return h.tanh();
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

    encoder.configure(config);
    decoder.configure(config);

    // Decoder latent-level upsampler (blocks.0.upconv, 33.5M params) stays high-SNR at Q4_K,
    // while encoder blocks remain Q6_K/Q8_0 so reference latent fidelity stays >31 dB.
    if (!decoder.blocks.empty()) {
        decoder.blocks[0].upconv.conv.weight.set_sensitivity(nn::Parameter::Sensitivity::low);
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
        io::GGUFSource source(path);
        const gguf_context* gctx = source.metadata_context();
        if (gctx) {
            AudioVAEV2Config cfg = config;
            io::read_u32(gctx, "voxcpm2.vae.encoder_dim", cfg.encoder_dim);
            io::read_i32_array(gctx, "voxcpm2.vae.encoder_rates", cfg.encoder_rates);
            io::read_u32(gctx, "voxcpm2.vae.latent_dim", cfg.latent_dim);
            io::read_u32(gctx, "voxcpm2.vae.decoder_dim", cfg.decoder_dim);
            io::read_i32_array(gctx, "voxcpm2.vae.decoder_rates", cfg.decoder_rates);
            io::read_bool(gctx, "voxcpm2.vae.depthwise", cfg.depthwise);
            io::read_u32(gctx, "voxcpm2.vae.sample_rate", cfg.sample_rate);
            io::read_u32(gctx, "voxcpm2.vae.out_sample_rate", cfg.out_sample_rate);
            const int64_t sr_b_idx = gguf_find_key(gctx, "voxcpm2.vae.sr_bin_boundaries");
            if (sr_b_idx >= 0) {
                cfg.sr_bin_boundaries.clear();
                io::read_i32_array(gctx, "voxcpm2.vae.sr_bin_boundaries", cfg.sr_bin_boundaries);
            }
            configure(cfg);
        }

        const io::LoadResult loaded = io::load_into(
            *this, source, [&](std::string_view p) {
                return (enc_b != target_backend && p.rfind("encoder.", 0) == 0) ? enc_b : target_backend;
            });
        if (!loaded) {
            std::cerr << "[VoxCPM2 AudioVAE] failed to load parameters from: " << path
                      << " (" << loaded.error << ")\n";
            return false;
        }
        this->set_backend(target_backend);
        encoder.set_backend(enc_b);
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
    runtime::Workspace* workspace
) {
    out_frames = 0;
    ggml_backend_t b = selected_backend ? selected_backend : (encoder_backend_ ? encoder_backend_ : backend());
    if (!b || !audio_16k || sample_count == 0) return {};

    const size_t align = static_cast<size_t>(std::max(1, align_samples));
    const size_t rem = sample_count % align;
    const size_t padded_samples = rem == 0 ? sample_count : (sample_count + (align - rem));
    std::vector<float> padded(padded_samples, 0.0f);
    std::memcpy(padded.data(), audio_16k, sample_count * sizeof(float));

    runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(b);
    policy.activation_type = GGML_TYPE_F32;
    tensor::Context ctx(b, policy);
    tensor::Context::BackendGuard guard = ctx.use_backend(b);

    const tensor::Tensor wav_t = ctx.constant<float>(
        "vae.enc.audio", {1, static_cast<int64_t>(padded_samples)},
        std::span<const float>(padded));
    const tensor::Tensor mu_c_l = encoder.forward(ctx, wav_t);           // [D, T_frames]
    const tensor::Tensor mu_t_d = mu_c_l.transpose(0, 1).contiguous();   // [T_frames, D]

    runtime::Executor executor(b, workspace, policy);
    runtime::Graph graph = executor.build(ctx, mu_t_d);
    graph.run();

    out_frames = static_cast<int>(mu_t_d.size(0));
    return graph.read_output<float>(mu_t_d);
}

std::vector<float> AudioVAEV2::decode(
    const float* latents,
    int n_frames,
    int out_sample_rate,
    ggml_backend_t selected_backend,
    runtime::Workspace* workspace,
    int chunk_frames,
    int left_context_frames
) {
    ggml_backend_t b = selected_backend ? selected_backend : backend();
    if (!b || !latents || n_frames <= 0) return {};

    const int D = config.latent_dim;
    const int hop = config.decode_hop_length;
    const int sr = out_sample_rate > 0 ? out_sample_rate : config.out_sample_rate;
    const int sr_idx = bucketize_sr(sr, config.sr_bin_boundaries);
    const int step = std::max(1, chunk_frames);
    const int lctx = std::max(0, left_context_frames);

    runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(b);
    policy.activation_type = GGML_TYPE_F32;

    std::vector<float> out_wav;
    out_wav.reserve(static_cast<size_t>(n_frames) * hop);

    int start = 0;
    while (start < n_frames) {
        const int end = std::min(start + step, n_frames);
        const int ctx_frames = std::min(start, lctx);
        const int chunk_start = start - ctx_frames;
        const int total_frames = end - chunk_start;

        tensor::Context ctx(b, policy);
        const tensor::Tensor z_in = ctx.constant<float>(
            "vae.dec.z", {total_frames, D},
            std::span<const float>(
                latents + static_cast<size_t>(chunk_start) * D,
                static_cast<size_t>(total_frames) * D));
        const tensor::Tensor z_c_l = z_in.transpose(0, 1).contiguous(); // [D, total_frames]

        tensor::Tensor sr_t;
        if (!config.sr_bin_boundaries.empty()) {
            const int32_t sr_val = sr_idx;
            sr_t = ctx.constant<int32_t>("vae.dec.sr_idx", {1}, std::span<const int32_t>(&sr_val, 1));
        }

        const tensor::Tensor wav_t = decoder.forward(ctx, z_c_l, sr_t);
        runtime::Executor executor(b, workspace, policy);
        runtime::Graph graph = executor.build(ctx, wav_t);
        graph.run();

        const std::vector<float> chunk_wav = graph.read_output<float>(wav_t);
        const int64_t total_samples = static_cast<int64_t>(chunk_wav.size());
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
