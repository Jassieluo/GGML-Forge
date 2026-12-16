#ifdef _WIN32
#define _USE_MATH_DEFINES
#endif
#include "models/speaker_encoder.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <iostream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace qwen3_tts {
namespace {

void fft_radix2_inplace(std::vector<std::complex<float>>& x) {
    const int n = static_cast<int>(x.size());
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        const float ang = -2.0f * static_cast<float>(M_PI) / static_cast<float>(len);
        const std::complex<float> wlen(std::cos(ang), std::sin(ang));
        for (int i = 0; i < n; i += len) {
            std::complex<float> w(1.0f, 0.0f);
            for (int j = 0; j < len / 2; ++j) {
                const std::complex<float> u = x[i + j];
                const std::complex<float> v = x[i + j + len / 2] * w;
                x[i + j] = u + v;
                x[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

double hz_to_slaney_mel(double freq) {
    constexpr double f_sp = 200.0 / 3.0;
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = min_log_hz / f_sp; // 15.0
    const double logstep = std::log(6.4) / 27.0;
    if (freq >= min_log_hz) {
        return min_log_mel + std::log(freq / min_log_hz) / logstep;
    }
    return freq / f_sp;
}

double slaney_mel_to_hz(double mel) {
    constexpr double f_sp = 200.0 / 3.0;
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    if (mel >= min_log_mel) {
        return min_log_hz * std::exp(logstep * (mel - min_log_mel));
    }
    return f_sp * mel;
}

ggml_tensor* reflect_pad_1d_symmetric(
    nn::Context& context,
    ggml_tensor* input,
    int pad,
    ggml_backend_t target
) {
    if (pad <= 0) return input;
    const int64_t len = input->ne[0];
    // ops_pad_mode::reflect requires pad < input_size; zero-pad first if extremely short.
    ggml_tensor* cur = input;
    int64_t cur_len = len;
    if (cur_len <= pad) {
        ggml_ops_ext::ops_pad_nd_config zcfg;
        zcfg.spatial_dims = 1;
        zcfg.input_size[0] = static_cast<int32_t>(cur_len);
        zcfg.padding_before[0] = 0;
        zcfg.padding_after[0] = static_cast<int32_t>(pad - cur_len + 1);
        zcfg.mode = ggml_ops_ext::ops_pad_mode::constant;
        cur = nn::functional::pad1d(context.native_handle(), cur, zcfg, target);
        cur_len = cur->ne[0];
    }
    ggml_ops_ext::ops_pad_nd_config rcfg;
    rcfg.spatial_dims = 1;
    rcfg.input_size[0] = static_cast<int32_t>(cur_len);
    rcfg.padding_before[0] = pad;
    rcfg.padding_after[0] = pad;
    rcfg.mode = ggml_ops_ext::ops_pad_mode::reflect;
    return nn::functional::pad1d(context.native_handle(), cur, rcfg, target);
}

} // namespace

std::vector<float> compute_speaker_mel(
    const float* audio_24k,
    size_t sample_count,
    int& out_frames
) {
    out_frames = 0;
    if (!audio_24k || sample_count < 2) return {};

    constexpr int n_fft = 1024;
    constexpr int num_mels = 128;
    constexpr int sr = 24000;
    constexpr int hop_size = 256;
    constexpr int win_size = 1024;
    constexpr double fmin = 0.0;
    constexpr double fmax = 12000.0;
    constexpr int pad = (n_fft - hop_size) / 2; // 384

    std::vector<float> padded(sample_count + 2 * pad);
    for (int i = 0; i < pad; ++i) {
        const size_t src = std::min(static_cast<size_t>(i + 1), sample_count - 1);
        padded[pad - 1 - i] = audio_24k[src];
    }
    std::memcpy(padded.data() + pad, audio_24k, sample_count * sizeof(float));
    for (int i = 0; i < pad; ++i) {
        const int64_t idx = std::max<int64_t>(0, static_cast<int64_t>(sample_count) - 2 - i);
        padded[pad + sample_count + i] = audio_24k[idx];
    }

    const int n_frames = static_cast<int>((padded.size() - n_fft) / hop_size) + 1;
    if (n_frames <= 0) return {};

    std::vector<float> window(win_size);
    for (int i = 0; i < win_size; ++i) {
        window[i] = 0.5f * (1.0f - std::cos(2.0f * static_cast<float>(M_PI) * i / win_size));
    }

    constexpr int n_bins = n_fft / 2 + 1; // 513
    std::vector<double> mel_points(num_mels + 2);
    const double mel_low = hz_to_slaney_mel(fmin);
    const double mel_high = hz_to_slaney_mel(fmax);
    for (int i = 0; i < num_mels + 2; ++i) {
        const double m = mel_low + (mel_high - mel_low) * static_cast<double>(i) / (num_mels + 1);
        mel_points[i] = slaney_mel_to_hz(m);
    }

    std::vector<float> mel_basis(static_cast<size_t>(num_mels) * n_bins, 0.0f);
    for (int m = 0; m < num_mels; ++m) {
        const double left_f = mel_points[m];
        const double center_f = mel_points[m + 1];
        const double right_f = mel_points[m + 2];
        const double enorm = 2.0 / (right_f - left_f);
        for (int k = 0; k < n_bins; ++k) {
            const double fft_f = static_cast<double>(k) * sr / n_fft;
            const double up = (fft_f - left_f) / (center_f - left_f);
            const double down = (right_f - fft_f) / (right_f - center_f);
            const double w = std::max(0.0, std::min(up, down)) * enorm;
            mel_basis[static_cast<size_t>(m) * n_bins + k] = static_cast<float>(w);
        }
    }

    // Output stored as GGML [n_frames, num_mels] so ne[0] = n_frames (L), ne[1] = 128 (C).
    std::vector<float> mel_out(static_cast<size_t>(num_mels) * n_frames);
    std::vector<std::complex<float>> fft_buf(n_fft);
    std::vector<float> mag(n_bins);

    for (int t = 0; t < n_frames; ++t) {
        const size_t offset = static_cast<size_t>(t) * hop_size;
        for (int i = 0; i < n_fft; ++i) {
            fft_buf[i] = std::complex<float>(padded[offset + i] * window[i], 0.0f);
        }
        fft_radix2_inplace(fft_buf);
        for (int k = 0; k < n_bins; ++k) {
            const float re = fft_buf[k].real();
            const float im = fft_buf[k].imag();
            mag[k] = std::sqrt(re * re + im * im + 1e-9f);
        }
        for (int m = 0; m < num_mels; ++m) {
            const float* row = mel_basis.data() + static_cast<size_t>(m) * n_bins;
            double acc = 0.0;
            for (int k = 0; k < n_bins; ++k) {
                acc += static_cast<double>(row[k]) * static_cast<double>(mag[k]);
            }
            const double clipped = std::max(acc, 1e-5);
            mel_out[static_cast<size_t>(m) * n_frames + t] = static_cast<float>(std::log(clipped));
        }
    }

    out_frames = n_frames;
    return mel_out;
}

ggml_tensor* TimeDelayNetBlock::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_backend_t target = selected_backend ? selected_backend : backend;
    const int pad = ((kernel_size - 1) * dilation) / 2;
    ggml_tensor* padded = reflect_pad_1d_symmetric(context, input, pad, target);
    ggml_tensor* out = conv1d_lcn_forward(context, conv, padded, target);
    return ggml_relu(context.native_handle(), out);
}

Res2NetBlock::Res2NetBlock(int scale_val, int kernel_size, int dilation) : scale(scale_val) {
    for (int i = 0; i < scale_val - 1; ++i) {
        blocks.emplace_back(kernel_size, dilation);
    }
}

ggml_tensor* Res2NetBlock::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    const int64_t len = input->ne[0];
    const int64_t channels = input->ne[1];
    const int64_t chunk_ch = channels / scale;

    std::vector<ggml_tensor*> chunks;
    chunks.reserve(scale);
    for (int i = 0; i < scale; ++i) {
        ggml_tensor* part = ggml_view_3d(
            ctx, input, len, chunk_ch, input->ne[2],
            input->nb[1], input->nb[2], static_cast<size_t>(i) * chunk_ch * input->nb[1]);
        part = ggml_cont(ctx, part);
        if (i == 0) {
            chunks.push_back(part);
        } else if (i == 1) {
            chunks.push_back(blocks[0].forward(context, part, selected_backend));
        } else {
            ggml_tensor* added = ggml_add(ctx, part, chunks.back());
            chunks.push_back(blocks[i - 1].forward(context, added, selected_backend));
        }
    }

    ggml_tensor* out = chunks[0];
    for (int i = 1; i < scale; ++i) {
        out = ggml_concat(ctx, out, chunks[i], 1);
    }
    return out;
}

ggml_tensor* SqueezeExcitationBlock::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = selected_backend ? selected_backend : backend;

    // Mean over time (ne[0]): [L, C, N] -> [1, C, N]
    ggml_tensor* s = ggml_mean(ctx, input);
    s = conv1d_lcn_forward(context, conv1, s, target);
    s = ggml_relu(ctx, s);
    s = conv1d_lcn_forward(context, conv2, s, target);
    s = ggml_sigmoid(ctx, s);
    return ggml_mul(ctx, input, s);
}

SqueezeExcitationRes2NetBlock::SqueezeExcitationRes2NetBlock(int scale, int kernel_size, int dilation) {
    res2net_block.scale = scale;
    res2net_block.blocks.clear();
    for (int i = 0; i < scale - 1; ++i) {
        res2net_block.blocks.emplace_back(kernel_size, dilation);
    }
}

ggml_tensor* SqueezeExcitationRes2NetBlock::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_tensor* h = tdnn1.forward(context, input, selected_backend);
    h = res2net_block.forward(context, h, selected_backend);
    h = tdnn2.forward(context, h, selected_backend);
    h = se_block.forward(context, h, selected_backend);
    return ggml_add(context.native_handle(), h, input);
}

ggml_tensor* AttentiveStatisticsPooling::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = selected_backend ? selected_backend : backend;

    // Global unweighted stats: mean = mean(x), std = sqrt(clamp(mean((x - mean)^2), 1e-12))
    ggml_tensor* g_mean = ggml_mean(ctx, input);                      // [1, C, N]
    ggml_tensor* g_diff = ggml_sub(ctx, input, g_mean);               // [T, C, N]
    ggml_tensor* g_var = ggml_mean(ctx, ggml_sqr(ctx, g_diff));       // [1, C, N]
    ggml_tensor* g_std = ggml_sqrt(ctx, ggml_clamp(ctx, g_var, 1e-12f, 1e30f));

    ggml_tensor* g_mean_rep = ggml_repeat(ctx, g_mean, input);
    ggml_tensor* g_std_rep = ggml_repeat(ctx, g_std, input);

    ggml_tensor* attn = ggml_concat(ctx, input, g_mean_rep, 1);
    attn = ggml_concat(ctx, attn, g_std_rep, 1);                      // [T, 3*C, N]
    attn = tdnn.forward(context, attn, target);                       // conv + ReLU -> [T, 128, N]
    attn = ggml_tanh(ctx, attn);
    attn = conv1d_lcn_forward(context, conv, attn, target);           // [T, C, N]
    attn = ggml_soft_max(ctx, attn);                                  // softmax over ne[0]=T

    // Weighted mean and std
    ggml_tensor* w_mean = ggml_sum_rows(ctx, ggml_mul(ctx, attn, input)); // [1, C, N]
    ggml_tensor* w_diff = ggml_sub(ctx, input, w_mean);                   // [T, C, N]
    ggml_tensor* w_var = ggml_sum_rows(ctx, ggml_mul(ctx, attn, ggml_sqr(ctx, w_diff)));
    ggml_tensor* w_std = ggml_sqrt(ctx, ggml_clamp(ctx, w_var, 1e-12f, 1e30f));

    return ggml_concat(ctx, w_mean, w_std, 1);                            // [1, 2*C, N]
}

ggml_tensor* Qwen3TTSSpeakerEncoder::forward(
    nn::Context& context, ggml_tensor* mel, ggml_backend_t selected_backend
) {
    ggml_backend_t target = selected_backend ? selected_backend : backend;
    ggml_tensor* h0 = blocks.tdnn0.forward(context, mel, target);
    ggml_tensor* h1 = blocks.se1.forward(context, h0, target);
    ggml_tensor* h2 = blocks.se2.forward(context, h1, target);
    ggml_tensor* h3 = blocks.se3.forward(context, h2, target);

    ggml_context* ctx = context.native_handle();
    ggml_tensor* agg = ggml_concat(ctx, h1, h2, 1);
    agg = ggml_concat(ctx, agg, h3, 1);                               // [T, 1536, N]
    agg = mfa.forward(context, agg, target);
    agg = asp.forward(context, agg, target);                          // [1, 3072, N]
    ggml_tensor* out = conv1d_lcn_forward(context, fc, agg, target);  // [1, enc_dim, N]
    return ggml_reshape_1d(ctx, out, enc_dim);
}

bool Qwen3TTSSpeakerEncoder::extract_embedding(
    const float* audio_24k,
    size_t sample_count,
    ggml_backend_t selected_backend,
    nn::Workspace* workspace,
    std::vector<float>& out_embedding
) {
    int n_frames = 0;
    const std::vector<float> mel = compute_speaker_mel(audio_24k, sample_count, n_frames);
    if (mel.empty() || n_frames <= 0) {
        std::cerr << "[Qwen3TTS SpeakerEncoder] Error: Failed to compute mel spectrogram.\n";
        return false;
    }

    ggml_backend_t target = selected_backend ? selected_backend : backend;
    nn::Context ctx(8 * 1024 * 1024, target);
    ctx.set_compute_policy(nn::ComputePolicy::for_backend(target));
    ggml_tensor* mel_tensor = ctx.input<float>("mel", {n_frames, 128}, nn::data::borrow(mel));
    ggml_tensor* emb_tensor = forward(ctx, mel_tensor, target);
    ggml_cgraph* graph = ctx.build(emb_tensor);

    nn::Executor executor(target, workspace, ctx.compute_policy());
    executor.prepare(ctx, graph);
    ctx.materialize();
    executor.compute(ctx, graph);
    executor.synchronize();

    out_embedding.resize(static_cast<size_t>(enc_dim));
    ggml_backend_tensor_get(emb_tensor, out_embedding.data(), 0, static_cast<size_t>(enc_dim) * sizeof(float));
    return true;
}

} // namespace qwen3_tts
