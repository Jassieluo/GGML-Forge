#ifdef _WIN32
#define _USE_MATH_DEFINES
#endif
#include "models/speaker_encoder.h"

#include "nn/functional/padding.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/policy.h"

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

tensor::Tensor reflect_pad_1d_symmetric(
    tensor::Context& context,
    const tensor::Tensor& input,
    int pad
) {
    if (pad <= 0) return input;
    const int64_t len = input.size(-1);
    // ops_pad_mode::reflect requires pad < input_size; zero-pad first if extremely short.
    tensor::Tensor cur = input;
    int64_t cur_len = len;
    if (cur_len <= pad) {
        ggml_ops_ext::ops_pad_nd_config zcfg;
        zcfg.spatial_dims = 1;
        zcfg.input_size[0] = static_cast<int32_t>(cur_len);
        zcfg.padding_before[0] = 0;
        zcfg.padding_after[0] = static_cast<int32_t>(pad - cur_len + 1);
        zcfg.mode = ggml_ops_ext::ops_pad_mode::constant;
        cur = nn::functional::pad1d(context, cur, zcfg);
        cur_len = cur.size(-1);
    }
    ggml_ops_ext::ops_pad_nd_config rcfg;
    rcfg.spatial_dims = 1;
    rcfg.input_size[0] = static_cast<int32_t>(cur_len);
    rcfg.padding_before[0] = pad;
    rcfg.padding_after[0] = pad;
    rcfg.mode = ggml_ops_ext::ops_pad_mode::reflect;
    return nn::functional::pad1d(context, cur, rcfg);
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

    // Output stored row-major [num_mels, n_frames] (PyTorch [C, L] for Conv1d).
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

tensor::Tensor TimeDelayNetBlock::forward(
    tensor::Context& context, const tensor::Tensor& input
) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    const int pad = ((kernel_size - 1) * dilation) / 2;
    const tensor::Tensor padded = reflect_pad_1d_symmetric(context, input, pad);
    return conv.forward(context, padded).relu();
}

Res2NetBlock::Res2NetBlock(int scale_val, int kernel_size, int dilation) : scale(scale_val) {
    blocks.reserve(static_cast<size_t>(std::max(0, scale_val - 1)));
    for (int i = 0; i < scale_val - 1; ++i) {
        blocks.emplace_back(kernel_size, dilation);
    }
}

tensor::Tensor Res2NetBlock::forward(
    tensor::Context& context, const tensor::Tensor& input
) {
    const int channel_dim = input.ndim() - 2;
    const int64_t channels = input.size(channel_dim);
    const int64_t chunk_ch = channels / scale;

    std::vector<tensor::Tensor> chunks;
    chunks.reserve(static_cast<size_t>(scale));
    for (int i = 0; i < scale; ++i) {
        const tensor::Tensor part = input.slice(
            channel_dim, static_cast<int64_t>(i) * chunk_ch, static_cast<int64_t>(i + 1) * chunk_ch
        ).contiguous();
        if (i == 0) {
            chunks.push_back(part);
        } else if (i == 1) {
            chunks.push_back(blocks[0].forward(context, part));
        } else {
            const tensor::Tensor added = part + chunks.back();
            chunks.push_back(blocks[static_cast<size_t>(i - 1)].forward(context, added));
        }
    }

    return tensor::Tensor::cat(chunks, channel_dim);
}

tensor::Tensor SqueezeExcitationBlock::forward(
    tensor::Context& context, const tensor::Tensor& input
) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* in_raw = input.as_ggml_nd();
    // Mean over time (ne[0]): GGML [L, C] -> [1, C] (PyTorch [C, 1])
    ggml_tensor* mean_raw = ggml_mean(ctx, in_raw);
    tensor::Shape mean_shape = input.shape();
    mean_shape.back() = 1;
    tensor::Tensor s = tensor::Tensor::from_ggml(context, mean_raw, std::move(mean_shape));
    s = conv1.forward(context, s).relu();
    s = conv2.forward(context, s).sigmoid();
    ggml_tensor* out_raw = ggml_mul(ctx, in_raw, s.as_ggml_nd());
    return tensor::Tensor::from_ggml(context, out_raw, input.shape());
}

SqueezeExcitationRes2NetBlock::SqueezeExcitationRes2NetBlock(int scale, int kernel_size, int dilation) {
    res2net_block.scale = scale;
    res2net_block.blocks.clear();
    for (int i = 0; i < scale - 1; ++i) {
        res2net_block.blocks.emplace_back(kernel_size, dilation);
    }
}

tensor::Tensor SqueezeExcitationRes2NetBlock::forward(
    tensor::Context& context, const tensor::Tensor& input
) {
    tensor::Tensor h = tdnn1.forward(context, input);
    h = res2net_block.forward(context, h);
    h = tdnn2.forward(context, h);
    h = se_block.forward(context, h);
    return h + input;
}

tensor::Tensor AttentiveStatisticsPooling::forward(
    tensor::Context& context, const tensor::Tensor& input
) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    ggml_context* ctx = context.native_handle();
    ggml_tensor* in_raw = input.as_ggml_nd(); // GGML [T, C, N]
    const int64_t T = input.size(-1);
    const int64_t C = input.size(-2);

    // Global unweighted stats: mean = mean(x), std = sqrt(clamp(mean((x - mean)^2), 1e-12))
    ggml_tensor* g_mean = ggml_mean(ctx, in_raw);                      // [1, C, N]
    ggml_tensor* g_diff = ggml_sub(ctx, in_raw, g_mean);               // [T, C, N]
    ggml_tensor* g_var = ggml_mean(ctx, ggml_sqr(ctx, g_diff));        // [1, C, N]
    ggml_tensor* g_std = ggml_sqrt(ctx, ggml_clamp(ctx, g_var, 1e-12f, 1e30f));

    ggml_tensor* g_mean_rep = ggml_repeat(ctx, g_mean, in_raw);
    ggml_tensor* g_std_rep = ggml_repeat(ctx, g_std, in_raw);

    ggml_tensor* attn_raw = ggml_concat(ctx, in_raw, g_mean_rep, 1);
    attn_raw = ggml_concat(ctx, attn_raw, g_std_rep, 1);               // GGML [T, 3*C, N]
    tensor::Shape attn_shape = input.shape();
    attn_shape[attn_shape.size() - 2] = 3 * C;
    tensor::Tensor attn = tensor::Tensor::from_ggml(context, attn_raw, std::move(attn_shape));
    attn = tdnn.forward(context, attn).tanh();                         // conv + ReLU + tanh -> [128, T]
    attn = conv.forward(context, attn);                                // [C, T]
    ggml_tensor* attn_w = ggml_soft_max(ctx, attn.as_ggml_nd());        // softmax over ne[0]=T

    // Weighted mean and std
    ggml_tensor* w_mean = ggml_sum_rows(ctx, ggml_mul(ctx, attn_w, in_raw)); // [1, C, N]
    ggml_tensor* w_diff = ggml_sub(ctx, in_raw, w_mean);                     // [T, C, N]
    ggml_tensor* w_var = ggml_sum_rows(ctx, ggml_mul(ctx, attn_w, ggml_sqr(ctx, w_diff)));
    ggml_tensor* w_std = ggml_sqrt(ctx, ggml_clamp(ctx, w_var, 1e-12f, 1e30f));

    ggml_tensor* stats_raw = ggml_concat(ctx, w_mean, w_std, 1);             // GGML [1, 2*C, N]
    tensor::Shape out_shape = input.shape();
    out_shape[out_shape.size() - 2] = 2 * C;
    out_shape.back() = 1;
    (void)T;
    return tensor::Tensor::from_ggml(context, stats_raw, std::move(out_shape));
}

tensor::Tensor Qwen3TTSSpeakerEncoder::forward(
    tensor::Context& context, const tensor::Tensor& mel
) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    const tensor::Tensor h0 = blocks.tdnn0.forward(context, mel);
    const tensor::Tensor h1 = blocks.se1.forward(context, h0);
    const tensor::Tensor h2 = blocks.se2.forward(context, h1);
    const tensor::Tensor h3 = blocks.se3.forward(context, h2);

    tensor::Tensor agg = tensor::Tensor::cat({h1, h2, h3}, mel.ndim() - 2); // [1536, T]
    agg = mfa.forward(context, agg);
    agg = asp.forward(context, agg);                                        // [3072, 1]
    const tensor::Tensor out = fc.forward(context, agg);                    // [enc_dim, 1]
    return out.reshape({enc_dim});
}

bool Qwen3TTSSpeakerEncoder::extract_embedding(
    const float* audio_24k,
    size_t sample_count,
    ggml_backend_t selected_backend,
    runtime::Workspace* workspace,
    std::vector<float>& out_embedding
) {
    int n_frames = 0;
    const std::vector<float> mel = compute_speaker_mel(audio_24k, sample_count, n_frames);
    if (mel.empty() || n_frames <= 0) {
        std::cerr << "[Qwen3TTS SpeakerEncoder] Error: Failed to compute mel spectrogram.\n";
        return false;
    }

    ggml_backend_t target = selected_backend ? selected_backend : backend();
    const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(target);
    tensor::Context ctx(target, policy);
    const tensor::Tensor mel_tensor = ctx.constant<float>(
        "mel", {128, n_frames}, std::span<const float>(mel));
    const tensor::Tensor emb_tensor = forward(ctx, mel_tensor);

    runtime::Executor executor(target, workspace, policy);
    runtime::Graph graph = executor.build(ctx, emb_tensor);
    graph.run();

    out_embedding = graph.read_output<float>(emb_tensor);
    return true;
}

} // namespace qwen3_tts
