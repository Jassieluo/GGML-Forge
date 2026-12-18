#define _USE_MATH_DEFINES
#include "domains/audio/transforms/mel.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace domains::audio {
namespace {

void fft_inplace_d(std::vector<std::complex<double>>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * M_PI / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < len / 2; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

double hz_to_mel(double hz, bool htk) {
    if (htk) {
        return 2595.0 * std::log10(1.0 + hz / 700.0);
    }
    constexpr double f_sp = 200.0 / 3.0;
    if (hz < 1000.0) return hz / f_sp;
    constexpr double min_log_mel = 15.0;
    const double logstep = std::log(6.4) / 27.0;
    return min_log_mel + std::log(hz / 1000.0) / logstep;
}

double mel_to_hz(double mel, bool htk) {
    if (htk) {
        return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
    }
    constexpr double f_sp = 200.0 / 3.0;
    if (mel < 15.0) return mel * f_sp;
    const double logstep = std::log(6.4) / 27.0;
    return 1000.0 * std::exp(logstep * (mel - 15.0));
}

} // namespace

std::vector<float> extract_mel_spectrogram(
    const float* samples,
    size_t sample_count,
    const MelSpectrogramConfig& config,
    int& out_frames
) {
    out_frames = 0;
    if (!samples || sample_count < 2 || config.sample_rate <= 0 || config.n_fft < 4 ||
        (config.n_fft & (config.n_fft - 1)) != 0 || config.hop_length <= 0 ||
        config.win_length <= 0 || config.win_length > config.n_fft || config.n_mels <= 0) {
        return {};
    }

    const int pad = config.center_reflect ? std::max(0, (config.n_fft - config.hop_length) / 2) : 0;
    std::vector<float> padded(sample_count + 2 * static_cast<size_t>(pad));
    for (int i = 0; i < pad; ++i) {
        const size_t idx = std::min<size_t>(static_cast<size_t>(i + 1), sample_count - 1);
        padded[static_cast<size_t>(pad - 1 - i)] = samples[idx];
    }
    std::memcpy(padded.data() + pad, samples, sample_count * sizeof(float));
    for (int i = 0; i < pad; ++i) {
        const int idx = std::max<int>(0, static_cast<int>(sample_count) - 2 - i);
        padded[static_cast<size_t>(pad) + sample_count + static_cast<size_t>(i)] = samples[idx];
    }

    if (padded.size() < static_cast<size_t>(config.n_fft)) return {};
    const int n_frames = static_cast<int>((padded.size() - static_cast<size_t>(config.n_fft)) / config.hop_length) + 1;
    if (n_frames <= 0) return {};

    std::vector<double> window(static_cast<size_t>(config.n_fft), 0.0);
    const int win_off = (config.n_fft - config.win_length) / 2;
    for (int i = 0; i < config.win_length; ++i) {
        window[static_cast<size_t>(win_off + i)] = 0.5 * (1.0 - std::cos(2.0 * M_PI * i / config.win_length));
    }

    const int fft_bins = config.n_fft / 2 + 1;
    const double fmax = (config.fmax > 0.0f) ? static_cast<double>(config.fmax) : (0.5 * config.sample_rate);
    const double mel_min = hz_to_mel(static_cast<double>(config.fmin), config.htk_mel);
    const double mel_max = hz_to_mel(fmax, config.htk_mel);

    std::vector<double> freq_pts(static_cast<size_t>(config.n_mels + 2));
    for (int i = 0; i < config.n_mels + 2; ++i) {
        freq_pts[static_cast<size_t>(i)] = mel_to_hz(
            mel_min + i * (mel_max - mel_min) / (config.n_mels + 1), config.htk_mel);
    }

    std::vector<double> mel_filters(static_cast<size_t>(config.n_mels) * fft_bins, 0.0);
    for (int m = 0; m < config.n_mels; ++m) {
        const double diff0 = std::max(1e-12, freq_pts[m + 1] - freq_pts[m]);
        const double diff1 = std::max(1e-12, freq_pts[m + 2] - freq_pts[m + 1]);
        const double norm_scale = config.htk_mel ? 1.0 : (2.0 / std::max(1e-12, freq_pts[m + 2] - freq_pts[m]));
        for (int k = 0; k < fft_bins; ++k) {
            const double fk = static_cast<double>(k) * config.sample_rate / config.n_fft;
            const double lower = (fk - freq_pts[m]) / diff0;
            const double upper = (freq_pts[m + 2] - fk) / diff1;
            const double w = std::max(0.0, std::min(lower, upper));
            mel_filters[static_cast<size_t>(m) * fft_bins + k] = w * norm_scale;
        }
    }

    out_frames = n_frames;
    std::vector<float> spec(static_cast<size_t>(config.n_mels) * n_frames, 0.0f);
    std::vector<std::complex<double>> fft_buf(static_cast<size_t>(config.n_fft));
    std::vector<double> spec_bin(static_cast<size_t>(fft_bins));
    const bool use_power2 = (std::abs(config.power - 2.0f) < 1e-4f);

    for (int f = 0; f < n_frames; ++f) {
        const size_t off = static_cast<size_t>(f) * static_cast<size_t>(config.hop_length);
        for (int i = 0; i < config.n_fft; ++i) {
            fft_buf[static_cast<size_t>(i)] = std::complex<double>(
                static_cast<double>(padded[off + static_cast<size_t>(i)]) * window[static_cast<size_t>(i)], 0.0);
        }
        fft_inplace_d(fft_buf);
        for (int k = 0; k < fft_bins; ++k) {
            const double re = fft_buf[k].real();
            const double im = fft_buf[k].imag();
            const double mag2 = re * re + im * im;
            spec_bin[k] = use_power2
                ? mag2
                : std::sqrt(mag2 + static_cast<double>(config.eps));
        }
        for (int m = 0; m < config.n_mels; ++m) {
            double val = 0.0;
            const double* filt = mel_filters.data() + static_cast<size_t>(m) * fft_bins;
            for (int k = 0; k < fft_bins; ++k) {
                val += filt[k] * spec_bin[k];
            }
            if (config.log_floor > 0.0f) {
                val = std::log(std::max(val, static_cast<double>(config.log_floor)));
            }
            if (config.time_major) {
                spec[static_cast<size_t>(f) * config.n_mels + m] = static_cast<float>(val);
            } else {
                spec[static_cast<size_t>(m) * n_frames + f] = static_cast<float>(val);
            }
        }
    }
    return spec;
}

void fade_out_tail(std::vector<float>& wav, int sample_rate, float fade_ms) {
    if (wav.empty() || fade_ms <= 0.0f || sample_rate <= 0) return;
    const size_t n = std::min<size_t>(
        static_cast<size_t>(static_cast<double>(sample_rate) * fade_ms / 1000.0),
        wav.size());
    if (n <= 1) return;
    const size_t start = wav.size() - n;
    for (size_t i = 0; i < n; ++i) {
        const double t = M_PI * static_cast<double>(i) / static_cast<double>(n - 1);
        const float ramp = static_cast<float>(0.5 * (1.0 + std::cos(t)));
        wav[start + i] *= ramp;
    }
}

} // namespace domains::audio
