#include "providers/indextts/frontend/audio_features.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace indextts {
namespace dsp {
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

std::vector<double> build_kaldi_mel_filters(int sample_rate, int fft_size, int mel_bins, double fmin) {
    const int fft_bins = fft_size / 2 + 1;
    auto mel_scale = [](double hz) {
        return 1127.0 * std::log(1.0 + hz / 700.0);
    };
    const double mel_low = mel_scale(fmin);
    const double mel_high = mel_scale(static_cast<double>(sample_rate) * 0.5);
    const double mel_delta = (mel_high - mel_low) / (mel_bins + 1);
    std::vector<double> filters(static_cast<size_t>(mel_bins) * fft_bins, 0.0);
    const int active_bins = fft_size / 2; // Nyquist bin 256 stays 0 matching SeamlessM4T & Kaldi
    for (int mel = 0; mel < mel_bins; ++mel) {
        const double left = mel_low + mel * mel_delta;
        const double center = left + mel_delta;
        const double right = center + mel_delta;
        for (int bin = 0; bin < active_bins; ++bin) {
            const double frequency = static_cast<double>(bin) * sample_rate / fft_size;
            const double value = mel_scale(frequency);
            const double up = (value - left) / (center - left);
            const double down = (right - value) / (right - center);
            filters[static_cast<size_t>(mel) * fft_bins + bin] = std::max(0.0, std::min(up, down));
        }
    }
    return filters;
}

std::vector<double> compute_raw_kaldi_80(const float* audio_16k, size_t sample_count, double scale, int& out_frames) {
    constexpr int sample_rate = 16000;
    constexpr int frame_size = 400;
    constexpr int frame_shift = 160;
    constexpr int fft_size = 512;
    constexpr int fft_bins = fft_size / 2 + 1;
    constexpr int mel_bins = 80;
    constexpr double preemphasis = 0.97;
    constexpr double mel_floor = 1.192092955078125e-07;

    out_frames = sample_count >= frame_size
        ? 1 + static_cast<int>((sample_count - frame_size) / frame_shift)
        : 0;
    if (!audio_16k || out_frames <= 0) return {};

    std::vector<double> window(frame_size);
    for (int i = 0; i < frame_size; ++i) {
        const double hann = 0.5 - 0.5 * std::cos(2.0 * M_PI * i / (frame_size - 1));
        window[i] = std::pow(std::max(0.0, hann), 0.85);
    }

    const auto filters = build_kaldi_mel_filters(sample_rate, fft_size, mel_bins, 20.0);
    std::vector<double> result(static_cast<size_t>(out_frames) * mel_bins);
    std::vector<double> frame(frame_size);
    std::vector<std::complex<double>> spectrum(fft_size);

    for (int f = 0; f < out_frames; ++f) {
        const float* src = audio_16k + static_cast<size_t>(f) * frame_shift;
        double mean = 0.0;
        for (int i = 0; i < frame_size; ++i) {
            frame[i] = static_cast<double>(src[i]) * scale;
            mean += frame[i];
        }
        mean /= frame_size;
        for (int i = 0; i < frame_size; ++i) frame[i] -= mean;

        for (int i = frame_size - 1; i >= 1; --i) {
            frame[i] -= preemphasis * frame[i - 1];
        }
        frame[0] *= (1.0 - preemphasis);

        std::fill(spectrum.begin(), spectrum.end(), std::complex<double>(0.0, 0.0));
        for (int i = 0; i < frame_size; ++i) {
            spectrum[i] = std::complex<double>(frame[i] * window[i], 0.0);
        }
        fft_inplace_d(spectrum);

        for (int m = 0; m < mel_bins; ++m) {
            double energy = 0.0;
            const double* filt = filters.data() + static_cast<size_t>(m) * fft_bins;
            for (int k = 0; k < fft_bins; ++k) {
                energy += filt[k] * std::norm(spectrum[k]);
            }
            result[static_cast<size_t>(f) * mel_bins + m] = std::log(std::max(energy, mel_floor));
        }
    }
    return result;
}

} // namespace

std::vector<float> extract_seamless_fbank(
    const float* audio_16k,
    size_t sample_count,
    int& out_frames
) {
    out_frames = 0;
    int raw_frames = 0;
    // Kaldi compliance: 16-bit signed integer scale
    auto raw = compute_raw_kaldi_80(audio_16k, sample_count, 32768.0, raw_frames);
    if (raw_frames <= 0) return {};

    constexpr int mel_bins = 80;
    // Per-mel-bin normalization with ddof=1, matching SeamlessM4TFeatureExtractor
    if (raw_frames > 1) {
        for (int m = 0; m < mel_bins; ++m) {
            double sum = 0.0;
            for (int f = 0; f < raw_frames; ++f) {
                sum += raw[static_cast<size_t>(f) * mel_bins + m];
            }
            const double mean = sum / raw_frames;
            double var_sum = 0.0;
            for (int f = 0; f < raw_frames; ++f) {
                const double d = raw[static_cast<size_t>(f) * mel_bins + m] - mean;
                var_sum += d * d;
            }
            const double var = var_sum / static_cast<double>(raw_frames - 1);
            const double inv_std = 1.0 / std::sqrt(var + 1e-7);
            for (int f = 0; f < raw_frames; ++f) {
                raw[static_cast<size_t>(f) * mel_bins + m] =
                    (raw[static_cast<size_t>(f) * mel_bins + m] - mean) * inv_std;
            }
        }
    }

    // pad_to_multiple_of=2 with padding_value=1.0f, then stack pairs [T/2, 160]
    int padded_frames = raw_frames;
    if ((padded_frames % 2) != 0) {
        padded_frames += 1;
        raw.resize(static_cast<size_t>(padded_frames) * mel_bins, 1.0);
    }

    out_frames = padded_frames / 2;
    std::vector<float> out(static_cast<size_t>(out_frames) * 160);
    for (int i = 0; i < out_frames * 160; ++i) {
        out[static_cast<size_t>(i)] = static_cast<float>(raw[static_cast<size_t>(i)]);
    }
    return out;
}

std::vector<float> extract_kaldi_fbank(
    const float* audio_16k,
    size_t sample_count,
    int& out_frames
) {
    out_frames = 0;
    int raw_frames = 0;
    auto raw = compute_raw_kaldi_80(audio_16k, sample_count, 1.0, raw_frames);
    if (raw_frames <= 0) return {};

    constexpr int mel_bins = 80;
    out_frames = raw_frames;
    std::vector<float> out(static_cast<size_t>(out_frames) * mel_bins);
    for (int m = 0; m < mel_bins; ++m) {
        double mean = 0.0;
        for (int f = 0; f < raw_frames; ++f) {
            mean += raw[static_cast<size_t>(f) * mel_bins + m];
        }
        mean /= raw_frames;
        for (int f = 0; f < raw_frames; ++f) {
            out[static_cast<size_t>(f) * mel_bins + m] =
                static_cast<float>(raw[static_cast<size_t>(f) * mel_bins + m] - mean);
        }
    }
    return out;
}

std::vector<float> extract_bigvgan_mel(
    const float* audio_22k,
    size_t sample_count,
    int& out_frames
) {
    out_frames = 0;
    if (!audio_22k || sample_count < 2) return {};

    constexpr int sr = 22050;
    constexpr int n_fft = 1024;
    constexpr int win_size = 1024;
    constexpr int hop_size = 256;
    constexpr int num_mels = 80;
    constexpr int pad = (n_fft - hop_size) / 2; // 384

    std::vector<float> padded(sample_count + 2 * pad);
    for (int i = 0; i < pad; ++i) {
        const size_t idx = std::min<size_t>(static_cast<size_t>(i + 1), sample_count - 1);
        padded[pad - 1 - i] = audio_22k[idx];
    }
    std::memcpy(padded.data() + pad, audio_22k, sample_count * sizeof(float));
    for (int i = 0; i < pad; ++i) {
        const int idx = std::max<int>(0, static_cast<int>(sample_count) - 2 - i);
        padded[pad + sample_count + i] = audio_22k[idx];
    }

    if (padded.size() < static_cast<size_t>(n_fft)) return {};
    const int n_frames = static_cast<int>((padded.size() - n_fft) / hop_size) + 1;
    if (n_frames <= 0) return {};

    std::vector<double> window(win_size);
    for (int i = 0; i < win_size; ++i) {
        window[i] = 0.5 * (1.0 - std::cos(2.0 * M_PI * i / win_size));
    }

    auto hz_to_mel = [](double hz) {
        constexpr double f_sp = 200.0 / 3.0;
        if (hz < 1000.0) return hz / f_sp;
        constexpr double min_log_mel = 15.0;
        const double logstep = std::log(6.4) / 27.0;
        return min_log_mel + std::log(hz / 1000.0) / logstep;
    };
    auto mel_to_hz = [](double mel) {
        constexpr double f_sp = 200.0 / 3.0;
        if (mel < 15.0) return mel * f_sp;
        const double logstep = std::log(6.4) / 27.0;
        return 1000.0 * std::exp(logstep * (mel - 15.0));
    };

    const int fft_bins = n_fft / 2 + 1;
    std::vector<double> mel_filters(static_cast<size_t>(num_mels) * fft_bins, 0.0);
    const double mel_min = hz_to_mel(0.0);
    const double mel_max = hz_to_mel(static_cast<double>(sr) * 0.5);

    std::vector<double> freq_pts(num_mels + 2);
    for (int i = 0; i < num_mels + 2; ++i) {
        freq_pts[i] = mel_to_hz(mel_min + i * (mel_max - mel_min) / (num_mels + 1));
    }
    for (int m = 0; m < num_mels; ++m) {
        const double diff0 = freq_pts[m + 1] - freq_pts[m];
        const double diff1 = freq_pts[m + 2] - freq_pts[m + 1];
        const double slaney_scale = 2.0 / (freq_pts[m + 2] - freq_pts[m]);
        for (int k = 0; k < fft_bins; ++k) {
            const double fk = static_cast<double>(k) * sr / n_fft;
            const double lower = (fk - freq_pts[m]) / diff0;
            const double upper = (freq_pts[m + 2] - fk) / diff1;
            const double w = std::max(0.0, std::min(lower, upper));
            mel_filters[static_cast<size_t>(m) * fft_bins + k] = w * slaney_scale;
        }
    }

    out_frames = n_frames;
    std::vector<float> spec(static_cast<size_t>(num_mels) * n_frames, 0.0f);
    std::vector<std::complex<double>> fft_buf(n_fft);
    std::vector<double> mag(fft_bins);

    for (int f = 0; f < n_frames; ++f) {
        const size_t off = static_cast<size_t>(f) * hop_size;
        for (int i = 0; i < n_fft; ++i) {
            fft_buf[i] = std::complex<double>(static_cast<double>(padded[off + i]) * window[i], 0.0);
        }
        fft_inplace_d(fft_buf);
        for (int k = 0; k < fft_bins; ++k) {
            const double re = fft_buf[k].real();
            const double im = fft_buf[k].imag();
            mag[k] = std::sqrt(re * re + im * im + 1e-9);
        }
        for (int m = 0; m < num_mels; ++m) {
            double val = 0.0;
            const double* filt = mel_filters.data() + static_cast<size_t>(m) * fft_bins;
            for (int k = 0; k < fft_bins; ++k) {
                val += filt[k] * mag[k];
            }
            spec[static_cast<size_t>(m) * n_frames + f] = static_cast<float>(std::log(std::max(val, 1e-5)));
        }
    }
    return spec;
}

void fade_out_tail(std::vector<float>& wav, int sample_rate, float fade_ms) {
    if (wav.empty() || fade_ms <= 0.0f || sample_rate <= 0) return;
    const size_t n = std::min<size_t>(
        static_cast<size_t>(static_cast<double>(sample_rate) * fade_ms / 1000.0),
        wav.size()
    );
    if (n <= 1) return;
    const size_t start = wav.size() - n;
    for (size_t i = 0; i < n; ++i) {
        const double t = M_PI * static_cast<double>(i) / static_cast<double>(n - 1);
        const float ramp = static_cast<float>(0.5 * (1.0 + std::cos(t)));
        wav[start + i] *= ramp;
    }
}

} // namespace dsp
} // namespace indextts
