#pragma once

#include <cstddef>
#include <vector>

namespace domains::audio {

struct MelSpectrogramConfig {
    int sample_rate = 22050;
    int n_fft = 1024;
    int hop_length = 256;
    int win_length = 1024;
    int n_mels = 80;
    float fmin = 0.0f;
    float fmax = 0.0f;        // <= 0 => sample_rate / 2.0f
    bool htk_mel = false;     // false => Slaney mel + Slaney area normalization (librosa default)
    bool center_reflect = true; // reflect pad (n_fft - hop_length) / 2 matching BigVGAN/HiFiGAN
    float power = 1.0f;       // 1.0 => magnitude, 2.0 => power
    float log_floor = 1e-5f;  // <= 0 disables log compression
    float eps = 1e-9f;        // inside sqrt(re^2 + im^2 + eps) when power == 1.0
    bool time_major = false;  // false => [n_mels, n_frames] (LCN for GGML [T, C]); true => [n_frames, n_mels]
};

// Computes STFT + mel filterbank spectrogram from mono PCM audio.
// `n_fft` must be a power of 2 >= 4.
std::vector<float> extract_mel_spectrogram(
    const float* samples,
    size_t sample_count,
    const MelSpectrogramConfig& config,
    int& out_frames);

// Applies raised-cosine fade-out on the final `fade_ms` milliseconds to eliminate boundary clicks.
void fade_out_tail(std::vector<float>& wav, int sample_rate, float fade_ms = 20.0f);

} // namespace domains::audio
