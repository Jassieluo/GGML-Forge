#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace indextts {
namespace dsp {

// Computes SeamlessM4T 160-dim stacked fbank features for Wav2Vec2Bert.
// Input must be mono 16 kHz audio.
// Output layout: row-major [out_frames, 160], matching GGML ne={160, out_frames}.
std::vector<float> extract_seamless_fbank(
    const float* audio_16k,
    size_t sample_count,
    int& out_frames
);

// Computes Kaldi 80-bin fbank minus per-bin mean for CAMPPlus.
// Input must be mono 16 kHz audio.
// Output layout: [out_frames, 80], row-major (time-major, mel fastest).
// Element (t, m) is at t * 80 + m.
std::vector<float> extract_kaldi_fbank(
    const float* audio_16k,
    size_t sample_count,
    int& out_frames
);

// Computes BigVGAN 80-bin log-mel spectrogram (22.05 kHz, n_fft=1024, hop=256, fmin=0, fmax=none).
// Input must be mono 22050 Hz audio.
// Output layout: [out_frames, 80] in GGML [T, C] order -> element (t, m) at m * out_frames + t.
std::vector<float> extract_bigvgan_mel(
    const float* audio_22k,
    size_t sample_count,
    int& out_frames
);

// Applies raised-cosine tail fade-out on final `fade_ms` milliseconds to eliminate boundary clicks.
void fade_out_tail(std::vector<float>& wav, int sample_rate, float fade_ms = 20.0f);

} // namespace dsp
} // namespace indextts
