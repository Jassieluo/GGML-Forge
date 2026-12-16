#pragma once

#include "models/common.h"

#include <vector>

namespace qwen3_tts {

// Compute 128-bin Slaney Mel spectrogram for Qwen3-TTS SpeakerEncoder:
// 24kHz audio, n_fft=1024, hop=256, win=1024, fmin=0, fmax=12000, reflect pad 384.
// Output shape in row-major C order: [out_frames, 128] (i.e. GGML [128, out_frames], or transposed
// directly into [out_frames, 128] for GGML Conv1d [L=out_frames, C=128]).
std::vector<float> compute_speaker_mel(
    const float* audio_24k,
    size_t sample_count,
    int& out_frames
);

struct TimeDelayNetBlock : public nn::Module<TimeDelayNetBlock> {
    nn::Conv1d& conv = submodule<nn::Conv1d>("conv");
    int kernel_size = 1;
    int dilation = 1;

    TimeDelayNetBlock() = default;
    TimeDelayNetBlock(int k, int d) : kernel_size(k), dilation(d) {
        conv.stride = 1;
        conv.padding = 0;
        conv.dilation = d;
        conv.groups = 1;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr);
};

struct Res2NetBlock : public nn::Module<Res2NetBlock> {
    nn::ModuleList<TimeDelayNetBlock>& blocks = submodule<nn::ModuleList<TimeDelayNetBlock>>("blocks");
    int scale = 8;

    explicit Res2NetBlock(int scale_val = 8, int kernel_size = 3, int dilation = 1);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr);
};

struct SqueezeExcitationBlock : public nn::Module<SqueezeExcitationBlock> {
    nn::Conv1d& conv1 = submodule<nn::Conv1d>("conv1");
    nn::Conv1d& conv2 = submodule<nn::Conv1d>("conv2");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr);
};

struct SqueezeExcitationRes2NetBlock : public nn::Module<SqueezeExcitationRes2NetBlock> {
    TimeDelayNetBlock& tdnn1 = submodule<TimeDelayNetBlock>("tdnn1", 1, 1);
    Res2NetBlock& res2net_block = submodule<Res2NetBlock>("res2net_block");
    TimeDelayNetBlock& tdnn2 = submodule<TimeDelayNetBlock>("tdnn2", 1, 1);
    SqueezeExcitationBlock& se_block = submodule<SqueezeExcitationBlock>("se_block");

    SqueezeExcitationRes2NetBlock() = default;
    SqueezeExcitationRes2NetBlock(int scale, int kernel_size, int dilation);

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr);
};

struct AttentiveStatisticsPooling : public nn::Module<AttentiveStatisticsPooling> {
    TimeDelayNetBlock& tdnn = submodule<TimeDelayNetBlock>("tdnn", 1, 1);
    nn::Conv1d& conv = submodule<nn::Conv1d>("conv");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr);
};

struct SpeakerEncoderBlocks : public nn::Module<SpeakerEncoderBlocks> {
    TimeDelayNetBlock& tdnn0 = submodule<TimeDelayNetBlock>("0", 5, 1);
    SqueezeExcitationRes2NetBlock& se1 = submodule<SqueezeExcitationRes2NetBlock>("1", 8, 3, 2);
    SqueezeExcitationRes2NetBlock& se2 = submodule<SqueezeExcitationRes2NetBlock>("2", 8, 3, 3);
    SqueezeExcitationRes2NetBlock& se3 = submodule<SqueezeExcitationRes2NetBlock>("3", 8, 3, 4);
};

class Qwen3TTSSpeakerEncoder : public nn::Module<Qwen3TTSSpeakerEncoder> {
public:
    SpeakerEncoderBlocks& blocks = submodule<SpeakerEncoderBlocks>("blocks");
    TimeDelayNetBlock& mfa = submodule<TimeDelayNetBlock>("mfa", 1, 1);
    AttentiveStatisticsPooling& asp = submodule<AttentiveStatisticsPooling>("asp");
    nn::Conv1d& fc = submodule<nn::Conv1d>("fc");

    int enc_dim = 2048;

    Qwen3TTSSpeakerEncoder() = default;
    explicit Qwen3TTSSpeakerEncoder(int output_dim) : enc_dim(output_dim) {}

    // Input mel: [T, 128] in GGML tensor shape (L=T, C=128). Returns [enc_dim] tensor.
    ggml_tensor* forward(nn::Context& context, ggml_tensor* mel, ggml_backend_t selected_backend = nullptr);

    // High-level convenience: takes 24kHz mono PCM, computes mel & runs forward.
    bool extract_embedding(
        const float* audio_24k,
        size_t sample_count,
        ggml_backend_t selected_backend,
        nn::Workspace* workspace,
        std::vector<float>& out_embedding
    );
};

} // namespace qwen3_tts
