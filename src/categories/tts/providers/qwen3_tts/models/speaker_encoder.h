#pragma once

#include "models/common.h"
#include "runtime/workspace.h"

#include <vector>

namespace qwen3_tts {

// Compute 128-bin Slaney Mel spectrogram for Qwen3-TTS SpeakerEncoder:
// 24kHz audio, n_fft=1024, hop=256, win=1024, fmin=0, fmax=12000, reflect pad 384.
// Output shape in row-major C order: [128, out_frames] (PyTorch [C, L] for Conv1d).
std::vector<float> compute_speaker_mel(
    const float* audio_24k,
    size_t sample_count,
    int& out_frames
);

struct TimeDelayNetBlock : public nn::Module {
    nn::Conv1d conv;
    int kernel_size = 1;
    int dilation = 1;

    NN_MODULE(conv)

    TimeDelayNetBlock() = default;
    TimeDelayNetBlock(int k, int d) : kernel_size(k), dilation(d) {
        conv.stride = 1;
        conv.padding = 0;
        conv.dilation = d;
        conv.groups = 1;
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct Res2NetBlock : public nn::Module {
    std::vector<TimeDelayNetBlock> blocks;
    int scale = 8;

    NN_MODULE(blocks)

    explicit Res2NetBlock(int scale_val = 8, int kernel_size = 3, int dilation = 1);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct SqueezeExcitationBlock : public nn::Module {
    nn::Conv1d conv1;
    nn::Conv1d conv2;

    NN_MODULE(conv1, conv2)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct SqueezeExcitationRes2NetBlock : public nn::Module {
    TimeDelayNetBlock tdnn1{1, 1};
    Res2NetBlock res2net_block;
    TimeDelayNetBlock tdnn2{1, 1};
    SqueezeExcitationBlock se_block;

    NN_MODULE(tdnn1, res2net_block, tdnn2, se_block)

    SqueezeExcitationRes2NetBlock() = default;
    SqueezeExcitationRes2NetBlock(int scale, int kernel_size, int dilation);

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct AttentiveStatisticsPooling : public nn::Module {
    TimeDelayNetBlock tdnn{1, 1};
    nn::Conv1d conv;

    NN_MODULE(tdnn, conv)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct SpeakerEncoderBlocks : public nn::Module {
    TimeDelayNetBlock tdnn0{5, 1};
    SqueezeExcitationRes2NetBlock se1{8, 3, 2};
    SqueezeExcitationRes2NetBlock se2{8, 3, 3};
    SqueezeExcitationRes2NetBlock se3{8, 3, 4};

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("0", self.tdnn0);
        fn("1", self.se1);
        fn("2", self.se2);
        fn("3", self.se3);
    }
};

class Qwen3TTSSpeakerEncoder : public nn::Module {
public:
    SpeakerEncoderBlocks blocks;
    TimeDelayNetBlock mfa{1, 1};
    AttentiveStatisticsPooling asp;
    nn::Conv1d fc;

    int enc_dim = 2048;

    NN_MODULE(blocks, mfa, asp, fc)

    Qwen3TTSSpeakerEncoder() = default;
    explicit Qwen3TTSSpeakerEncoder(int output_dim) : enc_dim(output_dim) {}

    // Input mel: [128, T] in PyTorch [C, L] shape. Returns [enc_dim] tensor.
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& mel);

    // High-level convenience: takes 24kHz mono PCM, computes mel & runs forward.
    bool extract_embedding(
        const float* audio_24k,
        size_t sample_count,
        ggml_backend_t selected_backend,
        runtime::Workspace* workspace,
        std::vector<float>& out_embedding
    );
};

} // namespace qwen3_tts
