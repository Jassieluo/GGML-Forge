#pragma once

#include "providers/voxcpm2/models/common.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace voxcpm2 {

struct AudioVAEV2Config {
    int encoder_dim = 128;
    std::vector<int> encoder_rates = {2, 5, 8, 8};
    int latent_dim = 64;
    int decoder_dim = 2048;
    std::vector<int> decoder_rates = {8, 6, 5, 2, 2, 2};
    bool depthwise = true;
    int sample_rate = 16000;
    int out_sample_rate = 48000;
    std::vector<int> sr_bin_boundaries = {20000, 30000, 40000};
    int encode_hop_length = 640;   // prod(encoder_rates)
    int decode_hop_length = 1920;  // prod(decoder_rates)
};

struct CausalResidualUnit : public nn::Module<CausalResidualUnit> {
    nn::SnakeBeta& act1 = submodule<nn::SnakeBeta>("act1");
    nn::CausalConv1d& conv1 = submodule<nn::CausalConv1d>("conv1", nn::CausalConv1d::fixed_pad, 1);
    nn::SnakeBeta& act2 = submodule<nn::SnakeBeta>("act2");
    nn::CausalConv1d& conv2 = submodule<nn::CausalConv1d>("conv2", nn::CausalConv1d::fixed_pad, 1);

    void configure(int dilation, int groups);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr);
};

struct CausalEncoderBlock : public nn::Module<CausalEncoderBlock> {
    CausalResidualUnit& res1 = submodule<CausalResidualUnit>("res1");
    CausalResidualUnit& res2 = submodule<CausalResidualUnit>("res2");
    CausalResidualUnit& res3 = submodule<CausalResidualUnit>("res3");
    nn::SnakeBeta& act = submodule<nn::SnakeBeta>("act");
    nn::CausalConv1d& downconv = submodule<nn::CausalConv1d>("downconv", nn::CausalConv1d::fixed_pad, 1);

    void configure(int stride, int in_dim, bool depthwise);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr);
};

struct AudioVAECausalEncoder : public nn::Module<AudioVAECausalEncoder> {
    nn::CausalConv1d& conv_in = submodule<nn::CausalConv1d>("conv_in", nn::CausalConv1d::fixed_pad, 1);
    nn::ModuleList<CausalEncoderBlock>& blocks = submodule<nn::ModuleList<CausalEncoderBlock>>("blocks");
    nn::CausalConv1d& fc_mu = submodule<nn::CausalConv1d>("fc_mu", nn::CausalConv1d::fixed_pad, 1);

    void configure(const AudioVAEV2Config& cfg);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* audio_lcn, ggml_backend_t selected_backend = nullptr);
};

struct SampleRateCondLayer : public nn::Module<SampleRateCondLayer> {
    nn::Embedding& scale_embed = submodule<nn::Embedding>("scale_embed");
    nn::Embedding& bias_embed = submodule<nn::Embedding>("bias_embed");
    int in_dim = 0;

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_tensor* sr_idx_tensor);
};

struct CausalDecoderBlock : public nn::Module<CausalDecoderBlock> {
    nn::SnakeBeta& act = submodule<nn::SnakeBeta>("act");
    nn::CausalConvTranspose1d& upconv = submodule<nn::CausalConvTranspose1d>("upconv");
    CausalResidualUnit& res1 = submodule<CausalResidualUnit>("res1");
    CausalResidualUnit& res2 = submodule<CausalResidualUnit>("res2");
    CausalResidualUnit& res3 = submodule<CausalResidualUnit>("res3");

    void configure(int stride, int out_dim, bool depthwise);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr);
};

struct AudioVAECausalDecoder : public nn::Module<AudioVAECausalDecoder> {
    nn::CausalConv1d* conv_in = nullptr;
    nn::CausalConv1d* conv_in_dw = nullptr;
    nn::CausalConv1d* conv_in_pw = nullptr;
    nn::ModuleList<CausalDecoderBlock>* blocks = nullptr;
    nn::ModuleList<SampleRateCondLayer>* sr_cond = nullptr;
    nn::SnakeBeta* snake_out = nullptr;
    nn::CausalConv1d* conv_out = nullptr;

    void configure(const AudioVAEV2Config& cfg);
    ggml_tensor* forward(
        nn::Context& context,
        ggml_tensor* latents_lcn,
        ggml_tensor* sr_idx_tensor,
        ggml_backend_t selected_backend = nullptr);
};

class AudioVAEV2 : public nn::Module<AudioVAEV2> {
public:
    AudioVAEV2Config config;
    AudioVAECausalEncoder* encoder = nullptr;
    AudioVAECausalDecoder* decoder = nullptr;

    AudioVAEV2();
    explicit AudioVAEV2(const AudioVAEV2Config& cfg);

    void configure(const AudioVAEV2Config& cfg);
    bool load(
        const std::string& path,
        ggml_backend_t target_backend,
        ggml_backend_t encoder_backend = nullptr);

    ggml_backend_t encoder_backend_ = nullptr;

    // Encode 16 kHz mono audio -> row-major [out_frames, latent_dim] F32 latents.
    // Right-pads input to a multiple of align_samples (typically hop_length or patch_size * hop_length).
    std::vector<float> encode(
        const float* audio_16k,
        size_t sample_count,
        int& out_frames,
        int align_samples = 640,
        ggml_backend_t selected_backend = nullptr,
        nn::Workspace* workspace = nullptr);

    // Decode row-major [n_frames, latent_dim] F32 latents -> 48 kHz mono audio in [-1, 1].
    // Uses causal chunking with left context to bound peak VRAM on arbitrary lengths.
    std::vector<float> decode(
        const float* latents,
        int n_frames,
        int out_sample_rate = 0,
        ggml_backend_t selected_backend = nullptr,
        nn::Workspace* workspace = nullptr,
        int chunk_frames = 64,
        int left_context_frames = 24);
};

} // namespace voxcpm2
