#pragma once

#include "providers/voxcpm2/models/common.h"
#include "runtime/workspace.h"

#include <cstdint>
#include <memory>
#include <optional>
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

struct CausalResidualUnit : public nn::Module {
    nn::SnakeBeta act1;
    nn::CausalConv1d conv1{nn::CausalConv1d::fixed_pad, 1};
    nn::SnakeBeta act2;
    nn::CausalConv1d conv2{nn::CausalConv1d::fixed_pad, 1};

    NN_MODULE(act1, conv1, act2, conv2)

    void configure(int dilation, int groups);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct CausalEncoderBlock : public nn::Module {
    CausalResidualUnit res1;
    CausalResidualUnit res2;
    CausalResidualUnit res3;
    nn::SnakeBeta act;
    nn::CausalConv1d downconv{nn::CausalConv1d::fixed_pad, 1};

    NN_MODULE(res1, res2, res3, act, downconv)

    void configure(int stride, int in_dim, bool depthwise);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct AudioVAECausalEncoder : public nn::Module {
    nn::CausalConv1d conv_in{nn::CausalConv1d::fixed_pad, 1};
    std::vector<CausalEncoderBlock> blocks;
    nn::CausalConv1d fc_mu{nn::CausalConv1d::fixed_pad, 1};

    NN_MODULE(conv_in, blocks, fc_mu)

    void configure(const AudioVAEV2Config& cfg);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& audio_c_l);
};

struct SampleRateCondLayer : public nn::Module {
    nn::Embedding scale_embed;
    nn::Embedding bias_embed;
    int in_dim = 0;

    NN_MODULE(scale_embed, bias_embed)

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& input,
        const tensor::Tensor& sr_idx_tensor);
};

struct CausalDecoderBlock : public nn::Module {
    nn::SnakeBeta act;
    nn::CausalConvTranspose1d upconv;
    CausalResidualUnit res1;
    CausalResidualUnit res2;
    CausalResidualUnit res3;

    NN_MODULE(act, upconv, res1, res2, res3)

    void configure(int stride, int out_dim, bool depthwise);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct AudioVAECausalDecoder : public nn::Module {
    std::optional<nn::CausalConv1d> conv_in;
    std::optional<nn::CausalConv1d> conv_in_dw;
    std::optional<nn::CausalConv1d> conv_in_pw;
    std::vector<CausalDecoderBlock> blocks;
    std::vector<SampleRateCondLayer> sr_cond;
    nn::SnakeBeta snake_out;
    nn::CausalConv1d conv_out{nn::CausalConv1d::fixed_pad, 1, 1, 1, 6};

    NN_MODULE(conv_in, conv_in_dw, conv_in_pw, blocks, sr_cond, snake_out, conv_out)

    void configure(const AudioVAEV2Config& cfg);
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& latents_c_l,
        const tensor::Tensor& sr_idx_tensor);
};

class AudioVAEV2 : public nn::Module {
public:
    AudioVAEV2Config config;
    AudioVAECausalEncoder encoder;
    AudioVAECausalDecoder decoder;

    NN_MODULE(encoder, decoder)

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
        runtime::Workspace* workspace = nullptr);

    // Decode row-major [n_frames, latent_dim] F32 latents -> 48 kHz mono audio in [-1, 1].
    // Uses causal chunking with left context to bound peak VRAM on arbitrary lengths.
    std::vector<float> decode(
        const float* latents,
        int n_frames,
        int out_sample_rate = 0,
        ggml_backend_t selected_backend = nullptr,
        runtime::Workspace* workspace = nullptr,
        int chunk_frames = 64,
        int left_context_frames = 24);
};

} // namespace voxcpm2
