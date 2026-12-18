#pragma once

#include "providers/fish_speech/models/common.h"
#include "runtime/workspace.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace fish_speech {

struct DACConfig {
    int sample_rate = 44100;
    int encoder_dim = 64;
    std::vector<int> encoder_rates = {2, 4, 8, 8};
    int latent_dim = 1024;
    int decoder_dim = 1536;
    std::vector<int> decoder_rates = {8, 8, 4, 2};
    std::vector<int> encoder_transformer_layers = {0, 0, 0, 4};
    std::vector<int> decoder_transformer_layers = {4, 0, 0, 0};

    int quantizer_dim = 1024;
    int n_codebooks = 9;
    int codebook_size = 1024;
    int semantic_codebook_size = 4096;
    int codebook_dim = 8;
    std::vector<int> downsample_factor = {2, 2};

    int hop_length = 512;    // prod(encoder_rates)
    int frame_length = 2048; // hop_length * prod(downsample_factor)
};

struct DACResidualUnit : public nn::Module {
    nn::SnakeBeta act1;
    nn::CausalConv1d conv1;
    nn::SnakeBeta act2;
    nn::CausalConv1d conv2;

    NN_MODULE(act1, conv1, act2, conv2)

    void configure(int dilation);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct DACWindowTransformer : public nn::Module {
    std::vector<FishTransformerBlock> layers;
    nn::RMSNorm norm;

    int dim = 1024;
    int n_head = 16;
    int head_dim = 64;
    int window_size = 128;

    NN_MODULE(layers, norm)

    void configure(
        int n_layer, int model_dim, int heads, int hdim, int win_size,
        float rope_base = 10000.0f, float eps = 1e-5f);
    // Input & output in [C, L]
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input_cl);
};

struct DACEncoderBlock : public nn::Module {
    DACResidualUnit res1;
    DACResidualUnit res2;
    DACResidualUnit res3;
    nn::SnakeBeta act;
    nn::CausalConv1d downconv;
    std::optional<DACWindowTransformer> tr;

    NN_MODULE(res1, res2, res3, act, downconv, tr)

    void configure(int stride, int in_dim, int n_t_layer);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct DACConvNeXtBlock : public nn::Module {
    nn::CausalConv1d dwconv;
    nn::LayerNorm norm;
    nn::Linear pwconv1;
    nn::Linear pwconv2;
    nn::Parameter gamma = nn::Parameter::optional(
        std::nullopt, nn::Parameter::Usage::norm_affine);

    NN_MODULE(dwconv, norm, pwconv1, pwconv2, gamma)

    void configure(int dim);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input_cl);
};

struct DACDownsampleStage : public nn::Module {
    nn::CausalConv1d conv;
    DACConvNeXtBlock block;

    NN_MODULE(conv, block)

    void configure(int dim, int factor);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input_cl);
};

struct DACUpsampleStage : public nn::Module {
    nn::CausalConvTranspose1d conv;
    DACConvNeXtBlock block;

    NN_MODULE(conv, block)

    void configure(int dim, int factor);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input_cl);
};

struct DACCodebook : public nn::Module {
    nn::Parameter weight = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::embedding_weight);

    NN_MODULE(weight)
};

struct DACVectorQuantizer : public nn::Module {
    nn::Conv1d in_proj;
    nn::Conv1d out_proj;
    DACCodebook codebook;

    NN_MODULE(in_proj, out_proj, codebook)
};

struct DACResidualVQ : public nn::Module {
    std::vector<DACVectorQuantizer> quantizers;

    NN_MODULE(quantizers)

    void configure(int count);
};

struct DACDownsampleRVQ : public nn::Module {
    DACResidualVQ semantic_quantizer;
    DACResidualVQ quantizer;
    std::vector<DACDownsampleStage> downsample;
    std::vector<DACUpsampleStage> upsample;
    DACWindowTransformer pre_module;
    DACWindowTransformer post_module;

    NN_MODULE(semantic_quantizer, quantizer, downsample, upsample, pre_module, post_module)

    void configure(const DACConfig& cfg);
};

struct DACDecoderBlock : public nn::Module {
    nn::SnakeBeta act;
    nn::CausalConvTranspose1d upconv;
    DACResidualUnit res1;
    DACResidualUnit res2;
    DACResidualUnit res3;

    NN_MODULE(act, upconv, res1, res2, res3)

    void configure(int stride);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct DACEncoder : public nn::Module {
    nn::CausalConv1d conv_in;
    std::vector<DACEncoderBlock> blocks;
    nn::SnakeBeta act_out;
    nn::CausalConv1d conv_out;

    NN_MODULE(conv_in, blocks, act_out, conv_out)

    void configure(const DACConfig& cfg);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& audio_cl);
};

struct DACDecoder : public nn::Module {
    nn::CausalConv1d conv_in;
    std::vector<DACDecoderBlock> blocks;
    nn::SnakeBeta act_out;
    nn::CausalConv1d conv_out;

    NN_MODULE(conv_in, blocks, act_out, conv_out)

    void configure(const DACConfig& cfg);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& latents_cl);
};

class DACCodec : public nn::Module {
public:
    DACConfig config;
    DACEncoder encoder;
    DACDownsampleRVQ quantizer;
    DACDecoder decoder;

    DACCodec();
    explicit DACCodec(const DACConfig& cfg);
    ~DACCodec();

    NN_MODULE(encoder, quantizer, decoder)

    void configure(const DACConfig& cfg);
    bool load(
        const std::string& path,
        ggml_backend_t target_backend,
        ggml_backend_t encoder_backend = nullptr);

    // Encode 44.1 kHz mono waveform -> frame-major codes [out_frames, 1 + n_codebooks]
    std::vector<int32_t> encode(
        const float* audio_44k,
        size_t sample_count,
        int& out_frames,
        ggml_backend_t selected_backend = nullptr,
        runtime::Workspace* workspace = nullptr);

    // Decode frame-major codes [n_frames, 1 + n_codebooks] -> 44.1 kHz mono waveform.
    std::vector<float> decode(
        const int32_t* frame_major_codes,
        int n_frames,
        ggml_backend_t selected_backend = nullptr,
        runtime::Workspace* workspace = nullptr,
        int chunk_frames = 256,
        int left_context_frames = 64);

private:
    ggml_backend_t encoder_backend_ = nullptr;
    struct HostVQCache;
    std::vector<HostVQCache> vq_caches_;
    bool build_vq_caches();
};

} // namespace fish_speech
