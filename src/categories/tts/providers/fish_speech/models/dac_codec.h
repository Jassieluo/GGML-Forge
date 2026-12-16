#pragma once

#include "providers/fish_speech/models/common.h"

#include <cstdint>
#include <memory>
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

struct DACResidualUnit : public nn::Module<DACResidualUnit> {
    nn::SnakeBeta* act1 = nullptr;
    nn::CausalConv1d* conv1 = nullptr;
    nn::SnakeBeta* act2 = nullptr;
    nn::CausalConv1d* conv2 = nullptr;

    void configure(int dilation);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr);
};

struct DACWindowTransformer : public nn::Module<DACWindowTransformer> {
    nn::ModuleList<FishTransformerBlock>* layers = nullptr;
    nn::RMSNorm* norm = nullptr;

    int dim = 1024;
    int n_head = 16;
    int head_dim = 64;
    int window_size = 128;

    void configure(int n_layer, int model_dim, int heads, int hdim, int win_size, float rope_base = 10000.0f, float eps = 1e-5f);
    // Input & output in LCN layout: [L, C]
    ggml_tensor* forward(nn::Context& context, ggml_tensor* input_lcn, ggml_backend_t selected_backend = nullptr);
};

struct DACEncoderBlock : public nn::Module<DACEncoderBlock> {
    DACResidualUnit* res1 = nullptr;
    DACResidualUnit* res2 = nullptr;
    DACResidualUnit* res3 = nullptr;
    nn::SnakeBeta* act = nullptr;
    nn::CausalConv1d* downconv = nullptr;
    DACWindowTransformer* transformer = nullptr;

    void configure(int stride, int in_dim, int n_t_layer);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr);
};

struct DACConvNeXtBlock : public nn::Module<DACConvNeXtBlock> {
    nn::CausalConv1d* dwconv = nullptr;
    nn::LayerNorm* norm = nullptr;
    nn::Linear* pwconv1 = nullptr;
    nn::Linear* pwconv2 = nullptr;
    nn::Parameter* gamma = nullptr;

    void configure(int dim);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* input_lcn, ggml_backend_t selected_backend = nullptr);
};

struct DACDownsampleStage : public nn::Module<DACDownsampleStage> {
    nn::CausalConv1d* conv = nullptr;
    DACConvNeXtBlock* block = nullptr;

    void configure(int dim, int factor);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* input_lcn, ggml_backend_t selected_backend = nullptr);
};

struct DACUpsampleStage : public nn::Module<DACUpsampleStage> {
    nn::CausalConvTranspose1d* conv = nullptr;
    DACConvNeXtBlock* block = nullptr;

    void configure(int dim, int factor);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* input_lcn, ggml_backend_t selected_backend = nullptr);
};

struct DACCodebook : public nn::Module<DACCodebook> {
    nn::Parameter& weight = parameter("weight", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::embedding_weight));
};

struct DACVectorQuantizer : public nn::Module<DACVectorQuantizer> {
    nn::Conv1d& in_proj = submodule<nn::Conv1d>("in_proj");
    nn::Conv1d& out_proj = submodule<nn::Conv1d>("out_proj");
    DACCodebook& codebook = submodule<DACCodebook>("codebook");
};

struct DACResidualVQ : public nn::Module<DACResidualVQ> {
    nn::ModuleList<DACVectorQuantizer>* quantizers = nullptr;
    void configure(int count);
};

struct DACDownsampleRVQ : public nn::Module<DACDownsampleRVQ> {
    DACResidualVQ* semantic_quantizer = nullptr;
    DACResidualVQ* quantizer = nullptr;
    nn::ModuleList<DACDownsampleStage>* downsample = nullptr;
    nn::ModuleList<DACUpsampleStage>* upsample = nullptr;
    DACWindowTransformer* pre_module = nullptr;
    DACWindowTransformer* post_module = nullptr;

    void configure(const DACConfig& cfg);
};

struct DACDecoderBlock : public nn::Module<DACDecoderBlock> {
    nn::SnakeBeta* act = nullptr;
    nn::CausalConvTranspose1d* upconv = nullptr;
    DACResidualUnit* res1 = nullptr;
    DACResidualUnit* res2 = nullptr;
    DACResidualUnit* res3 = nullptr;

    void configure(int stride);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend = nullptr);
};

struct DACEncoder : public nn::Module<DACEncoder> {
    nn::CausalConv1d* conv_in = nullptr;
    nn::ModuleList<DACEncoderBlock>* blocks = nullptr;
    nn::SnakeBeta* act_out = nullptr;
    nn::CausalConv1d* conv_out = nullptr;

    void configure(const DACConfig& cfg);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* audio_lcn, ggml_backend_t selected_backend = nullptr);
};

struct DACDecoder : public nn::Module<DACDecoder> {
    nn::CausalConv1d* conv_in = nullptr;
    nn::ModuleList<DACDecoderBlock>* blocks = nullptr;
    nn::SnakeBeta* act_out = nullptr;
    nn::CausalConv1d* conv_out = nullptr;

    void configure(const DACConfig& cfg);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* latents_lcn, ggml_backend_t selected_backend = nullptr);
};

class DACCodec : public nn::Module<DACCodec> {
public:
    DACConfig config;
    DACEncoder* encoder = nullptr;
    DACDownsampleRVQ* quantizer = nullptr;
    DACDecoder* decoder = nullptr;

    DACCodec();
    explicit DACCodec(const DACConfig& cfg);
    ~DACCodec() override;

    void configure(const DACConfig& cfg);
    bool load(
        const std::string& path,
        ggml_backend_t target_backend,
        ggml_backend_t encoder_backend = nullptr);

    // Encode 44.1 kHz mono waveform -> frame-major codes [out_frames, 1 + n_codebooks]
    // (code at frame t, codebook cb is out[t * (1 + n_codebooks) + cb]).
    std::vector<int32_t> encode(
        const float* audio_44k,
        size_t sample_count,
        int& out_frames,
        ggml_backend_t selected_backend = nullptr,
        nn::Workspace* workspace = nullptr);

    // Decode frame-major codes [n_frames, 1 + n_codebooks] -> 44.1 kHz mono waveform.
    std::vector<float> decode(
        const int32_t* frame_major_codes,
        int n_frames,
        ggml_backend_t selected_backend = nullptr,
        nn::Workspace* workspace = nullptr,
        int chunk_frames = 256,
        int left_context_frames = 64);

private:
    ggml_backend_t encoder_backend_ = nullptr;
    struct HostVQCache;
    std::vector<HostVQCache> vq_caches_;
    bool build_vq_caches();
};

} // namespace fish_speech
