#pragma once

#include "models/common.h"

#include <cstdint>
#include <string>
#include <vector>

namespace qwen3_tts {

struct Qwen3TTSTokenizerConfig {
    int input_sample_rate = 24000;
    int output_sample_rate = 24000;
    int decode_upsample_rate = 1920;
    int encode_downsample_rate = 1920;

    // Decoder
    int dec_latent_dim = 1024;
    int dec_codebook_dim = 512;
    int dec_codebook_size = 2048;
    int dec_decoder_dim = 1536;
    int dec_hidden_size = 512;
    int dec_intermediate_size = 1024;
    int dec_num_layers = 8;
    int dec_num_heads = 16;
    int dec_num_kv_heads = 16;
    int dec_head_dim = 64;
    int dec_num_quantizers = 16;
    int dec_sliding_window = 72;
    float dec_rms_norm_eps = 1e-5f;
    float dec_rope_theta = 10000.0f;
    std::vector<int> dec_upsample_rates = {8, 5, 4, 3};
    std::vector<int> dec_upsampling_ratios = {2, 2};

    // Encoder (Mimi)
    int enc_valid_quantizers = 16;
    int enc_codebook_dim = 256;
    int enc_codebook_size = 2048;
    int enc_hidden_size = 512;
    int enc_intermediate_size = 2048;
    int enc_num_layers = 8;
    int enc_num_heads = 8;
    int enc_num_kv_heads = 8;
    int enc_head_dim = 64;
    int enc_sliding_window = 250;
    float enc_norm_eps = 1e-5f;
    float enc_rope_theta = 10000.0f;
    std::vector<int> enc_upsampling_ratios = {8, 6, 5, 4};
};

// ---------------- Decoder Submodules ----------------

struct DecoderVQLayer : public nn::Module<DecoderVQLayer> {
    nn::Embedding& codebook = submodule<nn::Embedding>("_codebook");
};

struct DecoderVQList : public nn::Module<DecoderVQList> {
    nn::ModuleList<DecoderVQLayer>& layers = submodule<nn::ModuleList<DecoderVQLayer>>("layers");
};

struct DecoderRVQGroup : public nn::Module<DecoderRVQGroup> {
    nn::Conv1d& output_proj = submodule<nn::Conv1d>("output_proj");
    DecoderVQList& vq = submodule<DecoderVQList>("vq");

    void configure(int n_q);
    ggml_tensor* forward(
        nn::Context& context,
        const std::vector<ggml_tensor*>& indices_per_q,
        ggml_backend_t selected_backend);
};

struct DecoderSplitRVQ : public nn::Module<DecoderSplitRVQ> {
    DecoderRVQGroup& rvq_first = submodule<DecoderRVQGroup>("rvq_first");
    DecoderRVQGroup& rvq_rest = submodule<DecoderRVQGroup>("rvq_rest");
};

struct DecoderPreTransformerLayer : public nn::Module<DecoderPreTransformerLayer> {
    Qwen3RMSNorm& input_layernorm = submodule<Qwen3RMSNorm>("in_norm");
    Qwen3Attention& self_attn = submodule<Qwen3Attention>("self_attn");
    Qwen3LayerScale& self_attn_layer_scale = submodule<Qwen3LayerScale>("attn_scale");
    Qwen3RMSNorm& post_attention_layernorm = submodule<Qwen3RMSNorm>("post_norm");
    Qwen3SwiGLU& mlp = submodule<Qwen3SwiGLU>("mlp");
    Qwen3LayerScale& mlp_layer_scale = submodule<Qwen3LayerScale>("mlp_scale");

    ggml_tensor* forward(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* pos_tensor,
        ggml_tensor* mask,
        ggml_backend_t selected_backend);
};

struct DecoderPreTransformer : public nn::Module<DecoderPreTransformer> {
    nn::Linear& input_proj = submodule<nn::Linear>("input_proj");
    nn::ModuleList<DecoderPreTransformerLayer>& layers =
        submodule<nn::ModuleList<DecoderPreTransformerLayer>>("layers");
    Qwen3RMSNorm& norm = submodule<Qwen3RMSNorm>("norm");
    nn::Linear& output_proj = submodule<nn::Linear>("output_proj");

    void configure(const Qwen3TTSTokenizerConfig& cfg);
    ggml_tensor* forward(
        nn::Context& context,
        ggml_tensor* x,
        const Qwen3TTSTokenizerConfig& cfg,
        ggml_backend_t selected_backend);
};

struct DecoderConvNeXtBlock : public nn::Module<DecoderConvNeXtBlock> {
    Qwen3CausalConv1d& dwconv = submodule<Qwen3CausalConv1d>("dwconv", 7, 1, 1, 1024);
    nn::LayerNorm& norm = submodule<nn::LayerNorm>("norm");
    nn::Linear& pwconv1 = submodule<nn::Linear>("pwconv1");
    nn::Linear& pwconv2 = submodule<nn::Linear>("pwconv2");
    nn::Parameter& gamma = parameter("gamma", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));

    DecoderConvNeXtBlock() {
        norm.eps = 1e-6f;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend);
};

struct DecoderUpsampleStage : public nn::Module<DecoderUpsampleStage> {
    Qwen3CausalConvTranspose1d& upconv = submodule<Qwen3CausalConvTranspose1d>("0", 2, 2);
    DecoderConvNeXtBlock& convnext = submodule<DecoderConvNeXtBlock>("1");

    explicit DecoderUpsampleStage(int factor = 2) {
        upconv.kernel_size = factor;
        upconv.stride = factor;
        upconv.conv.stride = factor;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend);
};

struct DecoderResidualUnit : public nn::Module<DecoderResidualUnit> {
    Qwen3SnakeBeta& act1 = submodule<Qwen3SnakeBeta>("act1");
    Qwen3CausalConv1d& conv1 = submodule<Qwen3CausalConv1d>("conv1", 7, 1, 1);
    Qwen3SnakeBeta& act2 = submodule<Qwen3SnakeBeta>("act2");
    Qwen3CausalConv1d& conv2 = submodule<Qwen3CausalConv1d>("conv2", 1, 1, 1);

    explicit DecoderResidualUnit(int dilation = 1) {
        conv1.dilation = dilation;
        conv1.conv.dilation = dilation;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend);
};

struct DecoderBlockInner : public nn::Module<DecoderBlockInner> {
    Qwen3SnakeBeta& act0 = submodule<Qwen3SnakeBeta>("0");
    Qwen3CausalConvTranspose1d& upconv = submodule<Qwen3CausalConvTranspose1d>("1", 2, 1);
    DecoderResidualUnit& res1 = submodule<DecoderResidualUnit>("2", 1);
    DecoderResidualUnit& res2 = submodule<DecoderResidualUnit>("3", 3);
    DecoderResidualUnit& res3 = submodule<DecoderResidualUnit>("4", 9);

    explicit DecoderBlockInner(int rate = 8) {
        upconv.kernel_size = 2 * rate;
        upconv.stride = rate;
        upconv.conv.stride = rate;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend);
};

struct DecoderBlock : public nn::Module<DecoderBlock> {
    DecoderBlockInner& block = submodule<DecoderBlockInner>("block");

    explicit DecoderBlock(int rate = 8) {
        block.upconv.kernel_size = 2 * rate;
        block.upconv.stride = rate;
        block.upconv.conv.stride = rate;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend) {
        return block.forward(context, input, selected_backend);
    }
};

struct DecoderAcousticStack : public nn::Module<DecoderAcousticStack> {
    Qwen3CausalConv1d& conv_in = submodule<Qwen3CausalConv1d>("0", 7, 1);
    DecoderBlock& block1 = submodule<DecoderBlock>("1", 8);
    DecoderBlock& block2 = submodule<DecoderBlock>("2", 5);
    DecoderBlock& block3 = submodule<DecoderBlock>("3", 4);
    DecoderBlock& block4 = submodule<DecoderBlock>("4", 3);
    Qwen3SnakeBeta& snake_out = submodule<Qwen3SnakeBeta>("5");
    Qwen3CausalConv1d& conv_out = submodule<Qwen3CausalConv1d>("6", 7, 1);

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend);
};

struct Qwen3TTSDecoder12Hz : public nn::Module<Qwen3TTSDecoder12Hz> {
    DecoderSplitRVQ& quantizer = submodule<DecoderSplitRVQ>("quantizer");
    Qwen3CausalConv1d& pre_conv = submodule<Qwen3CausalConv1d>("pre_conv", 3, 1);
    DecoderPreTransformer& pre_transformer = submodule<DecoderPreTransformer>("pre_transformer");
    nn::ModuleList<DecoderUpsampleStage>& upsample = submodule<nn::ModuleList<DecoderUpsampleStage>>("upsample");
    DecoderAcousticStack& decoder = submodule<DecoderAcousticStack>("decoder");

    void configure(const Qwen3TTSTokenizerConfig& cfg);
    ggml_tensor* forward_chunk(
        nn::Context& context,
        const std::vector<ggml_tensor*>& codes_per_q,
        const Qwen3TTSTokenizerConfig& cfg,
        ggml_backend_t selected_backend);
};

// ---------------- Encoder Submodules (Mimi 12Hz) ----------------

struct MimiResnetBlockInner : public nn::Module<MimiResnetBlockInner> {
    Qwen3CausalConv1d& conv1 = submodule<Qwen3CausalConv1d>("1", 3, 1);
    Qwen3CausalConv1d& conv2 = submodule<Qwen3CausalConv1d>("3", 1, 1);

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend);
};

struct MimiResnetBlock : public nn::Module<MimiResnetBlock> {
    MimiResnetBlockInner& block = submodule<MimiResnetBlockInner>("block");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend) {
        ggml_tensor* h = block.forward(context, input, selected_backend);
        return ggml_add(context.native_handle(), h, input);
    }
};

struct MimiSeanetLayers : public nn::Module<MimiSeanetLayers> {
    Qwen3CausalConv1d& conv_in = submodule<Qwen3CausalConv1d>("0", 7, 1);
    MimiResnetBlock& res0 = submodule<MimiResnetBlock>("1");
    Qwen3CausalConv1d& down0 = submodule<Qwen3CausalConv1d>("3", 8, 4);
    MimiResnetBlock& res1 = submodule<MimiResnetBlock>("4");
    Qwen3CausalConv1d& down1 = submodule<Qwen3CausalConv1d>("6", 10, 5);
    MimiResnetBlock& res2 = submodule<MimiResnetBlock>("7");
    Qwen3CausalConv1d& down2 = submodule<Qwen3CausalConv1d>("9", 12, 6);
    MimiResnetBlock& res3 = submodule<MimiResnetBlock>("10");
    Qwen3CausalConv1d& down3 = submodule<Qwen3CausalConv1d>("12", 16, 8);
    Qwen3CausalConv1d& conv_out = submodule<Qwen3CausalConv1d>("14", 3, 1);

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend);
};

struct MimiSeanetEncoder : public nn::Module<MimiSeanetEncoder> {
    MimiSeanetLayers& layers = submodule<MimiSeanetLayers>("layers");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend) {
        return layers.forward(context, input, selected_backend);
    }
};

struct MimiMLP : public nn::Module<MimiMLP> {
    nn::Linear& fc1 = submodule<nn::Linear>("fc1");
    nn::Linear& fc2 = submodule<nn::Linear>("fc2");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input);
};

struct MimiTransformerLayer : public nn::Module<MimiTransformerLayer> {
    nn::LayerNorm& input_layernorm = submodule<nn::LayerNorm>("in_norm");
    Qwen3Attention& self_attn = submodule<Qwen3Attention>("self_attn");
    Qwen3LayerScale& self_attn_layer_scale = submodule<Qwen3LayerScale>("attn_scale");
    nn::LayerNorm& post_attention_layernorm = submodule<nn::LayerNorm>("post_norm");
    MimiMLP& mlp = submodule<MimiMLP>("mlp");
    Qwen3LayerScale& mlp_layer_scale = submodule<Qwen3LayerScale>("mlp_scale");

    ggml_tensor* forward(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* pos_tensor,
        ggml_tensor* mask,
        ggml_backend_t selected_backend);
};

struct MimiTransformer : public nn::Module<MimiTransformer> {
    nn::ModuleList<MimiTransformerLayer>& layers =
        submodule<nn::ModuleList<MimiTransformerLayer>>("layers");

    void configure(const Qwen3TTSTokenizerConfig& cfg);
    ggml_tensor* forward(
        nn::Context& context,
        ggml_tensor* x,
        const Qwen3TTSTokenizerConfig& cfg,
        ggml_backend_t selected_backend);
};

struct MimiCodebook : public nn::Module<MimiCodebook> {
    nn::Parameter& weight = parameter("weight", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::embedding_weight));
};

struct MimiQuantizerLayer : public nn::Module<MimiQuantizerLayer> {
    MimiCodebook& codebook = submodule<MimiCodebook>("codebook");
};

struct MimiRVQEncoder : public nn::Module<MimiRVQEncoder> {
    nn::Conv1d& input_proj = submodule<nn::Conv1d>("input_proj");
    nn::ModuleList<MimiQuantizerLayer>& layers =
        submodule<nn::ModuleList<MimiQuantizerLayer>>("layers");

    void configure(int n_q);
};

struct MimiSplitRVQEncoder : public nn::Module<MimiSplitRVQEncoder> {
    MimiRVQEncoder& semantic = submodule<MimiRVQEncoder>("semantic_rvq");
    MimiRVQEncoder& acoustic = submodule<MimiRVQEncoder>("acoustic_rvq");
};

struct Qwen3TTSEncoder12Hz : public nn::Module<Qwen3TTSEncoder12Hz> {
    MimiSeanetEncoder& encoder = submodule<MimiSeanetEncoder>("encoder");
    MimiTransformer& encoder_transformer = submodule<MimiTransformer>("encoder_transformer");
    Qwen3CausalConv1d& downsample = submodule<Qwen3CausalConv1d>(
        "downsample", 4, 2, 1, 1, ggml_ops_ext::ops_pad_mode::replicate);
    MimiSplitRVQEncoder& quantizer = submodule<MimiSplitRVQEncoder>("quantizer");

    void configure(const Qwen3TTSTokenizerConfig& cfg);
};

class Qwen3TTSSpeechTokenizer12Hz : public nn::Module<Qwen3TTSSpeechTokenizer12Hz> {
public:
    Qwen3TTSTokenizerConfig config;
    Qwen3TTSEncoder12Hz& encoder = submodule<Qwen3TTSEncoder12Hz>("encoder");
    Qwen3TTSDecoder12Hz& decoder = submodule<Qwen3TTSDecoder12Hz>("decoder");

    Qwen3TTSSpeechTokenizer12Hz();
    explicit Qwen3TTSSpeechTokenizer12Hz(const Qwen3TTSTokenizerConfig& cfg);

    void configure(const Qwen3TTSTokenizerConfig& cfg);
    bool load(const std::string& path, ggml_backend_t backend);

    // Decode [T, 16] codes (flattened [t * 16 + q]) into 24kHz mono PCM [-1, 1].
    std::vector<float> decode(
        const int32_t* codes,
        int n_frames,
        ggml_backend_t selected_backend = nullptr,
        nn::Workspace* workspace = nullptr,
        int chunk_size = 100,
        int left_context_size = 25);

    // Encode 24kHz mono PCM into [T_frames, 16] discrete codes (flattened [t * 16 + q]).
    std::vector<int32_t> encode(
        const float* audio_24k,
        size_t sample_count,
        int& out_frames,
        ggml_backend_t selected_backend = nullptr,
        nn::Workspace* workspace = nullptr);

private:
    struct CodebookCache {
        bool ready = false;
        int dim = 256;
        int bins = 2048;
        std::vector<std::vector<float>> semantic_embeds;
        std::vector<std::vector<float>> semantic_half_norm_sq;
        std::vector<std::vector<float>> acoustic_embeds;
        std::vector<std::vector<float>> acoustic_half_norm_sq;
    } encoder_cache_;

    void prepare_encoder_codebook_cache();
};

} // namespace qwen3_tts
