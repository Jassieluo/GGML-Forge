#pragma once

#include "models/common.h"
#include "runtime/workspace.h"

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

struct DecoderVQLayer : public nn::Module {
    nn::Embedding codebook;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("_codebook", self.codebook);
    }
};

struct DecoderVQList : public nn::Module {
    std::vector<DecoderVQLayer> layers;

    NN_MODULE(layers)
};

struct DecoderRVQGroup : public nn::Module {
    nn::Conv1d output_proj;
    DecoderVQList vq;

    NN_MODULE(output_proj, vq)

    void configure(int n_q);
    tensor::Tensor forward(
        tensor::Context& context,
        const std::vector<tensor::Tensor>& indices_per_q);
};

struct DecoderSplitRVQ : public nn::Module {
    DecoderRVQGroup rvq_first;
    DecoderRVQGroup rvq_rest;

    NN_MODULE(rvq_first, rvq_rest)
};

struct DecoderPreTransformerLayer : public nn::Module {
    nn::RMSNorm input_layernorm;
    Qwen3Attention self_attn;
    nn::LayerScale self_attn_layer_scale{"scale"};
    nn::RMSNorm post_attention_layernorm;
    nn::SwiGLU mlp;
    nn::LayerScale mlp_layer_scale{"scale"};

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("in_norm", self.input_layernorm);
        fn("self_attn", self.self_attn);
        fn("attn_scale", self.self_attn_layer_scale);
        fn("post_norm", self.post_attention_layernorm);
        fn("mlp", self.mlp);
        fn("mlp_scale", self.mlp_layer_scale);
    }

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& mask);
};

struct DecoderPreTransformer : public nn::Module {
    nn::Linear input_proj;
    std::vector<DecoderPreTransformerLayer> layers;
    nn::RMSNorm norm;
    nn::Linear output_proj;

    NN_MODULE(input_proj, layers, norm, output_proj)

    void configure(const Qwen3TTSTokenizerConfig& cfg);
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,
        const Qwen3TTSTokenizerConfig& cfg);
};

struct DecoderConvNeXtBlock : public nn::Module {
    nn::CausalConv1d dwconv{7, 1, 1, 1024};
    nn::LayerNorm norm{1e-6f};
    nn::Linear pwconv1;
    nn::Linear pwconv2;
    nn::Parameter gamma = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine);

    NN_MODULE(dwconv, norm, pwconv1, pwconv2, gamma)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct DecoderUpsampleStage : public nn::Module {
    nn::CausalConvTranspose1d upconv{2, 2};
    DecoderConvNeXtBlock convnext;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("0", self.upconv);
        fn("1", self.convnext);
    }

    DecoderUpsampleStage() = default;
    explicit DecoderUpsampleStage(int factor) {
        upconv.kernel_size = factor;
        upconv.conv.stride = factor;
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct DecoderResidualUnit : public nn::Module {
    nn::SnakeBeta act1;
    nn::CausalConv1d conv1{7, 1, 1};
    nn::SnakeBeta act2;
    nn::CausalConv1d conv2{1, 1, 1};

    NN_MODULE(act1, conv1, act2, conv2)

    DecoderResidualUnit() = default;
    explicit DecoderResidualUnit(int dilation) {
        conv1.conv.dilation = dilation;
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct DecoderBlockInner : public nn::Module {
    nn::SnakeBeta act0;
    nn::CausalConvTranspose1d upconv{2, 1};
    DecoderResidualUnit res1{1};
    DecoderResidualUnit res2{3};
    DecoderResidualUnit res3{9};

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("0", self.act0);
        fn("1", self.upconv);
        fn("2", self.res1);
        fn("3", self.res2);
        fn("4", self.res3);
    }

    DecoderBlockInner() = default;
    explicit DecoderBlockInner(int rate) {
        upconv.kernel_size = 2 * rate;
        upconv.conv.stride = rate;
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct DecoderBlock : public nn::Module {
    DecoderBlockInner block;

    NN_MODULE(block)

    DecoderBlock() = default;
    explicit DecoderBlock(int rate) : block(rate) {}

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input) {
        return block.forward(context, input);
    }
};

struct DecoderAcousticStack : public nn::Module {
    nn::CausalConv1d conv_in{7, 1};
    DecoderBlock block1{8};
    DecoderBlock block2{5};
    DecoderBlock block3{4};
    DecoderBlock block4{3};
    nn::SnakeBeta snake_out;
    nn::CausalConv1d conv_out{7, 1};

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("0", self.conv_in);
        fn("1", self.block1);
        fn("2", self.block2);
        fn("3", self.block3);
        fn("4", self.block4);
        fn("5", self.snake_out);
        fn("6", self.conv_out);
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct Qwen3TTSDecoder12Hz : public nn::Module {
    DecoderSplitRVQ quantizer;
    nn::CausalConv1d pre_conv{3, 1};
    DecoderPreTransformer pre_transformer;
    std::vector<DecoderUpsampleStage> upsample;
    DecoderAcousticStack decoder;

    NN_MODULE(quantizer, pre_conv, pre_transformer, upsample, decoder)

    void configure(const Qwen3TTSTokenizerConfig& cfg);
    tensor::Tensor forward_chunk(
        tensor::Context& context,
        const std::vector<tensor::Tensor>& codes_per_q,
        const Qwen3TTSTokenizerConfig& cfg);
};

// ---------------- Encoder Submodules (Mimi 12Hz) ----------------

struct MimiResnetBlockInner : public nn::Module {
    nn::CausalConv1d conv1{3, 1};
    nn::CausalConv1d conv2{1, 1};

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("1", self.conv1);
        fn("3", self.conv2);
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct MimiResnetBlock : public nn::Module {
    MimiResnetBlockInner block;

    NN_MODULE(block)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input) {
        return block.forward(context, input) + input;
    }
};

struct MimiSeanetLayers : public nn::Module {
    nn::CausalConv1d conv_in{7, 1};
    MimiResnetBlock res0;
    nn::CausalConv1d down0{8, 4};
    MimiResnetBlock res1;
    nn::CausalConv1d down1{10, 5};
    MimiResnetBlock res2;
    nn::CausalConv1d down2{12, 6};
    MimiResnetBlock res3;
    nn::CausalConv1d down3{16, 8};
    nn::CausalConv1d conv_out{3, 1};

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("0", self.conv_in);
        fn("1", self.res0);
        fn("3", self.down0);
        fn("4", self.res1);
        fn("6", self.down1);
        fn("7", self.res2);
        fn("9", self.down2);
        fn("10", self.res3);
        fn("12", self.down3);
        fn("14", self.conv_out);
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct MimiSeanetEncoder : public nn::Module {
    MimiSeanetLayers layers;

    NN_MODULE(layers)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input) {
        return layers.forward(context, input);
    }
};

struct MimiMLP : public nn::Module {
    nn::Linear fc1;
    nn::Linear fc2;

    NN_MODULE(fc1, fc2)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

struct MimiTransformerLayer : public nn::Module {
    nn::LayerNorm input_layernorm;
    Qwen3Attention self_attn;
    nn::LayerScale self_attn_layer_scale{"scale"};
    nn::LayerNorm post_attention_layernorm;
    MimiMLP mlp;
    nn::LayerScale mlp_layer_scale{"scale"};

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("in_norm", self.input_layernorm);
        fn("self_attn", self.self_attn);
        fn("attn_scale", self.self_attn_layer_scale);
        fn("post_norm", self.post_attention_layernorm);
        fn("mlp", self.mlp);
        fn("mlp_scale", self.mlp_layer_scale);
    }

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& mask);
};

struct MimiTransformer : public nn::Module {
    std::vector<MimiTransformerLayer> layers;

    NN_MODULE(layers)

    void configure(const Qwen3TTSTokenizerConfig& cfg);
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,
        const Qwen3TTSTokenizerConfig& cfg);
};

struct MimiCodebook : public nn::Module {
    nn::Parameter weight = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::embedding_weight);

    NN_MODULE(weight)
};

struct MimiQuantizerLayer : public nn::Module {
    MimiCodebook codebook;

    NN_MODULE(codebook)
};

struct MimiRVQEncoder : public nn::Module {
    nn::Conv1d input_proj;
    std::vector<MimiQuantizerLayer> layers;

    NN_MODULE(input_proj, layers)

    void configure(int n_q);
};

struct MimiSplitRVQEncoder : public nn::Module {
    MimiRVQEncoder semantic;
    MimiRVQEncoder acoustic;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("semantic_rvq", self.semantic);
        fn("acoustic_rvq", self.acoustic);
    }
};

struct Qwen3TTSEncoder12Hz : public nn::Module {
    MimiSeanetEncoder encoder;
    MimiTransformer encoder_transformer;
    nn::CausalConv1d downsample{4, 2, 1, 1, ggml_ops_ext::ops_pad_mode::replicate};
    MimiSplitRVQEncoder quantizer;

    NN_MODULE(encoder, encoder_transformer, downsample, quantizer)

    void configure(const Qwen3TTSTokenizerConfig& cfg);
};

class Qwen3TTSSpeechTokenizer12Hz : public nn::Module {
public:
    Qwen3TTSTokenizerConfig config;
    Qwen3TTSEncoder12Hz encoder;
    Qwen3TTSDecoder12Hz decoder;

    NN_MODULE(encoder, decoder)

    Qwen3TTSSpeechTokenizer12Hz();
    explicit Qwen3TTSSpeechTokenizer12Hz(const Qwen3TTSTokenizerConfig& cfg);

    void configure(const Qwen3TTSTokenizerConfig& cfg);
    bool load(
        const std::string& path,
        ggml_backend_t backend,
        ggml_backend_t encoder_backend = nullptr);

    // Decode [T, 16] codes (flattened [t * 16 + q]) into 24kHz mono PCM [-1, 1].
    std::vector<float> decode(
        const int32_t* codes,
        int n_frames,
        ggml_backend_t selected_backend = nullptr,
        runtime::Workspace* workspace = nullptr,
        int chunk_size = 100,
        int left_context_size = 25);

    // Encode 24kHz mono PCM into [T_frames, 16] discrete codes (flattened [t * 16 + q]).
    std::vector<int32_t> encode(
        const float* audio_24k,
        size_t sample_count,
        int& out_frames,
        ggml_backend_t selected_backend = nullptr,
        runtime::Workspace* workspace = nullptr);

private:
    ggml_backend_t encoder_backend_ = nullptr;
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
