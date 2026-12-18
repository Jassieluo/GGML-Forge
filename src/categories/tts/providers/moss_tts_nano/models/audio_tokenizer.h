#pragma once

#include "io/state_dict.h"
#include "nn/nn.h"
#include "ops/ops.h"
#include "runtime/workspace.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace moss_tts_nano {

struct AudioTokenizerConfig {
    int sample_rate = 48000;
    int downsample_rate = 3840;
    int channels = 2;
    bool enable_channel_interleave = true;
    int n_vq = 16;
    int codebook_size = 1024;
    int codebook_dim = 8;
    int rvq_dim = 512;
    int code_dim = 768;
    float rope_theta = 10000.0f;
    float norm_eps = 1e-5f;
};

struct CodecTransformerLayer : public nn::Module {
    nn::LayerNorm norm1{1e-5f};
    nn::LayerNorm norm2{1e-5f};
    nn::Linear in_proj;
    nn::Linear out_proj;
    nn::LayerScale ls1{"scale"};
    nn::LayerScale ls2{"scale"};
    nn::Linear ffn0;
    nn::Linear ffn2;

    int d_model = 256;
    int num_heads = 4;
    int head_dim = 64;
    int context_window = 500;
    float rope_theta = 10000.0f;

    CodecTransformerLayer() = default;
    CodecTransformerLayer(int d, int h, int ctx_win, float theta)
        : d_model(d), num_heads(h), head_dim(d / h), context_window(ctx_win), rope_theta(theta) {}

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("n1", self.norm1);
        fn("n2", self.norm2);
        fn("in_proj", self.in_proj);
        fn("out_proj", self.out_proj);
        fn("ls1", self.ls1);
        fn("ls2", self.ls2);
        fn("ffn0", self.ffn0);
        fn("ffn2", self.ffn2);
    }

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,          // [T, d_model]
        const tensor::Tensor& pos_tensor, // [T] I32
        const tensor::Tensor& mask        // [T, T] F32 causal+window mask
    );
};

struct CodecProjectedTransformer : public nn::Module {
    nn::Linear input_proj;
    nn::Linear output_proj;
    std::vector<CodecTransformerLayer> layers;

    int d_model = 256;
    int num_heads = 4;
    int context_window = 500;
    float rope_theta = 10000.0f;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("in_proj", self.input_proj);
        fn("out_proj", self.output_proj);
        fn("l", self.layers);
    }

    void configure(int num_layers, int d, int heads, int ctx_win, float theta);
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x // [T, in_dim]
    );
};

struct RLFQStage : public nn::Module {
    nn::Linear in_proj;
    nn::Linear out_proj;
    nn::Parameter codebook = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::embedding_weight);

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("in", self.in_proj);
        fn("out", self.out_proj);
        fn("cb", self.codebook);
    }
};

struct ResidualLFQ : public nn::Module {
    nn::Linear input_proj;
    nn::Linear output_proj;
    std::vector<RLFQStage> quantizers;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("in", self.input_proj);
        fn("out", self.output_proj);
        fn("q", self.quantizers);
    }

    void configure(int n_vq);
};

class MossAudioTokenizerModel : public nn::Module {
public:
    AudioTokenizerConfig config;

    // 4 projected transformers in encoder (stage indices 1, 3, 5, 7) and 4 in decoder (1, 3, 5, 7)
    std::array<CodecProjectedTransformer, 4> enc;
    std::array<CodecProjectedTransformer, 4> dec;
    ResidualLFQ quantizer;

    MossAudioTokenizerModel();
    explicit MossAudioTokenizerModel(const AudioTokenizerConfig& cfg);

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("enc1", self.enc[0]);
        fn("enc3", self.enc[1]);
        fn("enc5", self.enc[2]);
        fn("enc7", self.enc[3]);
        fn("q", self.quantizer);
        fn("dec1", self.dec[0]);
        fn("dec3", self.dec[1]);
        fn("dec5", self.dec[2]);
        fn("dec7", self.dec[3]);
    }

    void configure(const AudioTokenizerConfig& cfg);
    bool load(
        const std::string& gguf_path,
        ggml_backend_t decode_backend,
        ggml_backend_t encode_backend = nullptr);

    // Encode mono PCM at any input rate -> resampled to 48 kHz stereo (duplicated if mono)
    // and quantized to [n_frames, n_vq] row-major codes (frames at 12.5 Hz).
    std::vector<int32_t> encode_pcm(
        const float* audio_48k,
        size_t sample_count_per_ch,
        int in_channels,
        int& out_frames,
        int nq = 16,
        ggml_backend_t selected_backend = nullptr,
        runtime::Workspace* workspace = nullptr,
        const std::string& dump_dir = {});

    // Decode [n_frames, n_vq] row-major codes -> 48 kHz stereo waveform [2 * T] (interleaved L,R)
    // or mono downmix [T] when downmix_mono is true.
    std::vector<float> decode_codes(
        const int32_t* codes_t_nq,
        int n_frames,
        int codes_stride_nq = 16,
        int nq = 16,
        bool downmix_mono = true,
        ggml_backend_t selected_backend = nullptr,
        runtime::Workspace* workspace = nullptr,
        const std::string& dump_dir = {});

private:
    bool loaded_ = false;
    ggml_backend_t backend_ = nullptr;
    ggml_backend_t encode_backend_ = nullptr;
    std::shared_ptr<const io::StateDict> weights_;

    // Cached host FP32 copies of small RLFQ weights (~3.2 MB total) for exact FP32 encode/decode
    struct HostStage {
        std::vector<float> in_w, in_b;       // [8, 512], [8]
        std::vector<float> out_w, out_b;     // [512, 8], [512]
        std::vector<float> cb_norm;          // [1024, 8] L2-normalized rows
        std::vector<float> cb_raw;           // [1024, 8] raw codebook rows
    };
    bool host_q_ready_ = false;
    std::vector<float> q_in_w_, q_in_b_;     // [512, 768], [512]
    std::vector<float> q_out_w_, q_out_b_;   // [768, 512], [768]
    std::vector<HostStage> host_stages_;

    void cache_host_quantizer();
    std::vector<float> quantize_host(
        const float* enc_latents_768_t, int T, int nq, std::vector<int32_t>& out_codes) const;
    std::vector<float> dequantize_host(
        const int32_t* codes_t_nq, int T, int stride_nq, int nq) const;
};

} // namespace moss_tts_nano
