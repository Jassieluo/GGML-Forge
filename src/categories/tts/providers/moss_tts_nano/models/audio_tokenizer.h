#pragma once

#include "nn/nn.h"
#include "ops/ops.h"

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

struct CodecTransformerLayer : public nn::Module<CodecTransformerLayer> {
    nn::LayerNorm& norm1 = submodule<nn::LayerNorm>("n1", 1e-5f);
    nn::LayerNorm& norm2 = submodule<nn::LayerNorm>("n2", 1e-5f);
    nn::Linear& in_proj = submodule<nn::Linear>("in_proj");
    nn::Linear& out_proj = submodule<nn::Linear>("out_proj");
    nn::LayerScale& ls1 = submodule<nn::LayerScale>("ls1", "scale");
    nn::LayerScale& ls2 = submodule<nn::LayerScale>("ls2", "scale");
    nn::Linear& ffn0 = submodule<nn::Linear>("ffn0");
    nn::Linear& ffn2 = submodule<nn::Linear>("ffn2");

    int d_model = 256;
    int num_heads = 4;
    int head_dim = 64;
    int context_window = 500;
    float rope_theta = 10000.0f;

    CodecTransformerLayer() = default;
    CodecTransformerLayer(int d, int h, int ctx_win, float theta)
        : d_model(d), num_heads(h), head_dim(d / h), context_window(ctx_win), rope_theta(theta) {}

    ggml_tensor* forward(
        nn::Context& context,
        ggml_tensor* x,          // [d_model, T]
        ggml_tensor* pos_tensor, // [T] I32
        ggml_tensor* mask,       // [T, T] F32 causal+window mask
        ggml_backend_t selected_backend = nullptr
    );
};

struct CodecProjectedTransformer : public nn::Module<CodecProjectedTransformer> {
    nn::Linear& input_proj = submodule<nn::Linear>("in_proj");
    nn::Linear& output_proj = submodule<nn::Linear>("out_proj");
    nn::ModuleList<CodecTransformerLayer>& layers =
        submodule<nn::ModuleList<CodecTransformerLayer>>("l");

    int d_model = 256;
    int num_heads = 4;
    int context_window = 500;
    float rope_theta = 10000.0f;

    void configure(int num_layers, int d, int heads, int ctx_win, float theta);
    ggml_tensor* forward(
        nn::Context& context,
        ggml_tensor* x, // [in_dim, T]
        ggml_backend_t selected_backend = nullptr
    );
};

struct RLFQStage : public nn::Module<RLFQStage> {
    nn::Linear& in_proj = submodule<nn::Linear>("in");
    nn::Linear& out_proj = submodule<nn::Linear>("out");
    nn::Parameter& codebook = parameter("cb", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::embedding_weight));
};

struct ResidualLFQ : public nn::Module<ResidualLFQ> {
    nn::Linear& input_proj = submodule<nn::Linear>("in");
    nn::Linear& output_proj = submodule<nn::Linear>("out");
    nn::ModuleList<RLFQStage>& quantizers = submodule<nn::ModuleList<RLFQStage>>("q");

    void configure(int n_vq);
};

class MossAudioTokenizerModel : public nn::Module<MossAudioTokenizerModel> {
public:
    AudioTokenizerConfig config;

    // 4 projected transformers in encoder (stage indices 1, 3, 5, 7) and 4 in decoder (1, 3, 5, 7)
    CodecProjectedTransformer* enc[4] = {};
    CodecProjectedTransformer* dec[4] = {};
    ResidualLFQ* quantizer = nullptr;

    MossAudioTokenizerModel();
    explicit MossAudioTokenizerModel(const AudioTokenizerConfig& cfg);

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
        nn::Workspace* workspace = nullptr,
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
        nn::Workspace* workspace = nullptr,
        const std::string& dump_dir = {});

private:
    bool loaded_ = false;
    ggml_backend_t backend_ = nullptr;
    ggml_backend_t encode_backend_ = nullptr;
    std::shared_ptr<const nn::StateDict> weights_;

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
