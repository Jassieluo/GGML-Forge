#pragma once

#include "io/state_dict.h"
#include "nn/nn.h"
#include "ops/ops.h"
#include "runtime/workspace.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace kokoro {

struct KokoroConfig {
    int sample_rate = 24000;
    int hidden_dim = 512;
    int style_dim = 128;
    int n_layer = 3;
    int n_token = 178;
    int max_dur = 50;
    int text_encoder_kernel_size = 5;

    // ALBERT config
    int albert_emb_dim = 128;
    int albert_hidden = 768;
    int albert_heads = 12;
    int albert_intermediate = 2048;
    int albert_max_pos = 512;
    int albert_num_layers = 12;
    float albert_ln_eps = 1e-12f;

    // iSTFTNet Generator config
    int upsample_initial_channel = 512;
    int upsample_rates[2] = {10, 6};
    int upsample_kernels[2] = {20, 12};
    int gen_istft_n_fft = 20;
    int gen_istft_hop_size = 5;
    int resblock_kernels[3] = {3, 7, 11};
    int resblock_dilations[3][3] = {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};
};

struct KokoroAlbert : public nn::Module {
    nn::Embedding we;
    nn::Embedding pe;
    nn::Embedding te;
    nn::LayerNorm eln{1e-12f};
    nn::Linear eproj;

    nn::Linear q;
    nn::Linear k;
    nn::Linear v;
    nn::Linear dense;
    nn::LayerNorm att_ln{1e-12f};
    nn::Linear ffn;
    nn::Linear ffn_out;
    nn::LayerNorm full_ln{1e-12f};

    int num_layers = 12;
    int hidden_size = 768;
    int num_heads = 12;

    NN_MODULE(we, pe, te, eln, eproj, q, k, v, dense, att_ln, ffn, ffn_out, full_ln)

    void configure(int layers, int hidden, int heads, float eps);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input_ids);
};

struct KokoroTextEncoder : public nn::Module {
    nn::Embedding emb;
    nn::Conv1d c0;
    nn::LayerNorm n0{1e-5f};
    nn::Conv1d c1;
    nn::LayerNorm n1{1e-5f};
    nn::Conv1d c2;
    nn::LayerNorm n2{1e-5f};
    nn::BiLSTM lstm;

    NN_MODULE(emb, c0, n0, c1, n1, c2, n2, lstm)

    void configure(int kernel_size);
    // Returns [T, hidden_dim]
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input_ids);
};

struct KokoroAdaLayerNorm : public nn::Module {
    nn::Linear fc;
    float eps = 1e-5f;

    KokoroAdaLayerNorm() {
        fc.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    }

    NN_MODULE(fc)

    // x: [T, C], style: [style_dim] -> [T, C]
    tensor::Tensor forward(
        tensor::Context& context, const tensor::Tensor& x, const tensor::Tensor& style);
};

struct KokoroDurationEncoder : public nn::Module {
    nn::BiLSTM l0;
    KokoroAdaLayerNorm n0;
    nn::BiLSTM l1;
    KokoroAdaLayerNorm n1;
    nn::BiLSTM l2;
    KokoroAdaLayerNorm n2;

    NN_MODULE(l0, n0, l1, n1, l2, n2)

    // d_en: [T, 512], style: [128] -> [T, 640]
    tensor::Tensor forward(
        tensor::Context& context, const tensor::Tensor& d_en, const tensor::Tensor& style);
};

struct KokoroAdainResBlk1d : public nn::Module {
    nn::Conv1d conv1;
    nn::Conv1d conv2;
    nn::AdaIN1d norm1;
    nn::AdaIN1d norm2;
    std::optional<nn::Conv1d> c1x1;
    std::optional<nn::ConvTranspose1d> pool;

    int dim_in = 512;
    int dim_out = 512;
    bool upsample = false;

    NN_MODULE(conv1, conv2, norm1, norm2, c1x1, pool)

    void configure(int in_c, int out_c, bool do_upsample);
    // x: [dim_in, L], style: [style_dim] -> [dim_out, L_out]
    tensor::Tensor forward(
        tensor::Context& context, const tensor::Tensor& x, const tensor::Tensor& style);
};

struct KokoroProsodyPredictor : public nn::Module {
    KokoroDurationEncoder de;
    nn::BiLSTM lstm;
    nn::Linear dproj;
    nn::BiLSTM shared;

    KokoroAdainResBlk1d f0_0;
    KokoroAdainResBlk1d f0_1;
    KokoroAdainResBlk1d f0_2;

    KokoroAdainResBlk1d n_0;
    KokoroAdainResBlk1d n_1;
    KokoroAdainResBlk1d n_2;

    nn::Conv1d f0_proj;
    nn::Conv1d n_proj;

    NN_MODULE(de, lstm, dproj, shared, f0_0, f0_1, f0_2, n_0, n_1, n_2, f0_proj, n_proj)

    void configure(int hidden_dim);
    // Part 2: en [F, 640], style [128] -> sets out_f0 [1, 2*F], out_n [1, 2*F]
    void forward_f0n(
        tensor::Context& context,
        const tensor::Tensor& en,
        const tensor::Tensor& style,
        tensor::Tensor& out_f0,
        tensor::Tensor& out_n);
};

struct KokoroAdaINResBlock1 : public nn::Module {
    std::vector<nn::Conv1d> c1;
    std::vector<nn::Conv1d> c2;
    std::vector<nn::AdaIN1d> n1;
    std::vector<nn::AdaIN1d> n2;
    std::vector<nn::Parameter> a1;
    std::vector<nn::Parameter> a2;

    NN_MODULE(c1, c2, n1, n2, a1, a2)

    void configure(int kernel_size, const int dilations[3], bool high_sens_conv = false);
    // x: [C, L], style: [style_dim]
    tensor::Tensor forward(
        tensor::Context& context, const tensor::Tensor& x, const tensor::Tensor& style);
};

struct KokoroGenerator : public nn::Module {
    nn::Linear src_lin;
    std::vector<nn::ConvTranspose1d> ups;
    std::vector<nn::Conv1d> nc;
    std::vector<KokoroAdaINResBlock1> nr;
    std::vector<KokoroAdaINResBlock1> rb;
    nn::Conv1d cpost;

    NN_MODULE(src_lin, ups, nc, nr, rb, cpost)

    void configure(const KokoroConfig& cfg);
    // x: [512, 2*F], har: [22, 120*F + 1], style: [128] -> [22, 120*F + 1]
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& har,
        const tensor::Tensor& style);
};

struct KokoroDecoder : public nn::Module {
    nn::Conv1d f0c;
    nn::Conv1d nc;
    nn::Conv1d asr;
    KokoroAdainResBlk1d enc;
    KokoroAdainResBlk1d d0;
    KokoroAdainResBlk1d d1;
    KokoroAdainResBlk1d d2;
    KokoroAdainResBlk1d d3;
    KokoroGenerator gen;

    NN_MODULE(f0c, nc, asr, enc, d0, d1, d2, d3, gen)

    void configure(const KokoroConfig& cfg);
    // asr_cl: [512, F], f0_2f: [1, 2*F], n_2f: [1, 2*F], style: [128] -> [512, 2*F]
    tensor::Tensor forward_features(
        tensor::Context& context,
        const tensor::Tensor& asr_cl,
        const tensor::Tensor& f0_2f,
        const tensor::Tensor& n_2f,
        const tensor::Tensor& style);
};

class KokoroVoiceBank {
public:
    bool load(const std::string& voices_gguf_path, std::string& error);
    bool empty() const noexcept { return voices_.empty(); }
    std::vector<std::string> speaker_names() const;
    // Returns 256 floats [s_dec (128), s_pros (128)]. Supports comma-separated voice blending.
    bool resolve_style(const std::string& speaker_spec, int phoneme_count, std::vector<float>& out_256) const;

private:
    std::unordered_map<std::string, std::vector<float>> voices_; // [510 * 256] row-major
    std::string default_voice_;
};

class KokoroModel : public nn::Module {
public:
    KokoroConfig config;

    KokoroAlbert bert;
    nn::Linear bert_enc;
    KokoroTextEncoder te;
    KokoroProsodyPredictor pred;
    KokoroDecoder dec;

    KokoroModel();
    explicit KokoroModel(const KokoroConfig& cfg);

    NN_MODULE(bert, bert_enc, te, pred, dec)

    void configure(const KokoroConfig& cfg);
    bool load(const std::string& gguf_path, ggml_backend_t target_backend);

    const std::unordered_map<std::string, int32_t>& vocab() const noexcept { return vocab_; }
    const std::string& default_speaker() const noexcept { return default_speaker_; }

    // Synthesize 24 kHz mono PCM from full token ids [0, *ids, 0] and style vector ref_s [256].
    std::vector<float> synthesize_tokens(
        const std::vector<int32_t>& input_ids,
        const std::vector<float>& ref_s_256,
        float speed,
        ggml_backend_t target_backend,
        std::mt19937_64& rng,
        runtime::Workspace* workspace = nullptr,
        bool deterministic_zero_noise = false,
        const std::string& dump_dir = {});

private:
    bool loaded_ = false;
    ggml_backend_t backend_ = nullptr;
    std::shared_ptr<const io::StateDict> weights_;

    std::unordered_map<std::string, int32_t> vocab_;
    std::string default_speaker_;

    // Cached host FP32 weights for SourceModuleHnNSF.l_linear [1, 9] + [1]
    std::vector<float> src_lin_w_;
    float src_lin_b_ = 0.0f;
    bool src_lin_ready_ = false;

    void build_harmonic_stft_input(
        const float* f0_2f,
        int F,
        std::mt19937_64& rng,
        bool deterministic_zero_noise,
        std::vector<float>& out_har_lcn) const;

    std::vector<float> generator_istft_post(
        const float* gen_out_lcn,
        int T_stft) const;
};

} // namespace kokoro
