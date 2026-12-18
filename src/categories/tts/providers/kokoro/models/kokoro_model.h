#pragma once

#include "nn/nn.h"
#include "ops/ops.h"

#include <cstdint>
#include <memory>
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

struct KokoroBiLSTM : public nn::Module<KokoroBiLSTM> {
    nn::Parameter& w_ih_f = parameter("w_ih_f", nn::Parameter::required(std::nullopt, nn::Parameter::Usage::generic));
    nn::Parameter& w_hh_f = parameter("w_hh_f", nn::Parameter::required(std::nullopt, nn::Parameter::Usage::generic));
    nn::Parameter& b_ih_f = parameter("b_ih_f", nn::Parameter::required(std::nullopt, nn::Parameter::Usage::bias));
    nn::Parameter& b_hh_f = parameter("b_hh_f", nn::Parameter::required(std::nullopt, nn::Parameter::Usage::bias));

    nn::Parameter& w_ih_r = parameter("w_ih_r", nn::Parameter::required(std::nullopt, nn::Parameter::Usage::generic));
    nn::Parameter& w_hh_r = parameter("w_hh_r", nn::Parameter::required(std::nullopt, nn::Parameter::Usage::generic));
    nn::Parameter& b_ih_r = parameter("b_ih_r", nn::Parameter::required(std::nullopt, nn::Parameter::Usage::bias));
    nn::Parameter& b_hh_r = parameter("b_hh_r", nn::Parameter::required(std::nullopt, nn::Parameter::Usage::bias));

    KokoroBiLSTM();
    ggml_tensor* forward(nn::Context& context, ggml_tensor* x, ggml_backend_t backend);
};

struct KokoroAlbert : public nn::Module<KokoroAlbert> {
    nn::Embedding& we = submodule<nn::Embedding>("we");
    nn::Embedding& pe = submodule<nn::Embedding>("pe");
    nn::Embedding& te = submodule<nn::Embedding>("te");
    nn::LayerNorm& eln = submodule<nn::LayerNorm>("eln", 1e-12f);
    nn::Linear& eproj = submodule<nn::Linear>("eproj");

    nn::Linear& q = submodule<nn::Linear>("q");
    nn::Linear& k = submodule<nn::Linear>("k");
    nn::Linear& v = submodule<nn::Linear>("v");
    nn::Linear& dense = submodule<nn::Linear>("dense");
    nn::LayerNorm& att_ln = submodule<nn::LayerNorm>("att_ln", 1e-12f);
    nn::Linear& ffn = submodule<nn::Linear>("ffn");
    nn::Linear& ffn_out = submodule<nn::Linear>("ffn_out");
    nn::LayerNorm& full_ln = submodule<nn::LayerNorm>("full_ln", 1e-12f);

    int num_layers = 12;
    int hidden_size = 768;
    int num_heads = 12;

    void configure(int layers, int hidden, int heads, float eps);
    ggml_tensor* forward(nn::Context& context, ggml_tensor* input_ids, int64_t seq_len, ggml_backend_t backend);
};

struct KokoroTextEncoder : public nn::Module<KokoroTextEncoder> {
    nn::Embedding& emb = submodule<nn::Embedding>("emb");
    nn::Conv1d& c0 = submodule<nn::Conv1d>("c0");
    nn::LayerNorm& n0 = submodule<nn::LayerNorm>("n0", 1e-5f);
    nn::Conv1d& c1 = submodule<nn::Conv1d>("c1");
    nn::LayerNorm& n1 = submodule<nn::LayerNorm>("n1", 1e-5f);
    nn::Conv1d& c2 = submodule<nn::Conv1d>("c2");
    nn::LayerNorm& n2 = submodule<nn::LayerNorm>("n2", 1e-5f);
    KokoroBiLSTM& lstm = submodule<KokoroBiLSTM>("lstm");

    void configure(int kernel_size);
    // Returns [hidden_dim, T] (features in ne[0], time in ne[1])
    ggml_tensor* forward(nn::Context& context, ggml_tensor* input_ids, ggml_backend_t backend);
};

struct KokoroAdaLayerNorm : public nn::Module<KokoroAdaLayerNorm> {
    nn::Linear& fc = submodule<nn::Linear>("fc");
    float eps = 1e-5f;

    KokoroAdaLayerNorm() {
        fc.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    }
    // x: [C, T], style: [style_dim] -> [C, T]
    ggml_tensor* forward(nn::Context& context, ggml_tensor* x, ggml_tensor* style);
};

struct KokoroAdaIN1d : public nn::Module<KokoroAdaIN1d> {
    nn::Linear& fc = submodule<nn::Linear>("fc");
    float eps = 1e-5f;

    KokoroAdaIN1d() {
        fc.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    }
    // x: LCN [L, C], style: [style_dim] -> LCN [L, C]
    ggml_tensor* forward(nn::Context& context, ggml_tensor* x, ggml_tensor* style, ggml_backend_t backend);
};

struct KokoroDurationEncoder : public nn::Module<KokoroDurationEncoder> {
    KokoroBiLSTM& l0 = submodule<KokoroBiLSTM>("l0");
    KokoroAdaLayerNorm& n0 = submodule<KokoroAdaLayerNorm>("n0");
    KokoroBiLSTM& l1 = submodule<KokoroBiLSTM>("l1");
    KokoroAdaLayerNorm& n1 = submodule<KokoroAdaLayerNorm>("n1");
    KokoroBiLSTM& l2 = submodule<KokoroBiLSTM>("l2");
    KokoroAdaLayerNorm& n2 = submodule<KokoroAdaLayerNorm>("n2");

    // d_en: [512, T], style: [128] -> [640, T]
    ggml_tensor* forward(nn::Context& context, ggml_tensor* d_en, ggml_tensor* style, ggml_backend_t backend);
};

struct KokoroAdainResBlk1d : public nn::Module<KokoroAdainResBlk1d> {
    nn::Conv1d& conv1 = submodule<nn::Conv1d>("conv1");
    nn::Conv1d& conv2 = submodule<nn::Conv1d>("conv2");
    KokoroAdaIN1d& norm1 = submodule<KokoroAdaIN1d>("norm1");
    KokoroAdaIN1d& norm2 = submodule<KokoroAdaIN1d>("norm2");
    nn::Conv1d* conv1x1 = nullptr;
    nn::ConvTranspose1d* pool = nullptr;

    int dim_in = 512;
    int dim_out = 512;
    bool upsample = false;

    void configure(int in_c, int out_c, bool do_upsample);
    // x: LCN [L, dim_in], style: [style_dim] -> LCN [L_out, dim_out]
    ggml_tensor* forward(nn::Context& context, ggml_tensor* x, ggml_tensor* style, ggml_backend_t backend);
};

struct KokoroProsodyPredictor : public nn::Module<KokoroProsodyPredictor> {
    KokoroDurationEncoder& de = submodule<KokoroDurationEncoder>("de");
    KokoroBiLSTM& lstm = submodule<KokoroBiLSTM>("lstm");
    nn::Linear& dproj = submodule<nn::Linear>("dproj");
    KokoroBiLSTM& shared = submodule<KokoroBiLSTM>("shared");

    KokoroAdainResBlk1d& f0_0 = submodule<KokoroAdainResBlk1d>("f0_0");
    KokoroAdainResBlk1d& f0_1 = submodule<KokoroAdainResBlk1d>("f0_1");
    KokoroAdainResBlk1d& f0_2 = submodule<KokoroAdainResBlk1d>("f0_2");

    KokoroAdainResBlk1d& n_0 = submodule<KokoroAdainResBlk1d>("n_0");
    KokoroAdainResBlk1d& n_1 = submodule<KokoroAdainResBlk1d>("n_1");
    KokoroAdainResBlk1d& n_2 = submodule<KokoroAdainResBlk1d>("n_2");

    nn::Conv1d& f0_proj = submodule<nn::Conv1d>("f0_proj");
    nn::Conv1d& n_proj = submodule<nn::Conv1d>("n_proj");

    void configure(int hidden_dim);
    // Part 2: en [640, F], style [128] -> sets out_f0 [2*F, 1], out_n [2*F, 1]
    void forward_f0n(
        nn::Context& context,
        ggml_tensor* en,
        ggml_tensor* style,
        ggml_tensor*& out_f0,
        ggml_tensor*& out_n,
        ggml_backend_t backend);
};

struct KokoroAdaINResBlock1 : public nn::Module<KokoroAdaINResBlock1> {
    nn::ModuleList<nn::Conv1d>& c1 = submodule<nn::ModuleList<nn::Conv1d>>("c1");
    nn::ModuleList<nn::Conv1d>& c2 = submodule<nn::ModuleList<nn::Conv1d>>("c2");
    nn::ModuleList<KokoroAdaIN1d>& n1 = submodule<nn::ModuleList<KokoroAdaIN1d>>("n1");
    nn::ModuleList<KokoroAdaIN1d>& n2 = submodule<nn::ModuleList<KokoroAdaIN1d>>("n2");
    nn::ParameterList& a1 = submodule<nn::ParameterList>("a1");
    nn::ParameterList& a2 = submodule<nn::ParameterList>("a2");

    void configure(int kernel_size, const int dilations[3], bool high_sens_conv = false);
    // x: LCN [L, C], style: [style_dim]
    ggml_tensor* forward(nn::Context& context, ggml_tensor* x, ggml_tensor* style, ggml_backend_t backend);
};

struct KokoroGenerator : public nn::Module<KokoroGenerator> {
    nn::Linear& src_lin = submodule<nn::Linear>("src_lin");
    nn::ModuleList<nn::ConvTranspose1d>& ups = submodule<nn::ModuleList<nn::ConvTranspose1d>>("ups");
    nn::ModuleList<nn::Conv1d>& nc = submodule<nn::ModuleList<nn::Conv1d>>("nc");
    nn::ModuleList<KokoroAdaINResBlock1>& nr = submodule<nn::ModuleList<KokoroAdaINResBlock1>>("nr");
    nn::ModuleList<KokoroAdaINResBlock1>& rb = submodule<nn::ModuleList<KokoroAdaINResBlock1>>("rb");
    nn::Conv1d& cpost = submodule<nn::Conv1d>("cpost");

    void configure(const KokoroConfig& cfg);
    // x: LCN [2*F, 512], har: LCN [120*F + 1, 22], style: [128] -> LCN [120*F + 1, 22]
    ggml_tensor* forward(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* har,
        ggml_tensor* style,
        ggml_backend_t backend);
};

struct KokoroDecoder : public nn::Module<KokoroDecoder> {
    nn::Conv1d& f0c = submodule<nn::Conv1d>("f0c");
    nn::Conv1d& nc = submodule<nn::Conv1d>("nc");
    nn::Conv1d& asr = submodule<nn::Conv1d>("asr");
    KokoroAdainResBlk1d& enc = submodule<KokoroAdainResBlk1d>("enc");
    KokoroAdainResBlk1d& d0 = submodule<KokoroAdainResBlk1d>("d0");
    KokoroAdainResBlk1d& d1 = submodule<KokoroAdainResBlk1d>("d1");
    KokoroAdainResBlk1d& d2 = submodule<KokoroAdainResBlk1d>("d2");
    KokoroAdainResBlk1d& d3 = submodule<KokoroAdainResBlk1d>("d3");
    KokoroGenerator& gen = submodule<KokoroGenerator>("gen");

    void configure(const KokoroConfig& cfg);
    // asr_lcn: [F, 512], f0_2f: [2*F, 1], n_2f: [2*F, 1], style: [128] -> LCN [2*F, 512]
    ggml_tensor* forward_features(
        nn::Context& context,
        ggml_tensor* asr_lcn,
        ggml_tensor* f0_2f,
        ggml_tensor* n_2f,
        ggml_tensor* style,
        ggml_backend_t backend);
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

class KokoroModel : public nn::Module<KokoroModel> {
public:
    KokoroConfig config;

    KokoroAlbert* bert = nullptr;
    nn::Linear* bert_enc = nullptr;
    KokoroTextEncoder* te = nullptr;
    KokoroProsodyPredictor* pred = nullptr;
    KokoroDecoder* dec = nullptr;

    KokoroModel();
    explicit KokoroModel(const KokoroConfig& cfg);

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
        nn::Workspace* workspace = nullptr,
        bool deterministic_zero_noise = false,
        const std::string& dump_dir = {});

private:
    bool loaded_ = false;
    ggml_backend_t backend_ = nullptr;
    std::shared_ptr<const nn::StateDict> weights_;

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
