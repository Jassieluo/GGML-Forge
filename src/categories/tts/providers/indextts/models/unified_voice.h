#pragma once

#include "nn/nn.h"
#include "providers/indextts/models/common.h"
#include "runtime/workspace.h"

#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace indextts {

struct UnifiedVoiceConfig {
    int model_dim = 1280;
    int num_layers = 24;
    int num_heads = 20;
    int head_dim = 64;
    int ffn_dim = 5120;
    int max_text_tokens = 600;
    int max_mel_tokens = 1815;
    int vocab_text = 60510;
    int vocab_mel = 8194;
    int num_langs = 107;
    int start_text_token = 0;
    int stop_text_token = 1;
    int start_mel_token = 8192;
    int stop_mel_token = 8193;
    float norm_eps = 1e-5f;

    // Emo Conformer + Perceiver
    int emo_conf_layers = 4;
    int emo_conf_dim = 512;
    int emo_conf_heads = 4;
    int emo_conf_ff = 1024;
    int emo_perc_dim = 1024;
    int emo_perc_heads = 4;
    int emo_perc_head_dim = 64;
    int emo_perc_layers = 2;
    int emo_perc_ff_inner = 1365;
};

struct GPTGenerationParams {
    float temperature = 0.8f;
    float top_p = 0.8f;
    int top_k = 30;
    float repetition_penalty = 10.0f;
    int max_new_tokens = 1500;
    std::string dump_dir;
};

struct GPTGenerateResult {
    std::vector<int32_t> mel_codes;
    std::vector<float> emovec;
    bool hit_eos = false;
};

struct EmoConformerAttn : public nn::Module {
    nn::Linear q;
    nn::Linear k;
    nn::Linear v;
    nn::Linear out;
    nn::Linear pos;
    nn::Parameter pbu = nn::Parameter::required();
    nn::Parameter pbv = nn::Parameter::required();
    int n_head = 4;
    int d_k = 128;

    NN_MODULE(q, k, v, out, pos, pbu, pbv)

    EmoConformerAttn() = default;
    EmoConformerAttn(int h, int dk) : n_head(h), d_k(dk) {}

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& pos_emb);
};

struct EmoConformerConv : public nn::Module {
    nn::Conv1d pw1;
    nn::Conv1d dw;
    nn::LayerNorm ln;
    nn::Conv1d pw2;
    int dim = 512;

    NN_MODULE(pw1, dw, ln, pw2)

    EmoConformerConv() = default;
    explicit EmoConformerConv(int d)
        : ln(1e-5f), dim(d) {
        pw1.stride = 1; pw1.padding = 0;
        dw.stride = 1; dw.padding = 7; dw.groups = d;
        pw2.stride = 1; pw2.padding = 0;
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x);
};

struct EmoConformerFFN : public nn::Module {
    nn::Linear w1;
    nn::Linear w2;

    NN_MODULE(w1, w2)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x) {
        return w2.forward(context, w1.forward(context, x).silu());
    }
};

struct EmoConformerLayer : public nn::Module {
    nn::LayerNorm nm{1e-5f};
    EmoConformerAttn sa;
    nn::LayerNorm nc{1e-5f};
    EmoConformerConv cm;
    nn::LayerNorm nf{1e-5f};
    EmoConformerFFN ff;
    nn::LayerNorm no{1e-5f};

    NN_MODULE(nm, sa, nc, cm, nf, ff, no)

    EmoConformerLayer() = default;
    EmoConformerLayer(int d, int h)
        : sa(h, d / h),
          cm(d) {}

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& pos_emb);
};

struct EmoPerceiverLayer : public nn::Module {
    nn::Linear q;
    nn::Linear kv;
    nn::Linear out;
    nn::Linear ff1;
    nn::Linear ff2;
    int heads = 4;
    int dim_head = 64;

    NN_MODULE(q, kv, out, ff1, ff2)

    EmoPerceiverLayer() = default;
    EmoPerceiverLayer(int h, int dh) : heads(h), dim_head(dh) {}

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& latents,
        const tensor::Tensor& ctx_feat);
};

struct GPT2Block : public nn::Module {
    nn::LayerNorm ln1;
    nn::Linear c_attn;
    nn::Linear c_proj;
    nn::LayerNorm ln2;
    nn::Linear fc;
    nn::Linear fcp;

    int n_head = 20;
    int head_dim = 64;
    int dim = 1280;

    NN_MODULE(ln1, c_attn, c_proj, ln2, fc, fcp)

    GPT2Block() = default;
    GPT2Block(int d, int h, float eps)
        : ln1(eps),
          ln2(eps),
          n_head(h), head_dim(d / h), dim(d) {}

    tensor::Tensor forward_full(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& mask,
        nn::KVCache* kv,
        int layer_idx
    );

    tensor::Tensor forward_decode(
        tensor::Context& context,
        const tensor::Tensor& x,
        nn::KVCache& kv,
        int layer_idx,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& valid_len_tensor
    );
};

struct HostEmbHolder : public nn::Module {
    nn::Parameter weight = nn::Parameter::optional();

    NN_MODULE(weight)
};

class IndexUnifiedVoiceModel final : public nn::Module {
public:
    nn::Linear spk_proj;

    // Emo Conformer
    nn::Conv2d ec_conv;
    nn::Linear ec_out;
    nn::Parameter ec_pe = nn::Parameter::required();
    std::vector<EmoConformerLayer> ec_layers;
    nn::LayerNorm ec_norm;

    // Emo Perceiver
    nn::Linear ep_pc;
    nn::Parameter ep_lat = nn::Parameter::required();
    std::vector<EmoPerceiverLayer> ep_layers;
    nn::Parameter ep_gamma = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine);

    nn::Linear emovec_layer;
    nn::Linear emo_layer;

    // Host-resident embedding & emotion tables (schema-declared; loaded to Host RAM)
    HostEmbHolder txt_emb;
    HostEmbHolder lang_emb;
    HostEmbHolder mel_emb;
    HostEmbHolder txt_pe;
    HostEmbHolder mel_pe;
    nn::Parameter emo_spk_mat = nn::Parameter::optional();
    nn::Parameter emo_vec_mat = nn::Parameter::optional();

    // GPT-2 backbone + head
    std::vector<GPT2Block> blocks;
    nn::LayerNorm ln_f;
    nn::LayerNorm final_norm;
    nn::Linear mel_head;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("spk_proj", self.spk_proj);
        fn("ec_conv", self.ec_conv);
        fn("ec_out", self.ec_out);
        fn("ec_pe", self.ec_pe);
        fn("ec", self.ec_layers);
        fn("ec_norm", self.ec_norm);
        fn("ep_pc", self.ep_pc);
        fn("ep_lat", self.ep_lat);
        fn("ep", self.ep_layers);
        fn("ep_gamma", self.ep_gamma);
        fn("ev_l1", self.emovec_layer);
        fn("ev_l2", self.emo_layer);
        fn("txt_emb", self.txt_emb);
        fn("lang_emb", self.lang_emb);
        fn("mel_emb", self.mel_emb);
        fn("txt_pe", self.txt_pe);
        fn("mel_pe", self.mel_pe);
        fn("emo_spk_mat", self.emo_spk_mat);
        fn("emo_vec_mat", self.emo_vec_mat);
        fn("h", self.blocks);
        fn("ln_f", self.ln_f);
        fn("fn", self.final_norm);
        fn("mel_head", self.mel_head);
    }

    explicit IndexUnifiedVoiceModel(const UnifiedVoiceConfig& cfg = {});
    ~IndexUnifiedVoiceModel();

    bool load(const std::string& gguf_path, ggml_backend_t backend);
    bool is_loaded() const noexcept { return loaded_; }

    // w2v_feat: [n_frames * 1024] -> returns [1280] emotion conditioning vector
    std::vector<float> compute_emovec(
        const float* w2v_feat_1024,
        int n_frames,
        ggml_backend_t backend,
        runtime::Workspace* workspace = nullptr
    ) const;

    // Applies emotion vector blending using embedded emo_spk_mat (73x192) and emo_vec_mat (73x1280)
    std::vector<float> blend_emo_vector(
        const std::vector<float>& style_192,
        const std::vector<float>& base_emovec_1280,
        const std::vector<float>& emo_weights_8,
        float emo_alpha,
        bool normalize_bias = true,
        bool use_random = false,
        std::mt19937_64* rng = nullptr
    ) const;

    GPTGenerateResult generate(
        const std::vector<float>& style_192,
        const std::vector<float>& emovec_1280,
        const std::vector<int32_t>& raw_text_ids,
        int lang_id,
        const GPTGenerationParams& params,
        ggml_backend_t backend,
        std::mt19937_64& rng,
        runtime::Workspace* workspace = nullptr
    );

    const UnifiedVoiceConfig& config() const noexcept { return cfg_; }

private:
    struct DecodeScratch;

    UnifiedVoiceConfig cfg_;
    ggml_backend_t backend_ = nullptr;
    bool loaded_ = false;

    nn::HostEmbeddingTable txt_emb_store_;
    nn::HostEmbeddingTable lang_emb_store_;
    nn::HostEmbeddingTable mel_emb_store_;
    nn::HostEmbeddingTable txt_pe_store_;
    nn::HostEmbeddingTable mel_pe_store_;
    std::vector<float> emo_spk_host_; // [73 * 192]
    std::vector<float> emo_vec_host_; // [73 * 1280]
    std::unique_ptr<DecodeScratch> scratch_;
};

} // namespace indextts
