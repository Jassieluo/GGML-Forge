#pragma once

#include "nn/nn.h"
#include "providers/indextts/models/common.h"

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

struct EmoConformerAttn : public nn::Module<EmoConformerAttn> {
    nn::Linear& q = submodule<nn::Linear>("q");
    nn::Linear& k = submodule<nn::Linear>("k");
    nn::Linear& v = submodule<nn::Linear>("v");
    nn::Linear& out = submodule<nn::Linear>("out");
    nn::Linear& pos = submodule<nn::Linear>("pos");
    nn::Parameter& pbu = parameter("pbu", nn::Parameter::required());
    nn::Parameter& pbv = parameter("pbv", nn::Parameter::required());
    int n_head = 4;
    int d_k = 128;

    EmoConformerAttn(int h, int dk) : n_head(h), d_k(dk) {}

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x, ggml_tensor* pos_emb);
};

struct EmoConformerConv : public nn::Module<EmoConformerConv> {
    nn::Conv1d& pw1 = submodule<nn::Conv1d>("pw1");
    nn::Conv1d& dw = submodule<nn::Conv1d>("dw");
    IndexLayerNorm& ln;
    nn::Conv1d& pw2 = submodule<nn::Conv1d>("pw2");
    int dim = 512;

    explicit EmoConformerConv(int d)
        : ln(submodule<IndexLayerNorm>("ln", 1e-5f)), dim(d) {
        pw1.stride = 1; pw1.padding = 0;
        dw.stride = 1; dw.padding = 7; dw.groups = d;
        pw2.stride = 1; pw2.padding = 0;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x, ggml_backend_t backend);
};

struct EmoConformerFFN : public nn::Module<EmoConformerFFN> {
    nn::Linear& w1 = submodule<nn::Linear>("w1");
    nn::Linear& w2 = submodule<nn::Linear>("w2");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x) {
        ggml_context* ctx = context.native_handle();
        return indextts_linear_forward(context, w2, ggml_silu(ctx, indextts_linear_forward(context, w1, x)));
    }
};

struct EmoConformerLayer : public nn::Module<EmoConformerLayer> {
    IndexLayerNorm& nm;
    EmoConformerAttn& sa;
    IndexLayerNorm& nc;
    EmoConformerConv& cm;
    IndexLayerNorm& nf;
    EmoConformerFFN& ff = submodule<EmoConformerFFN>("ff");
    IndexLayerNorm& no;

    EmoConformerLayer(int d, int h)
        : nm(submodule<IndexLayerNorm>("nm", 1e-5f)),
          sa(submodule<EmoConformerAttn>("sa", h, d / h)),
          nc(submodule<IndexLayerNorm>("nc", 1e-5f)),
          cm(submodule<EmoConformerConv>("cm", d)),
          nf(submodule<IndexLayerNorm>("nf", 1e-5f)),
          no(submodule<IndexLayerNorm>("no", 1e-5f)) {}

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x, ggml_tensor* pos_emb, ggml_backend_t backend);
};

struct EmoPerceiverLayer : public nn::Module<EmoPerceiverLayer> {
    nn::Linear& q = submodule<nn::Linear>("q");
    nn::Linear& kv = submodule<nn::Linear>("kv");
    nn::Linear& out = submodule<nn::Linear>("out");
    nn::Linear& ff1 = submodule<nn::Linear>("ff1");
    nn::Linear& ff2 = submodule<nn::Linear>("ff2");
    int heads = 4;
    int dim_head = 64;

    EmoPerceiverLayer(int h, int dh) : heads(h), dim_head(dh) {}

    ggml_tensor* forward(nn::Context& context, ggml_tensor* latents, ggml_tensor* ctx_feat);
};

struct GPT2Block : public nn::Module<GPT2Block> {
    IndexLayerNorm& ln1;
    nn::Linear& c_attn = submodule<nn::Linear>("c_attn");
    nn::Linear& c_proj = submodule<nn::Linear>("c_proj");
    IndexLayerNorm& ln2;
    nn::Linear& fc = submodule<nn::Linear>("fc");
    nn::Linear& fcp = submodule<nn::Linear>("fcp");

    int n_head = 20;
    int head_dim = 64;
    int dim = 1280;

    GPT2Block(int d, int h, float eps)
        : ln1(submodule<IndexLayerNorm>("ln1", eps)),
          ln2(submodule<IndexLayerNorm>("ln2", eps)),
          n_head(h), head_dim(d / h), dim(d) {}

    ggml_tensor* forward_full(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* mask,
        nn::KVCache* kv,
        int layer_idx,
        ggml_backend_t backend
    );

    ggml_tensor* forward_decode(
        nn::Context& context,
        ggml_tensor* x,
        nn::KVCache& kv,
        int layer_idx,
        ggml_tensor* pos_tensor,
        ggml_tensor* valid_len_tensor,
        ggml_backend_t backend
    );
};

struct HostEmbHolder : public nn::Module<HostEmbHolder> {
    nn::Parameter& weight = parameter("weight", nn::Parameter::optional());
};

class IndexUnifiedVoiceModel final : public nn::Module<IndexUnifiedVoiceModel> {
public:
    nn::Linear& spk_proj = submodule<nn::Linear>("spk_proj");

    // Emo Conformer
    nn::Conv2d& ec_conv = submodule<nn::Conv2d>("ec_conv");
    nn::Linear& ec_out = submodule<nn::Linear>("ec_out");
    nn::Parameter& ec_pe = parameter("ec_pe", nn::Parameter::required());
    nn::ModuleList<EmoConformerLayer>& ec_layers = submodule<nn::ModuleList<EmoConformerLayer>>("ec");
    IndexLayerNorm& ec_norm;

    // Emo Perceiver
    nn::Linear& ep_pc = submodule<nn::Linear>("ep_pc");
    nn::Parameter& ep_lat = parameter("ep_lat", nn::Parameter::required());
    nn::ModuleList<EmoPerceiverLayer>& ep_layers = submodule<nn::ModuleList<EmoPerceiverLayer>>("ep");
    nn::Parameter& ep_gamma = parameter("ep_gamma", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));

    nn::Linear& emovec_layer = submodule<nn::Linear>("ev_l1");
    nn::Linear& emo_layer = submodule<nn::Linear>("ev_l2");

    // Host-resident embedding & emotion tables (schema-declared; loaded to Host RAM)
    HostEmbHolder& txt_emb = submodule<HostEmbHolder>("txt_emb");
    HostEmbHolder& lang_emb = submodule<HostEmbHolder>("lang_emb");
    HostEmbHolder& mel_emb = submodule<HostEmbHolder>("mel_emb");
    HostEmbHolder& txt_pe = submodule<HostEmbHolder>("txt_pe");
    HostEmbHolder& mel_pe = submodule<HostEmbHolder>("mel_pe");
    nn::Parameter& emo_spk_mat = parameter("emo_spk_mat", nn::Parameter::optional());
    nn::Parameter& emo_vec_mat = parameter("emo_vec_mat", nn::Parameter::optional());

    // GPT-2 backbone + head
    nn::ModuleList<GPT2Block>& blocks = submodule<nn::ModuleList<GPT2Block>>("h");
    IndexLayerNorm& ln_f;
    IndexLayerNorm& final_norm;
    nn::Linear& mel_head = submodule<nn::Linear>("mel_head");

    explicit IndexUnifiedVoiceModel(const UnifiedVoiceConfig& cfg = {});
    ~IndexUnifiedVoiceModel();

    bool load(const std::string& gguf_path, ggml_backend_t backend);
    bool is_loaded() const noexcept { return loaded_; }

    // w2v_feat: [n_frames * 1024] -> returns [1280] emotion conditioning vector
    std::vector<float> compute_emovec(
        const float* w2v_feat_1024,
        int n_frames,
        ggml_backend_t backend,
        nn::Workspace* workspace = nullptr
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
        nn::Workspace* workspace = nullptr
    );

    const UnifiedVoiceConfig& config() const noexcept { return cfg_; }

private:
    struct HostTable;
    struct DecodeScratch;

    UnifiedVoiceConfig cfg_;
    ggml_backend_t backend_ = nullptr;
    std::shared_ptr<const nn::StateDict> weights_;
    bool loaded_ = false;

    std::unique_ptr<HostTable> txt_emb_store_;
    std::unique_ptr<HostTable> lang_emb_store_;
    std::unique_ptr<HostTable> mel_emb_store_;
    std::unique_ptr<HostTable> txt_pe_store_;
    std::unique_ptr<HostTable> mel_pe_store_;
    std::vector<float> emo_spk_host_; // [73 * 192]
    std::vector<float> emo_vec_host_; // [73 * 1280]
    std::unique_ptr<DecodeScratch> scratch_;
};

} // namespace indextts
