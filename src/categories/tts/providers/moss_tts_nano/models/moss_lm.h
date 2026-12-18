#pragma once

#include "nn/nn.h"
#include "ops/ops.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace moss_tts_nano {

struct MossLMConfig {
    int hidden_size = 768;
    int num_layers = 12;
    int local_layers = 1;
    int num_heads = 12;
    int head_dim = 64;
    int ffn_dim = 3072;
    int vocab_size = 16384;
    int n_vq = 16;
    int audio_vocab_size = 1024;
    int audio_pad_token_id = 1024;
    int max_position_embeddings = 32768;
    float rope_base = 10000.0f;
    float norm_eps = 1e-5f;

    int pad_token_id = 3;
    int im_start_token_id = 4;
    int im_end_token_id = 5;
    int audio_start_token_id = 6;
    int audio_end_token_id = 7;
    int audio_user_slot_token_id = 8;
    int audio_assistant_slot_token_id = 9;
};

struct MossGPT2Attention : public nn::Module<MossGPT2Attention> {
    nn::Linear& c_attn = submodule<nn::Linear>("qkv");
    nn::Linear& c_proj = submodule<nn::Linear>("proj");

    int hidden_size = 768;
    int num_heads = 12;
    int head_dim = 64;
    float rope_base = 10000.0f;

    void project_qkv(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* pos_tensor,
        ggml_tensor*& out_q,
        ggml_tensor*& out_k,
        ggml_tensor*& out_v);

    ggml_tensor* finish_output(nn::Context& context, ggml_tensor* attn_out, int64_t S);

    ggml_tensor* forward_full(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* pos_tensor,
        ggml_tensor* mask,
        nn::KVCache* kv_cache,
        int layer_idx,
        ggml_backend_t selected_backend = nullptr);

    ggml_tensor* forward_decode(
        nn::Context& context,
        ggml_tensor* x,
        nn::KVCache& kv_cache,
        int layer_idx,
        ggml_tensor* pos_tensor,
        ggml_tensor* valid_len_tensor);
};

struct MossGPT2MLP : public nn::Module<MossGPT2MLP> {
    nn::Linear& fc_in = submodule<nn::Linear>("in");
    nn::Linear& fc_out = submodule<nn::Linear>("out");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x);
};

struct MossGPT2Block : public nn::Module<MossGPT2Block> {
    nn::LayerNorm& ln1 = submodule<nn::LayerNorm>("ln1", 1e-5f);
    MossGPT2Attention& attn = submodule<MossGPT2Attention>("attn");
    nn::LayerNorm& ln2 = submodule<nn::LayerNorm>("ln2", 1e-5f);
    MossGPT2MLP& mlp = submodule<MossGPT2MLP>("mlp");

    void configure(int hidden, int heads, float rope_base, float norm_eps, bool high_sensitivity);

    ggml_tensor* forward_full(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* pos_tensor,
        ggml_tensor* mask,
        nn::KVCache* kv_cache,
        int layer_idx,
        ggml_backend_t selected_backend = nullptr);

    ggml_tensor* forward_decode(
        nn::Context& context,
        ggml_tensor* x,
        nn::KVCache& kv_cache,
        int layer_idx,
        ggml_tensor* pos_tensor,
        ggml_tensor* valid_len_tensor);
};

struct MossLMGenerationParams {
    int nq = 16;
    int max_new_frames = 375;
    bool do_sample = true;
    float text_temperature = 1.0f;
    float text_top_p = 1.0f;
    int text_top_k = 50;
    float audio_temperature = 0.8f;
    float audio_top_p = 0.95f;
    int audio_top_k = 25;
    float audio_repetition_penalty = 1.2f;
    std::string dump_dir;
};

struct MossLMGenerateResult {
    // [generated_frames, n_vq] row-major (frame t at t * n_vq + ch)
    std::vector<int32_t> audio_tokens;
    int generated_frames = 0;
    bool hit_eos = false;
};

class MossTTSNanoLM : public nn::Module<MossTTSNanoLM> {
public:
    MossLMConfig config;

    nn::Embedding* wte = nullptr;
    nn::ModuleList<nn::Embedding>* audio_embeddings = nullptr;

    nn::ModuleList<MossGPT2Block>* global_layers = nullptr;
    nn::LayerNorm* global_ln_f = nullptr;

    nn::ModuleList<MossGPT2Block>* local_layers = nullptr;
    nn::LayerNorm* local_ln_f = nullptr;

    MossTTSNanoLM();
    explicit MossTTSNanoLM(const MossLMConfig& cfg);
    ~MossTTSNanoLM() override;

    void configure(const MossLMConfig& cfg);
    bool load(const std::string& gguf_path, ggml_backend_t target_backend);

    // prompt_matrix: [seq_len, n_vq + 1] row-major:
    //   row t col 0 = text token id, row t cols 1..n_vq = audio token ids (1024 = audio_pad).
    MossLMGenerateResult generate(
        const std::vector<int32_t>& prompt_matrix,
        int prompt_len,
        const MossLMGenerationParams& params,
        ggml_backend_t target_backend,
        std::mt19937_64& rng,
        nn::Workspace* workspace = nullptr,
        const std::function<void(const int32_t* frame_codes, int nq, int frame_idx)>& on_frame = nullptr);

private:
    struct DecodeScratch;

    std::unique_ptr<nn::HostEmbeddingTable> text_emb_host_;
    std::vector<std::unique_ptr<nn::HostEmbeddingTable>> audio_emb_hosts_;
    std::unique_ptr<DecodeScratch> scratch_;
    std::shared_ptr<const nn::StateDict> weights_;

    void embed_rows(
        const int32_t* rows_nvq1,
        int n_rows,
        std::vector<float>& out_emb,
        std::vector<float>& tmp_row) const;
};

} // namespace moss_tts_nano
