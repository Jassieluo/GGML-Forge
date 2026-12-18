#pragma once

#include "io/state_dict.h"
#include "nn/nn.h"
#include "ops/ops.h"
#include "runtime/workspace.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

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

struct MossGPT2Attention : public nn::Module {
    nn::Linear c_attn;
    nn::Linear c_proj;

    int hidden_size = 768;
    int num_heads = 12;
    int head_dim = 64;
    float rope_base = 10000.0f;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("qkv", self.c_attn);
        fn("proj", self.c_proj);
    }

    void project_qkv(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& pos_tensor,
        tensor::Tensor& out_q,
        tensor::Tensor& out_k,
        tensor::Tensor& out_v);

    tensor::Tensor finish_output(
        tensor::Context& context, const tensor::Tensor& attn_out, int64_t S, int64_t B, bool was_2d);

    tensor::Tensor forward_full(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& mask,
        nn::KVCache* kv_cache,
        int layer_idx);

    tensor::Tensor forward_decode(
        tensor::Context& context,
        const tensor::Tensor& x,
        nn::KVCache& kv_cache,
        int layer_idx,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& valid_len_tensor);
};

struct MossGPT2MLP : public nn::Module {
    nn::Linear fc_in;
    nn::Linear fc_out;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("in", self.fc_in);
        fn("out", self.fc_out);
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x);
};

struct MossGPT2Block : public nn::Module {
    nn::LayerNorm ln1{1e-5f};
    MossGPT2Attention attn;
    nn::LayerNorm ln2{1e-5f};
    MossGPT2MLP mlp;

    NN_MODULE(ln1, attn, ln2, mlp)

    void configure(int hidden, int heads, float rope_base, float norm_eps, bool high_sensitivity);

    tensor::Tensor forward_full(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& mask,
        nn::KVCache* kv_cache,
        int layer_idx);

    tensor::Tensor forward_decode(
        tensor::Context& context,
        const tensor::Tensor& x,
        nn::KVCache& kv_cache,
        int layer_idx,
        const tensor::Tensor& pos_tensor,
        const tensor::Tensor& valid_len_tensor);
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

class MossTTSNanoLM : public nn::Module {
public:
    MossLMConfig config;

    nn::Embedding wte;
    std::vector<nn::Embedding> audio_embeddings;

    std::vector<MossGPT2Block> global_layers;
    nn::LayerNorm global_ln_f;

    std::vector<MossGPT2Block> local_layers;
    nn::LayerNorm local_ln_f;

    MossTTSNanoLM();
    explicit MossTTSNanoLM(const MossLMConfig& cfg);
    ~MossTTSNanoLM();

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("wte", self.wte);
        fn("aemb", self.audio_embeddings);
        fn("g_h", self.global_layers);
        fn("g_ln_f", self.global_ln_f);
        fn("l_h", self.local_layers);
        fn("l_ln_f", self.local_ln_f);
    }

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
        runtime::Workspace* workspace = nullptr,
        const std::function<void(const int32_t* frame_codes, int nq, int frame_idx)>& on_frame = nullptr);

private:
    struct DecodeScratch;

    std::unique_ptr<nn::HostEmbeddingTable> text_emb_host_;
    std::vector<std::unique_ptr<nn::HostEmbeddingTable>> audio_emb_hosts_;
    std::unique_ptr<DecodeScratch> scratch_;
    std::shared_ptr<const io::StateDict> weights_;

    void embed_rows(
        const int32_t* rows_nvq1,
        int n_rows,
        std::vector<float>& out_emb,
        std::vector<float>& tmp_row) const;
};

} // namespace moss_tts_nano
