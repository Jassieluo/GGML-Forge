#pragma once

#include "providers/fish_speech/models/common.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace fish_speech {

struct DualARConfig {
    int vocab_size = 155776;
    int dim = 2560;
    int intermediate_size = 9728;
    int n_layer = 36;
    int n_head = 32;
    int n_kv_heads = 8;
    int head_dim = 128;
    float rope_base = 1000000.0f;
    float norm_eps = 1e-6f;
    int max_seq_len = 32768;
    bool attention_qk_norm = true;
    bool scale_codebook_embeddings = true;
    bool norm_fastlayer_input = true;

    int semantic_begin_id = 151678;
    int semantic_end_id = 155773;
    int im_end_id = 151645;

    int codebook_size = 4096;
    int num_codebooks = 10;

    int n_fast_layer = 4;
    int fast_dim = 2560;
    int fast_intermediate_size = 9728;
    int fast_n_head = 32;
    int fast_n_kv_heads = 8;
    int fast_head_dim = 128;
    bool fast_attention_qk_norm = false;
};

struct FishOptionalEmbedding : public nn::Module<FishOptionalEmbedding> {
    nn::Parameter& weight = parameter("weight", nn::Parameter::optional(
        std::nullopt, nn::Parameter::Usage::embedding_weight));
};

struct DualARGenerationParams {
    int max_new_tokens = 1024;
    float temperature = 0.7f;
    float top_p = 0.7f;
    int top_k = 30;
    int ras_win_size = 10;
    float ras_high_temp = 1.0f;
    float ras_high_top_p = 0.9f;
    int chunk_frames = 0; // Optional streaming callback granularity in frames (0 = default)
    std::string dump_dir;
};

struct DualARGenerateResult {
    // [num_codebooks, generated_frames] stored frame-major: frame t at t * num_codebooks + cb
    std::vector<int32_t> codes;
    int generated_frames = 0;
    bool hit_im_end = false;
};

class DualARModel : public nn::Module<DualARModel> {
public:
    DualARConfig config;

    FishOptionalEmbedding* embeddings = nullptr;
    FishOptionalEmbedding* codebook_embeddings = nullptr;
    nn::ModuleList<FishTransformerBlock>* layers = nullptr;
    FishRMSNorm* norm = nullptr;

    FishOptionalEmbedding* fast_embeddings = nullptr;
    nn::Linear* fast_project_in = nullptr;
    nn::ModuleList<FishTransformerBlock>* fast_layers = nullptr;
    FishRMSNorm* fast_norm = nullptr;
    nn::Linear* fast_output = nullptr;

    DualARModel();
    explicit DualARModel(const DualARConfig& cfg);
    ~DualARModel() override;

    void configure(const DualARConfig& cfg);
    bool load(const std::string& path, ggml_backend_t target_backend);

    // prompt_matrix: [num_codebooks + 1, T] stored column-major by time:
    //   token t has main token id at prompt_matrix[t * (C + 1) + 0]
    //   and codebook indices 0..C-1 at prompt_matrix[t * (C + 1) + 1 + c].
    DualARGenerateResult generate(
        const std::vector<int32_t>& prompt_matrix,
        int prompt_len,
        const DualARGenerationParams& params,
        ggml_backend_t target_backend,
        std::mt19937_64& rng,
        nn::Workspace* workspace = nullptr,
        const std::function<void(const int32_t* frame_codes, int num_codebooks, int frame_idx)>& on_frame = nullptr
    );

    static int sample_top_k_top_p(
        const float* logits,
        int vocab,
        float temperature,
        float top_p,
        int top_k,
        std::mt19937_64& rng,
        std::vector<std::pair<float, int32_t>>& work_buf
    );

private:
    struct HostEmbeddingTable;
    struct DecodeScratch;

    std::unique_ptr<HostEmbeddingTable> slow_emb_store_;
    std::unique_ptr<HostEmbeddingTable> codebook_emb_store_;
    std::unique_ptr<HostEmbeddingTable> fast_emb_store_;

    ggml_context* active_head_ctx_ = nullptr;
    ggml_backend_buffer_t active_head_buf_ = nullptr;
    ggml_tensor* active_lm_head_ = nullptr; // [dim, 1 + codebook_size]: row 0 = im_end, rows 1.. = semantic_begin..end
    std::vector<int32_t> active_token_ids_; // size = 1 + codebook_size

    std::unique_ptr<DecodeScratch> scratch_;

    void free_active_head();
    bool build_input_embeddings_f32(const int32_t* cols, int T, std::vector<float>& out) const;
};

} // namespace fish_speech
