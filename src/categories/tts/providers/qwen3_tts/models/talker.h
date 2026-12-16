#pragma once

#include "models/common.h"
#include "models/speaker_encoder.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen3_tts {

struct Qwen3TTSTalkerConfig {
    std::string tts_model_type = "base"; // base | custom_voice | voice_design
    std::string tts_model_size = "1b7";
    bool has_speaker_encoder = true;
    int speaker_enc_dim = 2048;

    // Talker LM
    int talker_hidden_size = 2048;
    int talker_intermediate_size = 6144;
    int talker_num_layers = 28;
    int talker_num_heads = 16;
    int talker_num_kv_heads = 8;
    int talker_head_dim = 128;
    int talker_vocab_size = 3072;
    int talker_max_pos = 32768;
    float talker_rms_norm_eps = 1e-6f;
    float talker_rope_theta = 1000000.0f;
    int text_hidden_size = 2048;
    int text_vocab_size = 151936;
    int num_code_groups = 16;

    // Code Predictor (MTP)
    int cp_hidden_size = 1024;
    int cp_intermediate_size = 3072;
    int cp_num_layers = 5;
    int cp_num_heads = 16;
    int cp_num_kv_heads = 8;
    int cp_head_dim = 128;
    int cp_vocab_size = 2048;
    int cp_max_pos = 65536;
    float cp_rms_norm_eps = 1e-6f;
    float cp_rope_theta = 1000000.0f;

    // Special token IDs
    int32_t tts_pad_token_id = 151671;
    int32_t tts_bos_token_id = 151672;
    int32_t tts_eos_token_id = 151673;
    int32_t codec_pad_id = 2148;
    int32_t codec_bos_id = 2149;
    int32_t codec_eos_token_id = 2150;
    int32_t codec_think_id = 2154;
    int32_t codec_nothink_id = 2155;
    int32_t codec_think_bos_id = 2156;
    int32_t codec_think_eos_id = 2157;

    std::unordered_map<std::string, int32_t> language_ids;
    std::unordered_map<std::string, int32_t> speaker_ids;
    std::unordered_map<std::string, std::string> speaker_dialects;
};

struct Qwen3TTSTextProjection : public nn::Module<Qwen3TTSTextProjection> {
    nn::Linear& linear_fc1 = submodule<nn::Linear>("linear_fc1");
    nn::Linear& linear_fc2 = submodule<nn::Linear>("linear_fc2");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input) {
        ggml_tensor* h = linear_fc1.forward(context, input);
        h = ggml_silu(context.native_handle(), h);
        return linear_fc2.forward(context, h);
    }
};

struct Qwen3TTSCodePredictorInner : public nn::Module<Qwen3TTSCodePredictorInner> {
    nn::ModuleList<nn::Embedding>& codec_embedding =
        submodule<nn::ModuleList<nn::Embedding>>("codec_embedding");
    nn::ModuleList<Qwen3DecoderLayer>& layers =
        submodule<nn::ModuleList<Qwen3DecoderLayer>>("layers");
    Qwen3RMSNorm& norm = submodule<Qwen3RMSNorm>("norm");

    void configure(const Qwen3TTSTalkerConfig& cfg);
};

struct Qwen3TTSCodePredictor : public nn::Module<Qwen3TTSCodePredictor> {
    nn::Linear* small_to_mtp_projection = nullptr;
    Qwen3TTSCodePredictorInner& model = submodule<Qwen3TTSCodePredictorInner>("model");
    nn::ModuleList<nn::Linear>& lm_head = submodule<nn::ModuleList<nn::Linear>>("lm_head");

    void configure(const Qwen3TTSTalkerConfig& cfg);
    ggml_tensor* project_input(nn::Context& context, ggml_tensor* input) {
        return small_to_mtp_projection ? small_to_mtp_projection->forward(context, input) : input;
    }
};

struct Qwen3TextEmbedding : public nn::Module<Qwen3TextEmbedding> {
    nn::Parameter& weight = parameter("weight", nn::Parameter::optional(
        std::nullopt, nn::Parameter::Usage::embedding_weight));
};

struct Qwen3TTSTalkerInner : public nn::Module<Qwen3TTSTalkerInner> {
    Qwen3TextEmbedding& text_embedding = submodule<Qwen3TextEmbedding>("text_embedding");
    nn::Embedding& codec_embedding = submodule<nn::Embedding>("codec_embedding");
    nn::ModuleList<Qwen3DecoderLayer>& layers =
        submodule<nn::ModuleList<Qwen3DecoderLayer>>("layers");
    Qwen3RMSNorm& norm = submodule<Qwen3RMSNorm>("norm");

    void configure(const Qwen3TTSTalkerConfig& cfg);
};

struct Qwen3TTSTalkerSubmodule : public nn::Module<Qwen3TTSTalkerSubmodule> {
    Qwen3TTSTextProjection& text_projection = submodule<Qwen3TTSTextProjection>("text_projection");
    nn::Linear& codec_head = submodule<nn::Linear>("codec_head");
    Qwen3TTSTalkerInner& model = submodule<Qwen3TTSTalkerInner>("model");
    Qwen3TTSCodePredictor& code_predictor = submodule<Qwen3TTSCodePredictor>("cp");

    void configure(const Qwen3TTSTalkerConfig& cfg);
};

struct Qwen3TTSSamplingParams {
    bool do_sample = true;
    int top_k = 50;
    float top_p = 1.0f;
    float temperature = 0.9f;
    float repetition_penalty = 1.05f;

    bool subtalker_do_sample = true;
    int subtalker_top_k = 50;
    float subtalker_top_p = 1.0f;
    float subtalker_temperature = 0.9f;

    int max_new_tokens = 2048;
    int min_new_tokens = 2;
    bool greedy_override = false;
    std::string dump_dir;
};

struct Qwen3TTSTalkerPrompt {
    std::vector<int32_t> target_text_body; // target text token IDs (slice 3:-5)
    std::vector<int32_t> ref_text_body;    // optional ICL ref text token IDs (slice 3:-2)
    std::vector<int32_t> instruct_ids;     // optional full instruct token IDs
    std::vector<int32_t> role_prefix_ids;  // <|im_start|> assistant \n

    std::string language = "auto";
    std::string speaker;
    bool x_vector_only = false;
    bool non_streaming_mode = false;

    std::vector<float> speaker_embedding;  // 2048-d if speaker encoder extracted
    std::vector<int32_t> ref_codes;        // flattened [T_ref, 16] if ICL
    int ref_code_frames = 0;
};

class Qwen3TTSTalkerModel : public nn::Module<Qwen3TTSTalkerModel> {
public:
    Qwen3TTSTalkerConfig config;
    Qwen3TTSSpeakerEncoder* speaker_encoder = nullptr;
    Qwen3TTSTalkerSubmodule* talker = nullptr;

    Qwen3TTSTalkerModel();
    explicit Qwen3TTSTalkerModel(const Qwen3TTSTalkerConfig& cfg);
    ~Qwen3TTSTalkerModel() override;

    void configure(const Qwen3TTSTalkerConfig& cfg);
    bool load(const std::string& path, ggml_backend_t backend);

    bool extract_speaker_embedding(
        const float* audio_24k,
        size_t sample_count,
        ggml_backend_t target_backend,
        nn::Workspace* workspace,
        std::vector<float>& out_embedding
    );

    // Generate [T, 16] codec frames (flattened row-major [t * 16 + g]).
    // Optional on_frame callback receives (frame_codes, frame_idx).
    std::vector<int32_t> generate(
        const Qwen3TTSTalkerPrompt& prompt,
        const Qwen3TTSSamplingParams& sampling,
        ggml_backend_t target_backend,
        std::mt19937_64& rng,
        nn::Workspace* workspace = nullptr,
        const std::function<void(const int32_t*, int)>& on_frame = nullptr
    );

private:
    struct TextEmbeddingStore;
    std::unique_ptr<TextEmbeddingStore> text_emb_store_;
    bool lookup_text_embeddings_f32(const std::vector<int32_t>& ids, std::vector<float>& out) const;

    struct DecodeScratch;
    std::unique_ptr<DecodeScratch> scratch_;
};

} // namespace qwen3_tts
