#pragma once

#include "models/common.h"
#include "models/speaker_encoder.h"
#include "runtime/workspace.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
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

struct Qwen3TTSTextProjection : public nn::Module {
    nn::Linear linear_fc1;
    nn::Linear linear_fc2;

    NN_MODULE(linear_fc1, linear_fc2)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input) {
        const tensor::Tensor h = linear_fc1.forward(context, input).silu();
        return linear_fc2.forward(context, h);
    }
};

struct Qwen3TTSCodePredictorInner : public nn::Module {
    std::vector<nn::Embedding> codec_embedding;
    std::vector<Qwen3DecoderLayer> layers;
    nn::RMSNorm norm;

    NN_MODULE(codec_embedding, layers, norm)

    void configure(const Qwen3TTSTalkerConfig& cfg);
};

struct Qwen3TTSCodePredictor : public nn::Module {
    std::optional<nn::Linear> small_to_mtp_projection;
    Qwen3TTSCodePredictorInner model;
    std::vector<nn::Linear> lm_head;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("mtp_proj", self.small_to_mtp_projection);
        fn("model", self.model);
        fn("lm_head", self.lm_head);
    }

    void configure(const Qwen3TTSTalkerConfig& cfg);
    tensor::Tensor project_input(tensor::Context& context, const tensor::Tensor& input) {
        return small_to_mtp_projection ? small_to_mtp_projection->forward(context, input) : input;
    }
};

struct Qwen3TextEmbedding : public nn::Module {
    nn::Parameter weight = nn::Parameter::optional(
        std::nullopt, nn::Parameter::Usage::embedding_weight);

    NN_MODULE(weight)
};

struct Qwen3TTSTalkerInner : public nn::Module {
    Qwen3TextEmbedding text_embedding;
    nn::Embedding codec_embedding;
    std::vector<Qwen3DecoderLayer> layers;
    nn::RMSNorm norm;

    NN_MODULE(text_embedding, codec_embedding, layers, norm)

    void configure(const Qwen3TTSTalkerConfig& cfg);
};

struct Qwen3TTSTalkerSubmodule : public nn::Module {
    Qwen3TTSTextProjection text_projection;
    nn::Linear codec_head;
    Qwen3TTSTalkerInner model;
    Qwen3TTSCodePredictor code_predictor;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("text_projection", self.text_projection);
        fn("codec_head", self.codec_head);
        fn("model", self.model);
        fn("cp", self.code_predictor);
    }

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

class Qwen3TTSTalkerModel : public nn::Module {
public:
    Qwen3TTSTalkerConfig config;
    std::optional<Qwen3TTSSpeakerEncoder> speaker_encoder;
    Qwen3TTSTalkerSubmodule talker;

    NN_MODULE(talker, speaker_encoder)

    Qwen3TTSTalkerModel();
    explicit Qwen3TTSTalkerModel(const Qwen3TTSTalkerConfig& cfg);
    ~Qwen3TTSTalkerModel();

    void configure(const Qwen3TTSTalkerConfig& cfg);
    bool load(const std::string& path, ggml_backend_t backend);

    bool extract_speaker_embedding(
        const float* audio_24k,
        size_t sample_count,
        ggml_backend_t target_backend,
        runtime::Workspace* workspace,
        std::vector<float>& out_embedding
    );

    // Generate [T, 16] codec frames (flattened row-major [t * 16 + g]).
    // Optional on_frame callback receives (frame_codes, frame_idx).
    std::vector<int32_t> generate(
        const Qwen3TTSTalkerPrompt& prompt,
        const Qwen3TTSSamplingParams& sampling,
        ggml_backend_t target_backend,
        std::mt19937_64& rng,
        runtime::Workspace* workspace = nullptr,
        const std::function<void(const int32_t*, int)>& on_frame = nullptr
    );

private:
    nn::HostEmbeddingTable host_text_emb_;
    bool lookup_text_embeddings_f32(const std::vector<int32_t>& ids, std::vector<float>& out) const;

    struct DecodeScratch;
    std::unique_ptr<DecodeScratch> scratch_;
};

} // namespace qwen3_tts
