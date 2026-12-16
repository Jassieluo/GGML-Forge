#pragma once

#include "nn/nn.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct gguf_context;

namespace gpt_sovits {

// Chinese G2PW Polyphonic Disambiguation Model (bert-base-chinese + conditional descriptor head)
struct G2pWModel : public nn::Module<G2pWModel> {
    nn::TransformerEncoder& encoder = submodule<nn::TransformerEncoder>(
        "encoder", 12, 12, 64, nn::ActivationType::GELU, 1e-12f, false);
    nn::Embedding& word_embeddings = submodule<nn::Embedding>("word_embeddings");
    nn::Embedding& position_embeddings = submodule<nn::Embedding>("position_embeddings");
    nn::Embedding& token_type_embeddings = submodule<nn::Embedding>("token_type_embeddings");
    nn::LayerNorm& embeddings_ln = submodule<nn::LayerNorm>("embeddings_ln");
    nn::Linear& pos_classifier = submodule<nn::Linear>("pos_classifier");
    nn::Linear& classifier = submodule<nn::Linear>("classifier");
    nn::Parameter& descriptor_weights = parameter(
        "descriptor_weights",
        nn::Parameter::required(std::nullopt, nn::Parameter::Usage::lookup_table));

    int n_heads = 12;
    int n_layers = 12;
    int hidden_dim = 768;
    int num_pos = 11;

    std::unordered_map<char32_t, int32_t> char_to_id;
    std::vector<std::string> phoneme_labels;
    std::vector<uint32_t> char_offsets;
    std::vector<uint32_t> pair_phoneme_ids;
    std::vector<float> descriptor_weights_host;

    G2pWModel() { embeddings_ln.eps = 1e-12f; }

    bool load(const std::string& path, ggml_backend_t backend);
    bool read_metadata(const struct gguf_context* ctx_gguf);

    // Returns {pos_logits [num_pos, n_queries], phoneme_logits [n_labels, n_queries]}
    std::pair<struct ggml_tensor*, struct ggml_tensor*> forward_queries(
        nn::Context& context,
        struct ggml_tensor* input_ids,
        struct ggml_tensor* position_ids,
        struct ggml_tensor* token_type_ids,
        struct ggml_tensor* query_positions,
        ggml_backend_t backend);
};

class G2pWRunner {
public:
    G2pWRunner(G2pWModel& model, ggml_backend_t backend, nn::Workspace* workspace = nullptr);
    ~G2pWRunner();

    G2pWRunner(const G2pWRunner&) = delete;
    G2pWRunner& operator=(const G2pWRunner&) = delete;

    std::vector<std::string> predict(
        const std::vector<int32_t>& input_ids,
        const std::vector<int32_t>& query_positions,
        const std::vector<int32_t>& char_ids);

private:
    G2pWModel& model_;
    ggml_backend_t backend_ = nullptr;
    std::unique_ptr<nn::Executor> executor_;
};

} // namespace gpt_sovits
