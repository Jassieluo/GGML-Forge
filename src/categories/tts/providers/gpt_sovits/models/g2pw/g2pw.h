#pragma once

#include "nn/nn.h"
#include "runtime/workspace.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct gguf_context;

namespace gpt_sovits {

// Chinese G2PW Polyphonic Disambiguation Model (bert-base-chinese + conditional descriptor head)
struct G2pWModel : public nn::Module {
    nn::TransformerEncoder encoder{12, 12, 64, nn::ActivationType::GELU, 1e-12f, false};
    nn::Embedding word_embeddings;
    nn::Embedding position_embeddings;
    nn::Embedding token_type_embeddings;
    nn::LayerNorm embeddings_ln{1e-12f};
    nn::Linear pos_classifier;
    nn::Linear classifier;
    nn::Parameter descriptor_weights = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::lookup_table);

    int n_heads = 12;
    int n_layers = 12;
    int hidden_dim = 768;
    int num_pos = 11;

    std::unordered_map<char32_t, int32_t> char_to_id;
    std::vector<std::string> phoneme_labels;
    std::vector<uint32_t> char_offsets;
    std::vector<uint32_t> pair_phoneme_ids;
    std::vector<float> descriptor_weights_host;

    NN_MODULE(
        encoder, word_embeddings, position_embeddings, token_type_embeddings,
        embeddings_ln, pos_classifier, classifier, descriptor_weights)

    bool load(const std::string& path, ggml_backend_t backend);
    bool read_metadata(const struct gguf_context* ctx_gguf);

    // Returns {pos_logits [n_queries, num_pos], phoneme_logits [n_queries, n_labels]}
    std::pair<tensor::Tensor, tensor::Tensor> forward_queries(
        tensor::Context& context,
        const tensor::Tensor& input_ids,
        const tensor::Tensor& position_ids,
        const tensor::Tensor& token_type_ids,
        const tensor::Tensor& query_positions);
};

class G2pWRunner {
public:
    G2pWRunner(G2pWModel& model, ggml_backend_t backend, runtime::Workspace* workspace = nullptr);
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
    runtime::Workspace* workspace_ = nullptr;
};

} // namespace gpt_sovits
