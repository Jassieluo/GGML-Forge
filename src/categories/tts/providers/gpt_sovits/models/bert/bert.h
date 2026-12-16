#pragma once

#include "providers/gpt_sovits/models/debug.h"
#include "providers/gpt_sovits/models/model_profile.h"
#include "nn/nn.h"

struct gguf_context;

namespace gpt_sovits {

// RoBERTa BERT Graph Builder
struct BertModel : public nn::Module<BertModel> {
    nn::TransformerEncoder& encoder = submodule<nn::TransformerEncoder>(
        "encoder", 22, 16, 64, nn::ActivationType::GELU_ERF, 1e-12f, false);
    nn::Embedding& word_embeddings = submodule<nn::Embedding>("word_embeddings");
    nn::Embedding& position_embeddings = submodule<nn::Embedding>("position_embeddings");
    nn::Embedding& token_type_embeddings = submodule<nn::Embedding>("token_type_embeddings");
    nn::LayerNorm& embeddings_ln = submodule<nn::LayerNorm>("embeddings_ln");
    int n_heads = 0;
    int hidden_dim = 0;

    BertModel() {
        embeddings_ln.eps = 1e-12f;
        for (size_t idx : {size_t{0}, encoder.layers.size() - 1}) {
            encoder.layers[idx].self_attn.v_proj.weight.set_sensitivity(
                nn::Parameter::Sensitivity::high);
            encoder.layers[idx].self_attn.out_proj.weight.set_sensitivity(
                nn::Parameter::Sensitivity::high);
        }
    }

    bool load(const std::string& path, ggml_backend_t backend);
    bool read_metadata(const struct gguf_context* ctx_gguf);
    struct ggml_tensor* forward(
        nn::Context& context,
        struct ggml_tensor* input_ids,
        struct ggml_tensor* position_ids,
        struct ggml_tensor* token_type_ids,
        ggml_backend_t backend);
};

class BertRunner {
public:
    BertRunner(BertModel& model, ggml_backend_t backend, nn::Workspace* workspace = nullptr)
        : model_(model), backend_(backend), workspace_(workspace) {}
    ggml_tensor* forward(ggml_context* output_context, const std::vector<int32_t>& input_ids);

private:
    BertModel& model_;
    ggml_backend_t backend_ = nullptr;
    nn::Workspace* workspace_ = nullptr;
};

} // namespace gpt_sovits
