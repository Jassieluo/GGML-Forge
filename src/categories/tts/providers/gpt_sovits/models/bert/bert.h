#pragma once

#include "providers/gpt_sovits/models/debug.h"
#include "providers/gpt_sovits/models/model_profile.h"
#include "nn/nn.h"
#include "runtime/workspace.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <string>
#include <vector>

struct gguf_context;

namespace gpt_sovits {

// RoBERTa BERT Graph Builder
struct BertModel : public nn::Module {
    nn::TransformerEncoder encoder{22, 16, 64, nn::ActivationType::GELU_ERF, 1e-12f, false};
    nn::Embedding word_embeddings;
    nn::Embedding position_embeddings;
    nn::Embedding token_type_embeddings;
    nn::LayerNorm embeddings_ln{1e-12f};
    int n_heads = 0;
    int hidden_dim = 0;

    NN_MODULE(encoder, word_embeddings, position_embeddings, token_type_embeddings, embeddings_ln)

    BertModel() {
        for (size_t idx : {size_t{0}, encoder.layers.size() - 1}) {
            encoder.layers[idx].self_attn.v_proj.weight.set_sensitivity(
                nn::Parameter::Sensitivity::high);
            encoder.layers[idx].self_attn.out_proj.weight.set_sensitivity(
                nn::Parameter::Sensitivity::high);
        }
    }

    bool load(const std::string& path, ggml_backend_t backend);
    bool read_metadata(const struct gguf_context* ctx_gguf);
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& input_ids,
        const tensor::Tensor& position_ids,
        const tensor::Tensor& token_type_ids);
};

class BertRunner {
public:
    BertRunner(BertModel& model, ggml_backend_t backend, runtime::Workspace* workspace = nullptr)
        : model_(model), backend_(backend), workspace_(workspace) {}
    ggml_tensor* forward(ggml_context* output_context, const std::vector<int32_t>& input_ids);

private:
    BertModel& model_;
    ggml_backend_t backend_ = nullptr;
    runtime::Workspace* workspace_ = nullptr;
};

} // namespace gpt_sovits
