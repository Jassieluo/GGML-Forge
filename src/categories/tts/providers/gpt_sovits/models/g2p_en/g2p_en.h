#pragma once

#include "nn/nn.h"
#include "runtime/graph.h"
#include "runtime/workspace.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <string>
#include <utility>
#include <vector>

struct gguf_context;

namespace gpt_sovits {

// English G2P Seq2Seq GRU Model (g2p_en checkpoint20)
struct G2pEnModel : public nn::Module {
    nn::Embedding enc_emb;
    nn::GRUCell enc_gru;
    nn::Embedding dec_emb;
    nn::GRUCell dec_gru;
    nn::Linear fc;

    int hidden_dim = 256;
    int max_decode_steps = 20;

    NN_MODULE(enc_emb, enc_gru, dec_emb, dec_gru, fc)

    bool load(const std::string& path, ggml_backend_t backend);
    bool read_metadata(const struct gguf_context* ctx_gguf);

    tensor::Tensor encode(
        tensor::Context& context,
        const tensor::Tensor& input_ids,
        const tensor::Tensor& h0);

    std::pair<tensor::Tensor, tensor::Tensor> decode_step(
        tensor::Context& context,
        const tensor::Tensor& token_id,
        const tensor::Tensor& hidden);
};

class G2pEnRunner {
public:
    G2pEnRunner(G2pEnModel& model, ggml_backend_t backend, runtime::Workspace* workspace = nullptr);
    ~G2pEnRunner();

    G2pEnRunner(const G2pEnRunner&) = delete;
    G2pEnRunner& operator=(const G2pEnRunner&) = delete;

    std::vector<std::string> predict(const std::string& word);

private:
    bool ensure_decoder_graph();

    G2pEnModel& model_;
    ggml_backend_t backend_ = nullptr;
    runtime::Workspace* workspace_ = nullptr;

    // Reusable single-step autoregressive decoder graph
    runtime::Graph dec_graph_;
    tensor::Tensor dec_token_id_;
    tensor::Tensor dec_h_in_;
    tensor::Tensor dec_h_out_;
    tensor::Tensor dec_logits_;
};

} // namespace gpt_sovits
