#pragma once

#include "nn/nn.h"

#include <string>
#include <utility>
#include <vector>

struct gguf_context;

namespace gpt_sovits {

// English G2P Seq2Seq GRU Model (g2p_en checkpoint20)
struct G2pEnModel : public nn::Module<G2pEnModel> {
    nn::Embedding& enc_emb = submodule<nn::Embedding>("enc_emb");
    nn::GRUCell& enc_gru = submodule<nn::GRUCell>("enc_gru");
    nn::Embedding& dec_emb = submodule<nn::Embedding>("dec_emb");
    nn::GRUCell& dec_gru = submodule<nn::GRUCell>("dec_gru");
    nn::Linear& fc = submodule<nn::Linear>("fc");

    int hidden_dim = 256;
    int max_decode_steps = 20;

    bool load(const std::string& path, ggml_backend_t backend);
    bool read_metadata(const struct gguf_context* ctx_gguf);

    struct ggml_tensor* encode(
        nn::Context& context,
        struct ggml_tensor* input_ids,
        struct ggml_tensor* h0);

    std::pair<struct ggml_tensor*, struct ggml_tensor*> decode_step(
        nn::Context& context,
        struct ggml_tensor* token_id,
        struct ggml_tensor* hidden);
};

class G2pEnRunner {
public:
    G2pEnRunner(G2pEnModel& model, ggml_backend_t backend, nn::Workspace* workspace = nullptr);
    ~G2pEnRunner();

    G2pEnRunner(const G2pEnRunner&) = delete;
    G2pEnRunner& operator=(const G2pEnRunner&) = delete;

    std::vector<std::string> predict(const std::string& word);

private:
    bool ensure_decoder_graph();

    G2pEnModel& model_;
    ggml_backend_t backend_ = nullptr;
    nn::Workspace* workspace_ = nullptr;

    // Reusable single-step autoregressive decoder graph
    nn::Context dec_context_;
    struct ggml_tensor* dec_token_id_ = nullptr;
    struct ggml_tensor* dec_h_in_ = nullptr;
    struct ggml_tensor* dec_h_out_ = nullptr;
    struct ggml_tensor* dec_logits_ = nullptr;
    struct ggml_cgraph* dec_gf_ = nullptr;
    std::unique_ptr<nn::Executor> dec_executor_;
};

} // namespace gpt_sovits
