#pragma once

#include "nn/nn.h"
#include "providers/indextts/models/common.h"
#include "runtime/workspace.h"

#include <string>
#include <vector>

namespace indextts {

struct SemanticCodecConfig {
    int codebook_size = 8192;
    int codebook_dim = 8;
    int hidden_size = 1024;
    int vocos_dim = 384;
    int vocos_intermediate_dim = 2048;
    int vocos_num_layers = 12;
};

class IndexSemanticCodecModel final : public nn::Module {
public:
    nn::Parameter vq_cb = nn::Parameter::required();
    nn::Conv1d vq_op;

    nn::Conv1d dec_emb;
    nn::LayerNorm dec_n;
    std::vector<IndexConvNeXtBlock> dec_b;
    nn::LayerNorm dec_fn;
    nn::Linear dec_proj;

    nn::Conv1d up;

    NN_MODULE(vq_cb, vq_op, dec_emb, dec_n, dec_b, dec_fn, dec_proj, up)

    explicit IndexSemanticCodecModel(const SemanticCodecConfig& cfg = {});

    bool load(const std::string& gguf_path, ggml_backend_t backend);
    bool is_loaded() const noexcept { return loaded_; }

    // Input: discrete mel/semantic codes [T].
    // Returns S_infer of shape [2*T * 1024] row-major (1024 fastest).
    std::vector<float> decode(
        const int32_t* codes,
        int n_codes,
        ggml_backend_t backend,
        runtime::Workspace* workspace = nullptr
    ) const;

    const SemanticCodecConfig& config() const noexcept { return cfg_; }

private:
    SemanticCodecConfig cfg_;
    ggml_backend_t backend_ = nullptr;
    bool loaded_ = false;
};

} // namespace indextts
