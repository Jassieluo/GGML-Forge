#pragma once

#include "nn/nn.h"
#include "providers/indextts/models/common.h"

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

class IndexSemanticCodecModel final : public nn::Module<IndexSemanticCodecModel> {
public:
    nn::Parameter& vq_cb = parameter("vq_cb", nn::Parameter::required());
    nn::Conv1d& vq_op = submodule<nn::Conv1d>("vq_op");

    nn::Conv1d& dec_emb = submodule<nn::Conv1d>("dec_emb");
    nn::LayerNorm& dec_n = submodule<nn::LayerNorm>("dec_n");
    nn::ModuleList<IndexConvNeXtBlock>& dec_b = submodule<nn::ModuleList<IndexConvNeXtBlock>>("dec_b");
    nn::LayerNorm& dec_fn = submodule<nn::LayerNorm>("dec_fn");
    nn::Linear& dec_proj = submodule<nn::Linear>("dec_proj");

    nn::Conv1d& up = submodule<nn::Conv1d>("up");

    explicit IndexSemanticCodecModel(const SemanticCodecConfig& cfg = {});

    bool load(const std::string& gguf_path, ggml_backend_t backend);
    bool is_loaded() const noexcept { return loaded_; }

    // Input: discrete mel/semantic codes [T].
    // Returns S_infer of shape [2*T * 1024] row-major (1024 fastest).
    std::vector<float> decode(
        const int32_t* codes,
        int n_codes,
        ggml_backend_t backend,
        nn::Workspace* workspace = nullptr
    ) const;

    const SemanticCodecConfig& config() const noexcept { return cfg_; }

private:
    SemanticCodecConfig cfg_;
    ggml_backend_t backend_ = nullptr;
    std::shared_ptr<const nn::StateDict> weights_;
    bool loaded_ = false;
};

} // namespace indextts
