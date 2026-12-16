#pragma once

#include "nn/nn.h"
#include "providers/indextts/models/common.h"

#include <memory>
#include <string>
#include <vector>

namespace indextts {

struct W2VBertConfig {
    int num_layers = 17; // layers 0..16 only (infer_v2_5 extracts hidden_states[17])
    int hidden_size = 1024;
    int intermediate_size = 4096;
    int num_heads = 16;
    int head_dim = 64;
    int feat_in_dim = 160;
    int conv_kernel_size = 31;
    int left_max_pos = 64;
    int right_max_pos = 8;
    float norm_eps = 1e-5f;
};

struct W2VBertFFN : public nn::Module<W2VBertFFN> {
    nn::Linear& inter = submodule<nn::Linear>("inter");
    nn::Linear& out = submodule<nn::Linear>("out");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x) {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* h = indextts_linear_forward(context, inter, x);
        h = ggml_silu(ctx, h);
        return indextts_linear_forward(context, out, h);
    }
};

struct W2VBertConvModule : public nn::Module<W2VBertConvModule> {
    IndexLayerNorm& ln;
    nn::Conv1d& pw1 = submodule<nn::Conv1d>("pw1");
    IndexCausalConv1d& dw;
    IndexLayerNorm& dw_ln;
    nn::Conv1d& pw2 = submodule<nn::Conv1d>("pw2");
    int hidden_size = 1024;

    explicit W2VBertConvModule(int dim, int k_size, float eps)
        : ln(submodule<IndexLayerNorm>("ln", eps)),
          dw(submodule<IndexCausalConv1d>("dw", k_size, 1, 1, dim)),
          dw_ln(submodule<IndexLayerNorm>("dw_ln", eps)),
          hidden_size(dim) {
        pw1.stride = 1;
        pw1.padding = 0;
        pw2.stride = 1;
        pw2.padding = 0;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x, ggml_backend_t backend);
};

struct W2VBertAttention : public nn::Module<W2VBertAttention> {
    nn::Linear& q = submodule<nn::Linear>("q");
    nn::Linear& k = submodule<nn::Linear>("k");
    nn::Linear& v = submodule<nn::Linear>("v");
    nn::Linear& out = submodule<nn::Linear>("out");
    nn::Parameter& dist_emb = parameter("dist_emb", nn::Parameter::required());
    W2VBertConfig cfg;

    explicit W2VBertAttention(const W2VBertConfig& c) : cfg(c) {}

    ggml_tensor* forward(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* rel_flat_idx,
        ggml_backend_t backend
    );
};

struct W2VBertLayer : public nn::Module<W2VBertLayer> {
    IndexLayerNorm& ffn1_ln;
    W2VBertFFN& ffn1 = submodule<W2VBertFFN>("ffn1");
    IndexLayerNorm& attn_ln;
    W2VBertAttention& attn;
    W2VBertConvModule& conv;
    IndexLayerNorm& ffn2_ln;
    W2VBertFFN& ffn2 = submodule<W2VBertFFN>("ffn2");
    IndexLayerNorm& final_ln;

    explicit W2VBertLayer(const W2VBertConfig& c)
        : ffn1_ln(submodule<IndexLayerNorm>("ffn1_ln", c.norm_eps)),
          attn_ln(submodule<IndexLayerNorm>("attn_ln", c.norm_eps)),
          attn(submodule<W2VBertAttention>("attn", c)),
          conv(submodule<W2VBertConvModule>("conv", c.hidden_size, c.conv_kernel_size, c.norm_eps)),
          ffn2_ln(submodule<IndexLayerNorm>("ffn2_ln", c.norm_eps)),
          final_ln(submodule<IndexLayerNorm>("final_ln", c.norm_eps)) {}

    ggml_tensor* forward(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* rel_flat_idx,
        ggml_backend_t backend
    );
};

class IndexW2VBertModel final : public nn::Module<IndexW2VBertModel> {
public:
    IndexLayerNorm& fp_ln;
    nn::Linear& fp_proj = submodule<nn::Linear>("fp_proj");
    nn::ModuleList<W2VBertLayer>& layers = submodule<nn::ModuleList<W2VBertLayer>>("L");
    nn::Parameter& sem_mean = parameter("sem_mean", nn::Parameter::required());
    nn::Parameter& sem_std = parameter("sem_std", nn::Parameter::required());

    explicit IndexW2VBertModel(const W2VBertConfig& cfg = {});

    bool load(const std::string& gguf_path, ggml_backend_t backend);
    bool is_loaded() const noexcept { return loaded_; }

    // Input features: [n_frames * 160] row-major (160 fastest).
    // Returns normalized hidden_states[17] of shape [n_frames * 1024] (1024 fastest).
    std::vector<float> encode(
        const float* features_160,
        int n_frames,
        ggml_backend_t backend,
        nn::Workspace* workspace = nullptr
    ) const;

    const W2VBertConfig& config() const noexcept { return cfg_; }

private:
    W2VBertConfig cfg_;
    ggml_backend_t backend_ = nullptr;
    std::shared_ptr<const nn::StateDict> weights_;
    bool loaded_ = false;
};

} // namespace indextts
