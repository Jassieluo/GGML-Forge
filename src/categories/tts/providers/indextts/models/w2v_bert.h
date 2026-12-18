#pragma once

#include "nn/nn.h"
#include "providers/indextts/models/common.h"
#include "runtime/workspace.h"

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

struct W2VBertFFN : public nn::Module {
    nn::Linear inter;
    nn::Linear out;

    NN_MODULE(inter, out)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x) {
        return out.forward(context, inter.forward(context, x).silu());
    }
};

struct W2VBertConvModule : public nn::Module {
    nn::LayerNorm ln;
    nn::Conv1d pw1;
    nn::CausalConv1d dw;
    nn::LayerNorm dw_ln;
    nn::Conv1d pw2;
    int hidden_size = 1024;

    NN_MODULE(ln, pw1, dw, dw_ln, pw2)

    W2VBertConvModule() = default;
    explicit W2VBertConvModule(int dim, int k_size, float eps)
        : ln(eps),
          dw(k_size, 1, 1, dim, ggml_ops_ext::ops_pad_mode::constant, false),
          dw_ln(eps),
          hidden_size(dim) {
        pw1.stride = 1;
        pw1.padding = 0;
        pw2.stride = 1;
        pw2.padding = 0;
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x);
};

struct W2VBertAttention : public nn::Module {
    nn::Linear q;
    nn::Linear k;
    nn::Linear v;
    nn::Linear out;
    nn::Parameter dist_emb = nn::Parameter::required();
    W2VBertConfig cfg;

    NN_MODULE(q, k, v, out, dist_emb)

    W2VBertAttention() = default;
    explicit W2VBertAttention(const W2VBertConfig& c) : cfg(c) {}

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& rel_flat_idx
    );
};

struct W2VBertLayer : public nn::Module {
    nn::LayerNorm ffn1_ln;
    W2VBertFFN ffn1;
    nn::LayerNorm attn_ln;
    W2VBertAttention attn;
    W2VBertConvModule conv;
    nn::LayerNorm ffn2_ln;
    W2VBertFFN ffn2;
    nn::LayerNorm final_ln;

    NN_MODULE(ffn1_ln, ffn1, attn_ln, attn, conv, ffn2_ln, ffn2, final_ln)

    W2VBertLayer() = default;
    explicit W2VBertLayer(const W2VBertConfig& c)
        : ffn1_ln(c.norm_eps),
          attn_ln(c.norm_eps),
          attn(c),
          conv(c.hidden_size, c.conv_kernel_size, c.norm_eps),
          ffn2_ln(c.norm_eps),
          final_ln(c.norm_eps) {}

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& rel_flat_idx
    );
};

class IndexW2VBertModel final : public nn::Module {
public:
    nn::LayerNorm fp_ln;
    nn::Linear fp_proj;
    std::vector<W2VBertLayer> layers;
    nn::Parameter sem_mean = nn::Parameter::required();
    nn::Parameter sem_std = nn::Parameter::required();

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("fp_ln", self.fp_ln);
        fn("fp_proj", self.fp_proj);
        fn("L", self.layers);
        fn("sem_mean", self.sem_mean);
        fn("sem_std", self.sem_std);
    }

    explicit IndexW2VBertModel(const W2VBertConfig& cfg = {});

    bool load(const std::string& gguf_path, ggml_backend_t backend);
    bool is_loaded() const noexcept { return loaded_; }

    // Input features: [n_frames * 160] row-major (160 fastest).
    // Returns normalized hidden_states[17] of shape [n_frames * 1024] (1024 fastest).
    std::vector<float> encode(
        const float* features_160,
        int n_frames,
        ggml_backend_t backend,
        runtime::Workspace* workspace = nullptr
    ) const;

    const W2VBertConfig& config() const noexcept { return cfg_; }

private:
    W2VBertConfig cfg_;
    ggml_backend_t backend_ = nullptr;
    bool loaded_ = false;
};

} // namespace indextts
