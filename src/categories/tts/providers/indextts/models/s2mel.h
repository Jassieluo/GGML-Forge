#pragma once

#include "nn/nn.h"
#include "providers/indextts/models/common.h"

#include <random>
#include <string>
#include <vector>

namespace indextts {

struct S2MelConfig {
    int in_channels = 80;
    int hidden_dim = 512;
    int num_heads = 8;
    int head_dim = 64;
    int depth = 13;
    int intermediate_size = 1536;
    int style_dim = 192;
    int content_in_channels = 1024;
    int content_channels = 512;
    int lr_num_blocks = 4;
    int wavenet_hidden = 512;
    int wavenet_layers = 8;
    int wavenet_kernel = 5;
    float rope_base = 10000.0f;
    float norm_eps = 1e-5f;
};

struct S2MelLRBlock : public nn::Module<S2MelLRBlock> {
    nn::Conv1d& c = submodule<nn::Conv1d>("c");
    nn::Parameter& nw = parameter("nw", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));
    nn::Parameter& nb = parameter("nb", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));

    S2MelLRBlock() {
        c.stride = 1;
        c.padding = 1;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x_lc, ggml_backend_t backend);
};

struct LengthRegulator : public nn::Module<LengthRegulator> {
    nn::Linear& in_proj = submodule<nn::Linear>("in_proj");
    nn::ModuleList<S2MelLRBlock>& b = submodule<nn::ModuleList<S2MelLRBlock>>("b");
    nn::Conv1d& out = submodule<nn::Conv1d>("out");

    explicit LengthRegulator(int n_blocks = 4) {
        for (int i = 0; i < n_blocks; ++i) {
            b.emplace_back();
        }
        out.stride = 1;
        out.padding = 0;
    }

    // Input: feat [1024, T_in], returns cond [512, target_len].
    ggml_tensor* forward(nn::Context& context, ggml_tensor* feat_cl, int target_len, ggml_backend_t backend);
};

struct DiTAdaNorm : public nn::Module<DiTAdaNorm> {
    nn::Linear& proj = submodule<nn::Linear>("proj");
    nn::Parameter& nw = parameter("nw", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));
    int dim = 512;
    float eps = 1e-5f;

    DiTAdaNorm(int d, float e) : dim(d), eps(e) {}

    // weight * RMSNorm(x, eps) + bias, where [weight, bias] = proj(emb).
    ggml_tensor* forward(nn::Context& context, ggml_tensor* x, ggml_tensor* emb);
};

struct DiTBlock : public nn::Module<DiTBlock> {
    DiTAdaNorm& an;
    nn::Linear& wqkv = submodule<nn::Linear>("wqkv");
    nn::Linear& wo = submodule<nn::Linear>("wo");
    DiTAdaNorm& fn;
    nn::Linear& w1 = submodule<nn::Linear>("w1");
    nn::Linear& w3 = submodule<nn::Linear>("w3");
    nn::Linear& w2 = submodule<nn::Linear>("w2");
    nn::Linear* skip_in = nullptr;

    int dim = 512;
    int n_head = 8;
    int head_dim = 64;
    float rope_base = 10000.0f;

    DiTBlock(int d, int h, float rb, float eps, bool has_skip_in)
        : an(submodule<DiTAdaNorm>("an", d, eps)),
          fn(submodule<DiTAdaNorm>("fn", d, eps)),
          dim(d), n_head(h), head_dim(d / h), rope_base(rb) {
        if (has_skip_in) {
            skip_in = &submodule<nn::Linear>("si");
        }
    }

    ggml_tensor* forward(
        nn::Context& context,
        ggml_tensor* x,
        ggml_tensor* t_emb,
        ggml_tensor* pos_t,
        ggml_tensor* skip_x,
        ggml_backend_t backend
    );
};

struct S2MelTimestep : public nn::Module<S2MelTimestep> {
    nn::Linear& l0 = submodule<nn::Linear>("l0");
    nn::Linear& l2 = submodule<nn::Linear>("l2");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* t_scalar_b);
};

struct S2MelWaveNetLayer : public nn::Module<S2MelWaveNetLayer> {
    nn::Conv1d& in_c = submodule<nn::Conv1d>("in");
    nn::Conv1d& rs_c = submodule<nn::Conv1d>("rs");

    S2MelWaveNetLayer() {
        in_c.stride = 1; in_c.padding = 0; // explicit reflect pad=(2,2) before in_c
        rs_c.stride = 1; rs_c.padding = 0;
    }
};

struct S2MelWaveNet : public nn::Module<S2MelWaveNet> {
    nn::Conv1d& cond = submodule<nn::Conv1d>("cond");
    nn::ModuleList<S2MelWaveNetLayer>& L = submodule<nn::ModuleList<S2MelWaveNetLayer>>("L");
    int hidden = 512;

    S2MelWaveNet(int n_layers = 8, int hid = 512) : hidden(hid) {
        cond.stride = 1; cond.padding = 0;
        for (int i = 0; i < n_layers; ++i) {
            L.emplace_back();
        }
    }

    // x_lc: [T, 512, B], g_lc: [1, 512, B] -> returns [T, 512, B]
    ggml_tensor* forward(nn::Context& context, ggml_tensor* x_lc, ggml_tensor* g_lc, ggml_backend_t backend);
};

class IndexS2MelModel final : public nn::Module<IndexS2MelModel> {
public:
    LengthRegulator& lr = submodule<LengthRegulator>("lr", 4);

    // DiT / CFM estimator
    S2MelTimestep& t1 = submodule<S2MelTimestep>("t1");
    S2MelTimestep& t2 = submodule<S2MelTimestep>("t2");
    nn::Linear& cond_proj = submodule<nn::Linear>("cp");
    nn::Linear& merge = submodule<nn::Linear>("merge");
    nn::ModuleList<DiTBlock>& tr = submodule<nn::ModuleList<DiTBlock>>("tr");
    DiTAdaNorm& tr_norm;
    nn::Linear& skip_lin = submodule<nn::Linear>("sl");
    nn::Linear& conv1 = submodule<nn::Linear>("c1");
    S2MelWaveNet& wn;
    nn::Linear& res_proj = submodule<nn::Linear>("rp");
    nn::Linear& fl_mod = submodule<nn::Linear>("fl_m");
    nn::Linear& fl_lin = submodule<nn::Linear>("fl_l");
    nn::Conv1d& conv2 = submodule<nn::Conv1d>("c2");

    explicit IndexS2MelModel(const S2MelConfig& cfg = {});

    bool load(const std::string& gguf_path, ggml_backend_t backend);
    bool is_loaded() const noexcept { return loaded_; }

    // Runs length_regulator on feat_1024 [n_in * 1024] -> returns [target_len * 512]
    std::vector<float> regulate_length(
        const float* feat_1024,
        int n_in,
        int target_len,
        ggml_backend_t backend,
        nn::Workspace* workspace = nullptr
    ) const;

    // Runs 25-step CFM ODE with CFG.
    // prompt_cond: [prompt_len * 512], gen_cond: [gen_len * 512]
    // ref_mel_80: [80 * prompt_len] in [T, 80] (prompt_len fastest) -> mel(t, m) = ref_mel_80[m * prompt_len + t]
    // style_192: [192]
    // Returns generated mel [80 * gen_len] in [gen_len, 80] (gen_len fastest) for BigVGAN!
    std::vector<float> infer_cfm(
        const float* prompt_cond_512,
        int prompt_len,
        const float* gen_cond_512,
        int gen_len,
        const float* ref_mel_80,
        const std::vector<float>& style_192,
        int n_steps,
        float cfg_rate,
        std::mt19937_64& rng,
        ggml_backend_t backend,
        nn::Workspace* workspace = nullptr,
        const std::string& dump_dir = {}
    ) const;

    const S2MelConfig& config() const noexcept { return cfg_; }

private:
    S2MelConfig cfg_;
    ggml_backend_t backend_ = nullptr;
    std::shared_ptr<const nn::StateDict> weights_;
    bool loaded_ = false;
};

} // namespace indextts
