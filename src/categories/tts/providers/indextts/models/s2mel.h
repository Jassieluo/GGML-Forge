#pragma once

#include "nn/nn.h"
#include "providers/indextts/models/common.h"
#include "runtime/workspace.h"

#include <optional>
#include <random>
#include <string>
#include <vector>

namespace indextts {

// Builds the CFM Euler update `x_in + delta` as a tensor with x_in's shape and
// a raw ggml layout that matches x_in (needed by the layout-checked in-place
// copy between ODE steps). `tensor::Tensor::operator+` may coalesce adjacent
// dims of the raw tensor (e.g. [1, T, 80] -> [T*80]), so it cannot be used here.
tensor::Tensor cfm_euler_next(const tensor::Tensor& x_in, const tensor::Tensor& delta);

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

struct S2MelLRBlock : public nn::Module {
    nn::Conv1d c;
    nn::Parameter nw = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine);
    nn::Parameter nb = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine);

    NN_MODULE(c, nw, nb)

    S2MelLRBlock() {
        c.stride = 1;
        c.padding = 1;
    }

    tensor::Tensor forward(const tensor::Tensor& x_cl);
};

struct LengthRegulator : public nn::Module {
    nn::Linear in_proj;
    std::vector<S2MelLRBlock> b;
    nn::Conv1d out;

    NN_MODULE(in_proj, b, out)

    explicit LengthRegulator(int n_blocks = 4) {
        b.resize(static_cast<size_t>(std::max(0, n_blocks)));
        out.stride = 1;
        out.padding = 0;
    }

    // Input: feat [T_in, 1024], returns cond [target_len, 512].
    tensor::Tensor forward(
        const tensor::Tensor& feat_td,
        int target_len);
};

struct DiTAdaNorm : public nn::Module {
    nn::Linear proj;
    nn::Parameter nw = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine);
    int dim = 512;
    float eps = 1e-5f;

    NN_MODULE(proj, nw)

    DiTAdaNorm() = default;
    DiTAdaNorm(int d, float e) : dim(d), eps(e) {}

    // weight * RMSNorm(x, eps) + bias, where [weight, bias] = proj(emb).
    tensor::Tensor forward(
        const tensor::Tensor& x,
        const tensor::Tensor& emb);
};

struct DiTBlock : public nn::Module {
    DiTAdaNorm an;
    nn::Linear wqkv;
    nn::Linear wo;
    DiTAdaNorm fn;
    nn::Linear w1;
    nn::Linear w3;
    nn::Linear w2;
    std::optional<nn::Linear> skip_in;

    int dim = 512;
    int n_head = 8;
    int head_dim = 64;
    float rope_base = 10000.0f;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("an", self.an);
        fn("wqkv", self.wqkv);
        fn("wo", self.wo);
        fn("fn", self.fn);
        fn("w1", self.w1);
        fn("w3", self.w3);
        fn("w2", self.w2);
        fn("si", self.skip_in);
    }

    DiTBlock() = default;
    DiTBlock(int d, int h, float rb, float eps, bool has_skip_in)
        : an(d, eps),
          fn(d, eps),
          dim(d), n_head(h), head_dim(d / h), rope_base(rb) {
        if (has_skip_in) {
            skip_in.emplace();
        }
    }

    tensor::Tensor forward(
        const tensor::Tensor& x,
        const tensor::Tensor& t_emb,
        const tensor::Tensor& pos_t,
        const tensor::Tensor& skip_x
    );
};

struct S2MelTimestep : public nn::Module {
    nn::Linear l0;
    nn::Linear l2;

    NN_MODULE(l0, l2)

    tensor::Tensor forward(const tensor::Tensor& t_freq) {
        return l2.forward(l0.forward(t_freq).silu());
    }
};

struct S2MelWaveNetLayer : public nn::Module {
    nn::Conv1d in_c;
    nn::Conv1d rs_c;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("in", self.in_c);
        fn("rs", self.rs_c);
    }

    S2MelWaveNetLayer() {
        in_c.stride = 1; in_c.padding = 0; // explicit reflect pad=(2,2) before in_c
        rs_c.stride = 1; rs_c.padding = 0;
    }
};

struct S2MelWaveNet : public nn::Module {
    nn::Conv1d cond;
    std::vector<S2MelWaveNetLayer> L;
    int hidden = 512;

    NN_MODULE(cond, L)

    S2MelWaveNet() = default;
    S2MelWaveNet(int n_layers, int hid) : hidden(hid) {
        cond.stride = 1; cond.padding = 0;
        L.resize(static_cast<size_t>(std::max(0, n_layers)));
    }

    // x_bcl: [B, 512, T], g_bcl: [B, 512, 1] -> returns [B, 512, T]
    tensor::Tensor forward(
        const tensor::Tensor& x_bcl,
        const tensor::Tensor& g_bcl);
};

class IndexS2MelModel final : public nn::Module {
public:
    LengthRegulator lr{4};

    // DiT / CFM estimator
    S2MelTimestep t1;
    S2MelTimestep t2;
    nn::Linear cond_proj;
    nn::Linear merge;
    std::vector<DiTBlock> tr;
    DiTAdaNorm tr_norm;
    nn::Linear skip_lin;
    nn::Linear conv1;
    S2MelWaveNet wn;
    nn::Linear res_proj;
    nn::Linear fl_mod;
    nn::Linear fl_lin;
    nn::Conv1d conv2;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("lr", self.lr);
        fn("t1", self.t1);
        fn("t2", self.t2);
        fn("cp", self.cond_proj);
        fn("merge", self.merge);
        fn("tr", self.tr);
        fn("tr_n", self.tr_norm);
        fn("sl", self.skip_lin);
        fn("c1", self.conv1);
        fn("wn", self.wn);
        fn("rp", self.res_proj);
        fn("fl_m", self.fl_mod);
        fn("fl_l", self.fl_lin);
        fn("c2", self.conv2);
    }

    explicit IndexS2MelModel(const S2MelConfig& cfg = {});

    bool load(const std::string& gguf_path, ggml_backend_t backend);
    bool is_loaded() const noexcept { return loaded_; }

    // Runs length_regulator on feat_1024 [n_in * 1024] -> returns [target_len * 512]
    std::vector<float> regulate_length(
        const float* feat_1024,
        int n_in,
        int target_len,
        ggml_backend_t backend,
        runtime::Workspace* workspace = nullptr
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
        runtime::Workspace* workspace = nullptr,
        const std::string& dump_dir = {}
    ) const;

    const S2MelConfig& config() const noexcept { return cfg_; }

private:
    S2MelConfig cfg_;
    ggml_backend_t backend_ = nullptr;
    bool loaded_ = false;
};

} // namespace indextts
