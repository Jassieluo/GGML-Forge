#pragma once

#include "nn/nn.h"
#include "providers/indextts/models/common.h"

#include <array>
#include <string>
#include <vector>

namespace indextts {

struct BigVGANAliasFreeAct : public nn::Module<BigVGANAliasFreeAct> {
    nn::Parameter& alpha = parameter("alpha", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::scalar));
    nn::Parameter& beta = parameter("beta", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::scalar));
    nn::Parameter& up_filter = parameter("up_filter", nn::Parameter::required());
    nn::Parameter& down_filter = parameter("down_filter", nn::Parameter::required());

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x_lc, ggml_backend_t backend) {
        ggml_context* ctx = context.native_handle();
        // alias_free_activation1d expects F32/F16 matching tensors on CPU/CUDA; keep F32 for parity
        ggml_tensor* x_f32 = (x_lc->type == GGML_TYPE_F32) ? x_lc : ggml_cast(ctx, x_lc, GGML_TYPE_F32);
        ggml_tensor* out = nn::functional::alias_free_activation1d(
            ctx, x_f32, up_filter.tensor(), down_filter.tensor(), alpha.tensor(), beta.tensor(), backend);
        if (!out) {
            throw std::runtime_error("alias_free_activation1d returned nullptr");
        }
        return out;
    }
};

struct BigVGANResBlock : public nn::Module<BigVGANResBlock> {
    nn::ModuleList<nn::Conv1d>& c1 = submodule<nn::ModuleList<nn::Conv1d>>("c1");
    nn::ModuleList<nn::Conv1d>& c2 = submodule<nn::ModuleList<nn::Conv1d>>("c2");
    nn::ModuleList<BigVGANAliasFreeAct>& act = submodule<nn::ModuleList<BigVGANAliasFreeAct>>("act");
    int kernel = 3;

    explicit BigVGANResBlock(int k) : kernel(k) {
        static constexpr int kDilations[3] = {1, 3, 5};
        for (int i = 0; i < 3; ++i) {
            auto& conv1 = c1.emplace_back();
            conv1.stride = 1;
            conv1.dilation = kDilations[i];
            conv1.padding = (kernel - 1) * kDilations[i] / 2;

            auto& conv2 = c2.emplace_back();
            conv2.stride = 1;
            conv2.dilation = 1;
            conv2.padding = (kernel - 1) / 2;
        }
        for (int i = 0; i < 6; ++i) {
            act.emplace_back();
        }
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x_lc, ggml_backend_t backend) {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* cur = x_lc;
        for (int i = 0; i < 3; ++i) {
            ggml_tensor* xt = act[static_cast<size_t>(2 * i)].forward(context, cur, backend);
            xt = conv1d_lcn_forward(context, c1[static_cast<size_t>(i)], xt, backend);
            xt = act[static_cast<size_t>(2 * i + 1)].forward(context, xt, backend);
            xt = conv1d_lcn_forward(context, c2[static_cast<size_t>(i)], xt, backend);
            cur = ggml_add(ctx, cur, xt);
        }
        return cur;
    }
};

class IndexBigVGANModel final : public nn::Module<IndexBigVGANModel> {
public:
    nn::Conv1d& conv_pre = submodule<nn::Conv1d>("pre");
    nn::ModuleList<nn::ConvTranspose1d>& ups = submodule<nn::ModuleList<nn::ConvTranspose1d>>("ups");
    nn::ModuleList<BigVGANResBlock>& resblocks = submodule<nn::ModuleList<BigVGANResBlock>>("rb");
    BigVGANAliasFreeAct& post_act = submodule<BigVGANAliasFreeAct>("pa");
    nn::Conv1d& conv_post = submodule<nn::Conv1d>("post");

    IndexBigVGANModel();

    bool load(const std::string& gguf_path, ggml_backend_t backend);
    bool is_loaded() const noexcept { return loaded_; }

    // Input mel: [n_frames * 80], [n_frames, 80] (n_frames fastest: element (t, m) = m * n_frames + t).
    // Returns waveform in [-1, 1] of length n_frames * 256.
    std::vector<float> decode(
        const float* mel_80,
        int n_frames,
        ggml_backend_t backend,
        nn::Workspace* workspace = nullptr
    ) const;

private:
    static constexpr std::array<int, 6> kUpRates{4, 4, 2, 2, 2, 2};
    static constexpr std::array<int, 6> kUpKernels{8, 8, 4, 4, 4, 4};
    static constexpr std::array<int, 3> kResKernels{3, 7, 11};

    ggml_backend_t backend_ = nullptr;
    std::shared_ptr<const nn::StateDict> weights_;
    bool loaded_ = false;
};

} // namespace indextts
