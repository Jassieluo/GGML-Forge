#pragma once

#include "nn/nn.h"
#include "providers/indextts/models/common.h"
#include "runtime/workspace.h"

#include <array>
#include <string>
#include <vector>

namespace indextts {

struct BigVGANAliasFreeAct : public nn::Module {
    nn::Parameter alpha = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::scalar);
    nn::Parameter beta = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::scalar);
    nn::Parameter up_filter = nn::Parameter::required();
    nn::Parameter down_filter = nn::Parameter::required();

    NN_MODULE(alpha, beta, up_filter, down_filter)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x_cl);
};

struct BigVGANResBlock : public nn::Module {
    std::vector<nn::Conv1d> c1;
    std::vector<nn::Conv1d> c2;
    std::vector<BigVGANAliasFreeAct> act;
    int kernel = 3;

    NN_MODULE(c1, c2, act)

    BigVGANResBlock() = default;
    explicit BigVGANResBlock(int k);

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x_cl);
};

class IndexBigVGANModel final : public nn::Module {
public:
    nn::Conv1d conv_pre;
    std::vector<nn::ConvTranspose1d> ups;
    std::vector<BigVGANResBlock> resblocks;
    BigVGANAliasFreeAct post_act;
    nn::Conv1d conv_post;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("pre", self.conv_pre);
        fn("ups", self.ups);
        fn("rb", self.resblocks);
        fn("pa", self.post_act);
        fn("post", self.conv_post);
    }

    IndexBigVGANModel();

    bool load(const std::string& gguf_path, ggml_backend_t backend);
    bool is_loaded() const noexcept { return loaded_; }

    // Input mel: [80, n_frames] (n_frames fastest: element (m, t) = m * n_frames + t).
    // Returns waveform in [-1, 1] of length n_frames * 256.
    std::vector<float> decode(
        const float* mel_80,
        int n_frames,
        ggml_backend_t backend,
        runtime::Workspace* workspace = nullptr
    ) const;

private:
    static constexpr std::array<int, 6> kUpRates{4, 4, 2, 2, 2, 2};
    static constexpr std::array<int, 6> kUpKernels{8, 8, 4, 4, 4, 4};
    static constexpr std::array<int, 3> kResKernels{3, 7, 11};

    ggml_backend_t backend_ = nullptr;
    bool loaded_ = false;
};

} // namespace indextts
