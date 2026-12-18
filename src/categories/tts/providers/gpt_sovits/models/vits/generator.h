#pragma once

#include "providers/gpt_sovits/models/model_profile.h"
#include "nn/nn.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace gpt_sovits::vits {

class ConvParameter final : public nn::Module {
public:
    nn::Parameter weight;
    nn::Parameter bias = nn::Parameter::optional(
        std::nullopt, nn::Parameter::Usage::bias);

    NN_MODULE(weight, bias)

    explicit ConvParameter(
        bool weight_required = true,
        bool transpose = false,
        nn::Parameter::Sensitivity sensitivity = nn::Parameter::Sensitivity::normal);
};

class AliasFreeActivation final : public nn::Module {
public:
    nn::Parameter alpha = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::scalar);
    nn::Parameter beta = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::scalar);
    nn::Parameter up_filter = nn::Parameter::required();
    nn::Parameter down_filter = nn::Parameter::required();

    NN_MODULE(alpha, beta, up_filter, down_filter)

    AliasFreeActivation();
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x);
};

class GeneratorResidualBlock final : public nn::Module {
public:
    GeneratorResidualBlock(
        int kernel,
        bool alias_free,
        nn::Parameter::Sensitivity sensitivity = nn::Parameter::Sensitivity::normal);

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("conv1", self.conv1_);
        fn("conv2", self.conv2_);
        fn("activations", self.activations_);
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x);

private:
    int kernel_ = 0;
    bool alias_free_ = false;
    std::vector<ConvParameter> conv1_;
    std::vector<ConvParameter> conv2_;
    std::vector<AliasFreeActivation> activations_;
};

class Generator final : public nn::Module {
public:
    explicit Generator(const ModelProfile& profile);

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("pre", self.pre);
        fn("condition", self.condition);
        fn("post", self.post);
        fn("upsample", self.upsample_);
        fn("residuals", self.residuals_);
        fn("post_activation", self.post_activation_);
    }

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& latent,
        const tensor::Tensor& speaker);
    const ConvParameter& upsample(size_t index) const { return upsample_[index]; }
    size_t upsample_count() const noexcept { return upsample_.size(); }

    ConvParameter pre;
    ConvParameter condition{false};
    ConvParameter post;

private:
    ModelProfile profile_;
    std::vector<ConvParameter> upsample_;
    std::vector<GeneratorResidualBlock> residuals_;
    std::optional<AliasFreeActivation> post_activation_;
};

} // namespace gpt_sovits::vits
