#pragma once

#include "nn/core/module.h"
#include "nn/layers/linear.h"
#include "tensor/tensor.h"

#include <cstdint>
#include <string>
#include <utility>

namespace nn {

struct LayerNormOptions {
    int64_t normalized_dim = 0;
    float eps = 1e-5f;
    bool affine = true;
};

struct RMSNormOptions {
    int64_t dim = 0;
    float eps = 1e-6f;
};

struct GroupNormOptions {
    int num_groups = 32;
    int64_t num_channels = 0;
    float eps = 1e-5f;
    bool affine = true;
};

class LayerNorm : public Module {
public:
    Parameter gamma = Parameter::optional(std::nullopt, Parameter::Usage::norm_affine);
    Parameter beta = Parameter::optional(std::nullopt, Parameter::Usage::norm_affine);
    float eps = 1e-5f;

    LayerNorm() = default;
    explicit LayerNorm(float epsilon) : eps(epsilon) {}
    explicit LayerNorm(LayerNormOptions opts) : eps(opts.eps) {
        gamma.set_presence(opts.affine ? Parameter::Presence::required : Parameter::Presence::optional);
        beta.set_presence(opts.affine ? Parameter::Presence::required : Parameter::Presence::optional);
        if (opts.affine && opts.normalized_dim > 0) {
            gamma.set_logical_shape(tensor::Shape{opts.normalized_dim});
            beta.set_logical_shape(tensor::Shape{opts.normalized_dim});
        }
    }
    LayerNorm(ggml_tensor* gamma_value, ggml_tensor* beta_value, float epsilon = 1e-5f)
        : eps(epsilon) {
        if (gamma_value) gamma.bind(gamma_value);
        if (beta_value) beta.bind(beta_value);
    }

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("weight", self.gamma);
        fn("bias", self.beta);
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
    tensor::Tensor forward_residual(
        tensor::Context& context, const tensor::Tensor& input, const tensor::Tensor& residual);
};

class InstanceNorm : public Module {
public:
    Parameter gamma = Parameter::optional(std::nullopt, Parameter::Usage::norm_affine);
    Parameter beta = Parameter::optional(std::nullopt, Parameter::Usage::norm_affine);
    float eps = 1e-5f;

    InstanceNorm() = default;
    InstanceNorm(ggml_tensor* gamma_value, ggml_tensor* beta_value, float epsilon = 1e-5f)
        : eps(epsilon) {
        if (gamma_value) gamma.bind(gamma_value);
        if (beta_value) beta.bind(beta_value);
    }

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("weight", self.gamma);
        fn("bias", self.beta);
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class AdaLN : public Module {
public:
    float eps = 1e-5f;

    AdaLN() = default;
    explicit AdaLN(float epsilon) : eps(epsilon) {}

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& input,
        const tensor::Tensor& scale,
        const tensor::Tensor& shift);
};

class AdaLayerNormZero : public Module {
public:
    Linear linear;
    float eps = 1e-6f;

    AdaLayerNormZero() = default;
    AdaLayerNormZero(ggml_tensor* weight, ggml_tensor* bias, float epsilon = 1e-6f)
        : eps(epsilon) {
        if (weight) linear.weight.bind(weight);
        if (bias) linear.bias.bind(bias);
    }

    struct Output {
        tensor::Tensor x_modulated;
        tensor::Tensor gate_msa;
        tensor::Tensor shift_mlp;
        tensor::Tensor scale_mlp;
        tensor::Tensor gate_mlp;
    };

    NN_MODULE(linear)

    Output forward(
        tensor::Context& context,
        const tensor::Tensor& input,
        const tensor::Tensor& embedding);
};

class RMSNorm : public Module {
public:
    Parameter weight = Parameter::required(std::nullopt, Parameter::Usage::norm_affine);
    float eps = 1e-6f;

    RMSNorm() = default;
    explicit RMSNorm(float epsilon) : eps(epsilon) {}
    explicit RMSNorm(RMSNormOptions opts) : eps(opts.eps) {
        if (opts.dim > 0) {
            weight.set_logical_shape(tensor::Shape{opts.dim});
        }
    }

    NN_MODULE(weight)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class LayerScale : public Module {
public:
    Parameter gamma = Parameter::required(std::nullopt, Parameter::Usage::norm_affine);

    LayerScale() = default;
    explicit LayerScale(std::string param_name) : param_name_(std::move(param_name)) {}

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn(self.param_name_, self.gamma);
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);

private:
    std::string param_name_ = "gamma";
};

class GroupNorm : public Module {
public:
    Parameter weight = Parameter::optional(std::nullopt, Parameter::Usage::norm_affine);
    Parameter bias = Parameter::optional(std::nullopt, Parameter::Usage::norm_affine);
    int num_groups = 32;
    float eps = 1e-5f;

    GroupNorm() = default;
    GroupNorm(int groups, float epsilon = 1e-5f) : num_groups(groups), eps(epsilon) {}
    explicit GroupNorm(GroupNormOptions opts)
        : num_groups(opts.num_groups), eps(opts.eps) {
        weight.set_presence(opts.affine ? Parameter::Presence::required : Parameter::Presence::optional);
        bias.set_presence(opts.affine ? Parameter::Presence::required : Parameter::Presence::optional);
        if (opts.affine && opts.num_channels > 0) {
            weight.set_logical_shape(tensor::Shape{opts.num_channels});
            bias.set_logical_shape(tensor::Shape{opts.num_channels});
        }
    }
    GroupNorm(int groups, ggml_tensor* weight_value, ggml_tensor* bias_value, float epsilon = 1e-5f)
        : num_groups(groups), eps(epsilon) {
        if (weight_value) weight.bind(weight_value);
        if (bias_value) bias.bind(bias_value);
    }

    NN_MODULE(weight, bias)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class AdaIN1d : public Module {
public:
    Linear fc;
    float eps = 1e-5f;

    AdaIN1d() = default;
    explicit AdaIN1d(float epsilon) : eps(epsilon) {}

    NN_MODULE(fc)

    // x_bcl: [C, L] or [B, C, L], style: [style_dim] or [B, style_dim]
    tensor::Tensor forward(
        tensor::Context& context, const tensor::Tensor& x_bcl, const tensor::Tensor& style);
};

} // namespace nn
