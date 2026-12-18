#pragma once

#include "nn/core/module.h"
#include "ops/contracts/pad_nd.h"
#include "tensor/tensor.h"

#include <cstdint>

namespace nn {

struct Conv1dOptions {
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t kernel_size = 1;
    int stride = 1;
    int padding = 0;
    int dilation = 1;
    int groups = 1;
    bool bias = true;
};

struct ConvTranspose1dOptions {
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t kernel_size = 1;
    int stride = 1;
    int padding = 0;
    int output_padding = 0;
    int dilation = 1;
    int groups = 1;
    bool bias = true;
};

struct Conv2dOptions {
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t kernel_width = 1;
    int64_t kernel_height = 1;
    int stride_width = 1;
    int stride_height = 1;
    int padding_width = 0;
    int padding_height = 0;
    int dilation_width = 1;
    int dilation_height = 1;
    int groups = 1;
    bool bias = true;
};

class Conv1d : public Module {
public:
    Parameter weight = Parameter::required(std::nullopt, Parameter::Usage::conv1d_weight);
    Parameter bias = Parameter::optional(std::nullopt, Parameter::Usage::bias);
    int stride = 1;
    int padding = 0;
    int dilation = 1;
    int groups = 1;

    Conv1d() = default;
    explicit Conv1d(Conv1dOptions opts)
        : stride(opts.stride), padding(opts.padding), dilation(opts.dilation), groups(opts.groups) {
        if (opts.in_channels > 0 && opts.out_channels > 0 && opts.kernel_size > 0 && opts.groups > 0) {
            weight.set_logical_shape(tensor::Shape{
                opts.kernel_size, opts.in_channels / opts.groups, opts.out_channels});
        }
        bias.set_presence(opts.bias ? Parameter::Presence::required : Parameter::Presence::optional);
        if (opts.bias && opts.out_channels > 0) {
            bias.set_logical_shape(tensor::Shape{opts.out_channels});
        }
    }
    Conv1d(
        ggml_tensor* weight_value,
        ggml_tensor* bias_value = nullptr,
        int stride_value = 1,
        int padding_value = 0,
        int dilation_value = 1,
        int groups_value = 1)
        : stride(stride_value), padding(padding_value), dilation(dilation_value), groups(groups_value) {
        if (weight_value) weight.bind(weight_value);
        if (bias_value) bias.bind(bias_value);
    }

    NN_MODULE(weight, bias)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class ConvTranspose1d : public Module {
public:
    Parameter weight = Parameter::required(std::nullopt, Parameter::Usage::conv_transpose1d_weight);
    Parameter bias = Parameter::optional(std::nullopt, Parameter::Usage::bias);
    int stride = 1;
    int padding = 0;
    int output_padding = 0;
    int dilation = 1;
    int groups = 1;

    ConvTranspose1d() = default;
    explicit ConvTranspose1d(ConvTranspose1dOptions opts)
        : stride(opts.stride),
          padding(opts.padding),
          output_padding(opts.output_padding),
          dilation(opts.dilation),
          groups(opts.groups) {
        if (opts.in_channels > 0 && opts.out_channels > 0 && opts.kernel_size > 0 && opts.groups > 0) {
            weight.set_logical_shape(tensor::Shape{
                opts.kernel_size, opts.out_channels / opts.groups, opts.in_channels});
        }
        bias.set_presence(opts.bias ? Parameter::Presence::required : Parameter::Presence::optional);
        if (opts.bias && opts.out_channels > 0) {
            bias.set_logical_shape(tensor::Shape{opts.out_channels});
        }
    }
    ConvTranspose1d(
        ggml_tensor* weight_value,
        ggml_tensor* bias_value = nullptr,
        int stride_value = 1,
        int padding_value = 0,
        int dilation_value = 1,
        int groups_value = 1,
        int output_padding_value = 0)
        : stride(stride_value),
          padding(padding_value),
          output_padding(output_padding_value),
          dilation(dilation_value),
          groups(groups_value) {
        if (weight_value) weight.bind(weight_value);
        if (bias_value) bias.bind(bias_value);
    }

    NN_MODULE(weight, bias)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class CausalConv1d : public Module {
public:
    struct FixedPadTag {};
    static constexpr FixedPadTag fixed_pad{};

    Conv1d conv;
    int kernel_size = 1;
    int left_pad = -1;
    bool auto_extra_pad = true;
    ggml_ops_ext::ops_pad_mode pad_mode = ggml_ops_ext::ops_pad_mode::constant;

    CausalConv1d() = default;
    CausalConv1d(
        int ksize,
        int stride_v = 1,
        int dilation_v = 1,
        int groups_v = 1,
        ggml_ops_ext::ops_pad_mode mode = ggml_ops_ext::ops_pad_mode::constant,
        bool auto_extra = true)
        : kernel_size(ksize), auto_extra_pad(auto_extra), pad_mode(mode) {
        conv.stride = stride_v;
        conv.padding = 0;
        conv.dilation = dilation_v;
        conv.groups = groups_v;
    }

    CausalConv1d(
        FixedPadTag,
        int stride_v,
        int dilation_v = 1,
        int groups_v = 1,
        int left_pad_v = 0)
        : left_pad(left_pad_v), auto_extra_pad(false) {
        conv.stride = stride_v;
        conv.padding = 0;
        conv.dilation = dilation_v;
        conv.groups = groups_v;
    }

    NN_MODULE(conv)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class CausalConvTranspose1d : public Module {
public:
    ConvTranspose1d conv;
    int kernel_size = 1;
    int right_trim = -1;

    CausalConvTranspose1d() = default;
    CausalConvTranspose1d(
        int ksize,
        int stride_v = 1,
        int groups_v = 1,
        int right_trim_v = -1)
        : kernel_size(ksize), right_trim(right_trim_v) {
        conv.stride = stride_v;
        conv.padding = 0;
        conv.dilation = 1;
        conv.groups = groups_v;
    }

    NN_MODULE(conv)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class Conv2d : public Module {
public:
    Parameter weight = Parameter::required(std::nullopt, Parameter::Usage::conv2d_weight);
    Parameter bias = Parameter::optional(std::nullopt, Parameter::Usage::bias);
    int stride_width = 1;
    int stride_height = 1;
    int padding_width = 0;
    int padding_height = 0;
    int dilation_width = 1;
    int dilation_height = 1;
    int groups = 1;

    Conv2d() = default;
    explicit Conv2d(Conv2dOptions opts)
        : stride_width(opts.stride_width),
          stride_height(opts.stride_height),
          padding_width(opts.padding_width),
          padding_height(opts.padding_height),
          dilation_width(opts.dilation_width),
          dilation_height(opts.dilation_height),
          groups(opts.groups) {
        if (opts.in_channels > 0 && opts.out_channels > 0 &&
            opts.kernel_width > 0 && opts.kernel_height > 0 && opts.groups > 0) {
            weight.set_logical_shape(tensor::Shape{
                opts.kernel_width, opts.kernel_height,
                opts.in_channels / opts.groups, opts.out_channels});
        }
        bias.set_presence(opts.bias ? Parameter::Presence::required : Parameter::Presence::optional);
        if (opts.bias && opts.out_channels > 0) {
            bias.set_logical_shape(tensor::Shape{opts.out_channels});
        }
    }
    Conv2d(int stride, int padding)
        : stride_width(stride), stride_height(stride),
          padding_width(padding), padding_height(padding) {}

    NN_MODULE(weight, bias)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class ConvTranspose2d : public Module {
public:
    Parameter weight = Parameter::required(std::nullopt, Parameter::Usage::conv_transpose2d_weight);
    Parameter bias = Parameter::optional(std::nullopt, Parameter::Usage::bias);
    int stride[2] = { 1, 1 };
    int padding[2] = { 0, 0 };
    int output_padding[2] = { 0, 0 };
    int dilation[2] = { 1, 1 };
    int groups = 1;

    NN_MODULE(weight, bias)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class Conv3d : public Module {
public:
    Parameter weight = Parameter::required(std::nullopt, Parameter::Usage::conv3d_weight);
    Parameter bias = Parameter::optional(std::nullopt, Parameter::Usage::bias);
    int stride[3] = { 1, 1, 1 };
    int padding[3] = { 0, 0, 0 };
    int dilation[3] = { 1, 1, 1 };
    int groups = 1;

    NN_MODULE(weight, bias)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

class ConvTranspose3d : public Module {
public:
    Parameter weight = Parameter::required(std::nullopt, Parameter::Usage::conv_transpose3d_weight);
    Parameter bias = Parameter::optional(std::nullopt, Parameter::Usage::bias);
    int stride[3] = { 1, 1, 1 };
    int padding[3] = { 0, 0, 0 };
    int output_padding[3] = { 0, 0, 0 };
    int dilation[3] = { 1, 1, 1 };
    int groups = 1;

    NN_MODULE(weight, bias)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input);
};

} // namespace nn
