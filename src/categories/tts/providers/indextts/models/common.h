#pragma once

#include "nn/nn.h"
#include "ops/ops.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace indextts {

inline ggml_tensor* indextts_linear_forward(nn::Context& context, nn::Linear& layer, ggml_tensor* x) {
    ggml_context* ctx = context.native_handle();
    if (ggml_n_dims(x) <= 2 && x->ne[2] == 1 && x->ne[3] == 1) {
        return layer.forward(context, x);
    }
    const int64_t d_in = x->ne[0];
    const int64_t s = x->ne[1];
    const int64_t b = x->ne[2];
    const int64_t d4 = x->ne[3];
    ggml_tensor* flat = ggml_reshape_2d(ctx, ggml_cont(ctx, x), d_in, s * b * d4);
    ggml_tensor* y = layer.forward(context, flat);
    const int64_t d_out = y->ne[0];
    if (d4 > 1) {
        return ggml_reshape_4d(ctx, y, d_out, s, b, d4);
    }
    return ggml_reshape_3d(ctx, y, d_out, s, b);
}

inline ggml_tensor* indextts_layer_norm(
    nn::Context& context,
    ggml_tensor* x,
    ggml_tensor* w,
    ggml_tensor* b,
    float eps = 1e-5f
) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* y = ggml_norm(ctx, x, eps);
    if (w) y = ggml_mul(ctx, y, w);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

struct IndexRMSNorm : public nn::Module<IndexRMSNorm> {
    nn::Parameter& weight = parameter("weight", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));
    float eps = 1e-5f;

    IndexRMSNorm() = default;
    explicit IndexRMSNorm(float eps_value) : eps(eps_value) {}

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input) {
        return nn::functional::rms_norm(context.native_handle(), input, weight.tensor(), eps);
    }
};

// Conv1d operating on [L, C, B] (length fastest) without transpose.
inline ggml_tensor* conv1d_lcn_forward(
    nn::Context& context,
    nn::Conv1d& layer,
    ggml_tensor* input,
    ggml_backend_t selected_backend = nullptr
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = selected_backend ? selected_backend : layer.backend;
    ggml_backend_dev_t dev = target ? ggml_backend_get_device(target) : nullptr;
    const bool use_f16 = context.compute_policy().activation_type == GGML_TYPE_F16 &&
                         dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU &&
                         input && input->type == GGML_TYPE_F32;
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, input, GGML_TYPE_F16) : input;
    ggml_tensor* out = nn::functional::conv1d_no_transpose(
        ctx, conv_input, layer.weight.tensor(), layer.bias.local_tensor(),
        layer.stride, layer.padding, layer.dilation, layer.groups, target);
    if (!out) {
        throw std::runtime_error(
            "conv1d_lcn_forward returned nullptr (in=[" +
            std::to_string(conv_input->ne[0]) + "," + std::to_string(conv_input->ne[1]) + "," +
            std::to_string(conv_input->ne[2]) + "] type=" + std::to_string((int)conv_input->type) +
            ", w=[" + std::to_string(layer.weight.tensor()->ne[0]) + "," +
            std::to_string(layer.weight.tensor()->ne[1]) + "," + std::to_string(layer.weight.tensor()->ne[2]) +
            "] type=" + std::to_string((int)layer.weight.tensor()->type) +
            ", s=" + std::to_string(layer.stride) + " p=" + std::to_string(layer.padding) +
            " d=" + std::to_string(layer.dilation) + " g=" + std::to_string(layer.groups) + ")");
    }
    return (use_f16 && out->type != GGML_TYPE_F32)
        ? ggml_cast(ctx, out, GGML_TYPE_F32)
        : out;
}

inline ggml_tensor* conv_transpose1d_lcn_forward(
    nn::Context& context,
    nn::ConvTranspose1d& layer,
    ggml_tensor* input,
    ggml_backend_t selected_backend = nullptr
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = selected_backend ? selected_backend : layer.backend;
    ggml_backend_dev_t dev = target ? ggml_backend_get_device(target) : nullptr;
    const bool use_f16 = context.compute_policy().activation_type == GGML_TYPE_F16 &&
                         dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU &&
                         input && input->type == GGML_TYPE_F32;
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, input, GGML_TYPE_F16) : input;
    ggml_tensor* out = nn::functional::conv_transpose1d_no_transpose(
        ctx, conv_input, layer.weight.tensor(), layer.bias.local_tensor(),
        layer.stride, layer.padding, target);
    if (!out) {
        throw std::runtime_error(
            "conv_transpose1d_lcn_forward returned nullptr (in=[" +
            std::to_string(conv_input->ne[0]) + "," + std::to_string(conv_input->ne[1]) + "] s=" +
            std::to_string(layer.stride) + " p=" + std::to_string(layer.padding) + ")");
    }
    return (use_f16 && out->type != GGML_TYPE_F32)
        ? ggml_cast(ctx, out, GGML_TYPE_F32)
        : out;
}

inline ggml_tensor* pad1d_lcn(
    nn::Context& context,
    ggml_tensor* x,
    int pad_left,
    int pad_right,
    ggml_ops_ext::ops_pad_mode mode = ggml_ops_ext::ops_pad_mode::constant,
    float value = 0.0f,
    ggml_backend_t backend = nullptr
) {
    if (pad_left == 0 && pad_right == 0) return x;
    ggml_ops_ext::ops_pad_nd_config cfg;
    cfg.spatial_dims = 1;
    cfg.input_size[0] = static_cast<int32_t>(x->ne[0]);
    cfg.padding_before[0] = pad_left;
    cfg.padding_after[0] = pad_right;
    cfg.mode = mode;
    cfg.value = value;
    ggml_tensor* out = nn::functional::pad1d(context.native_handle(), x, cfg, backend);
    if (!out) {
        throw std::runtime_error(
            "pad1d_lcn returned nullptr (in=[" + std::to_string(x->ne[0]) + "," +
            std::to_string(x->ne[1]) + "] type=" + std::to_string((int)x->type) +
            " lp=" + std::to_string(pad_left) + " rp=" + std::to_string(pad_right) + ")");
    }
    return out;
}

// Causal Conv1d on [L, C, B] (constant zero left-pad).
struct IndexCausalConv1d : public nn::Module<IndexCausalConv1d> {
    nn::Conv1d& conv = submodule<nn::Conv1d>("conv");
    int kernel_size = 1;

    IndexCausalConv1d() = default;
    IndexCausalConv1d(int k, int stride_v = 1, int dilation_v = 1, int groups_v = 1)
        : kernel_size(k) {
        conv.stride = stride_v;
        conv.padding = 0;
        conv.dilation = dilation_v;
        conv.groups = groups_v;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x, ggml_backend_t selected_backend = nullptr) {
        const int left_pad = (kernel_size - 1) * conv.dilation;
        ggml_backend_t target = selected_backend ? selected_backend : conv.backend;
        ggml_tensor* padded = pad1d_lcn(context, x, left_pad, 0, ggml_ops_ext::ops_pad_mode::constant, 0.0f, target);
        return conv1d_lcn_forward(context, conv, padded, target);
    }
};

struct IndexLayerNorm : public nn::Module<IndexLayerNorm> {
    nn::Parameter& weight = parameter("weight", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));
    nn::Parameter& bias = parameter("bias", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));
    float eps = 1e-5f;

    IndexLayerNorm() = default;
    explicit IndexLayerNorm(float eps_value) : eps(eps_value) {}

    ggml_tensor* forward(nn::Context& context, ggml_tensor* input) {
        return indextts_layer_norm(context, input, weight.tensor(), bias.tensor(), eps);
    }
};

// ConvNeXtBlock operating on [D, T, B] linear/feature layout (channels fastest).
struct IndexConvNeXtBlock : public nn::Module<IndexConvNeXtBlock> {
    nn::Conv1d& dwconv = submodule<nn::Conv1d>("dwconv");
    nn::LayerNorm& norm = submodule<nn::LayerNorm>("norm");
    nn::Linear& pwconv1 = submodule<nn::Linear>("pwconv1");
    nn::Linear& pwconv2 = submodule<nn::Linear>("pwconv2");
    nn::Parameter& gamma = parameter("gamma", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));

    IndexConvNeXtBlock(int dim, float eps = 1e-6f) {
        dwconv.stride = 1;
        dwconv.padding = 3;
        dwconv.dilation = 1;
        dwconv.groups = dim;
        norm.eps = eps;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x_dt, ggml_backend_t backend = nullptr) {
        ggml_context* ctx = context.native_handle();
        // x_dt: [D, T, B] -> [T, D, B]
        ggml_tensor* x_td = ggml_cont(ctx, ggml_transpose(ctx, x_dt));
        ggml_tensor* h_td = conv1d_lcn_forward(context, dwconv, x_td, backend);
        ggml_tensor* h_dt = ggml_cont(ctx, ggml_transpose(ctx, h_td));
        h_dt = norm.forward(context, h_dt, backend);
        h_dt = indextts_linear_forward(context, pwconv1, h_dt);
        h_dt = ggml_gelu_erf(ctx, h_dt);
        h_dt = indextts_linear_forward(context, pwconv2, h_dt);
        h_dt = ggml_mul(ctx, h_dt, gamma.tensor());
        return ggml_add(ctx, x_dt, h_dt);
    }
};

} // namespace indextts
