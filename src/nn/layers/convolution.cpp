#include "nn/layers/convolution.h"

#include "nn/core/context.h"
#include "nn/functional/convolution.h"
#include "nn/functional/padding.h"
#include "ops/ops.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace nn {

static void check_weight_rank(const Shape& shape, size_t expected, const char* layer) {
    if (shape.size() != expected) {
        throw std::logic_error(
            std::string("nn::") + layer + ": weight must have rank " +
            std::to_string(expected) + ", got " + std::to_string(shape.size()));
    }
}

static bool should_use_f16_gpu_conv(
    const Context& context, ggml_backend_t target, const ggml_tensor* input
) {
    if (context.compute_policy().activation_type != GGML_TYPE_F16 || !target || !input ||
        input->type != GGML_TYPE_F32) {
        return false;
    }
    ggml_backend_dev_t device = ggml_backend_get_device(target);
    return device && ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU;
}

ggml_tensor* Conv1d::forward(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    const bool use_f16 = should_use_f16_gpu_conv(context, target, input);
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, input, GGML_TYPE_F16) : input;
    ggml_tensor* out = functional::conv1d(
        ctx, conv_input, weight.tensor(), bias.local_tensor(),
        stride, padding, dilation, groups, target);
    if (!out) {
        throw std::runtime_error(
            "Conv1d::forward returned nullptr (in=[" +
            std::to_string(conv_input->ne[0]) + "," + std::to_string(conv_input->ne[1]) +
            "] s=" + std::to_string(stride) + " p=" + std::to_string(padding) +
            " d=" + std::to_string(dilation) + " g=" + std::to_string(groups) + ")");
    }
    return (use_f16 && out->type != GGML_TYPE_F32)
        ? ggml_cast(ctx, out, GGML_TYPE_F32)
        : out;
}

ggml_tensor* Conv1d::forward_lcn(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    const bool use_f16 = should_use_f16_gpu_conv(context, target, input);
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, input, GGML_TYPE_F16) : input;
    ggml_tensor* out = functional::conv1d_no_transpose(
        ctx, conv_input, weight.tensor(), bias.local_tensor(),
        stride, padding, dilation, groups, target);
    if (!out) {
        throw std::runtime_error(
            "Conv1d::forward_lcn returned nullptr (in=[" +
            std::to_string(conv_input->ne[0]) + "," + std::to_string(conv_input->ne[1]) + "," +
            std::to_string(conv_input->ne[2]) + "] type=" + std::to_string((int)conv_input->type) +
            ", s=" + std::to_string(stride) + " p=" + std::to_string(padding) +
            " d=" + std::to_string(dilation) + " g=" + std::to_string(groups) + ")");
    }
    return (use_f16 && out->type != GGML_TYPE_F32)
        ? ggml_cast(ctx, out, GGML_TYPE_F32)
        : out;
}

ggml_tensor* ConvTranspose1d::forward(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* lcn = ggml_cont(ctx, ggml_transpose(ctx, input));
    ggml_tensor* out_lcn = forward_lcn(context, lcn);
    return ggml_cont(ctx, ggml_transpose(ctx, out_lcn));
}

ggml_tensor* ConvTranspose1d::forward_lcn(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    const bool use_f16 = should_use_f16_gpu_conv(context, target, input);
    ggml_tensor* w_t = weight.tensor();
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, input, GGML_TYPE_F16) : input;

    const int64_t l_in = input->ne[0];
    const int64_t c_in = input->ne[1];
    const int64_t b_in = std::max<int64_t>(1, input->ne[2]);
    const int64_t kernel = ggml_is_quantized(w_t->type) ? w_t->ne[1] : w_t->ne[0];
    const int64_t c_out = ggml_is_quantized(w_t->type) ? (w_t->ne[0] * groups) : (w_t->ne[1] * groups);

    if (output_padding > 0) {
        if (output_padding >= stride) {
            throw std::invalid_argument("ConvTranspose1d::forward_lcn: output_padding must be < stride");
        }
        ggml_ops_ext::ops_pad_nd_config pcfg;
        pcfg.spatial_dims = 1;
        pcfg.input_size[0] = static_cast<int32_t>(l_in);
        pcfg.padding_before[0] = 0;
        pcfg.padding_after[0] = 1;
        pcfg.mode = ggml_ops_ext::ops_pad_mode::constant;
        pcfg.value = 0.0f;
        conv_input = functional::pad1d(ctx, conv_input, pcfg, target);
        if (!conv_input) {
            throw std::runtime_error("ConvTranspose1d::forward_lcn: pad1d for output_padding returned nullptr");
        }
    }

    ggml_tensor* out = ggml_ops_conv_transpose_1d(
        ctx, w_t, conv_input,
        stride, padding, dilation, groups, target,
        bias.local_tensor());
    if (!out) {
        throw std::runtime_error(
            "ConvTranspose1d::forward_lcn returned nullptr (in=[" +
            std::to_string(l_in) + "," + std::to_string(c_in) + "," + std::to_string(b_in) +
            "] s=" + std::to_string(stride) + " p=" + std::to_string(padding) +
            " op=" + std::to_string(output_padding) + ")");
    }
    if (output_padding > 0) {
        const int64_t target_len = (l_in - 1) * stride - 2LL * padding +
            static_cast<int64_t>(dilation) * (kernel - 1) + output_padding + 1;
        if (out->ne[0] > target_len) {
            if (ggml_n_dims(out) <= 2 && b_in == 1) {
                out = ggml_view_2d(ctx, out, target_len, c_out, out->nb[1], 0);
            } else {
                out = ggml_view_3d(ctx, out, target_len, c_out, b_in, out->nb[1], out->nb[2], 0);
            }
            out = ggml_cont(ctx, out);
        }
    }
    return (use_f16 && out->type != GGML_TYPE_F32)
        ? ggml_cast(ctx, out, GGML_TYPE_F32)
        : out;
}

ggml_tensor* CausalConv1d::forward(Context& context, ggml_tensor* input) {
    const int64_t length = input->ne[0];
    int pad_left = 0;
    int pad_right = 0;
    if (auto_extra_pad) {
        const int k_eff = (kernel_size - 1) * conv.dilation + 1;
        const int stride = conv.stride;
        pad_left = std::max(0, k_eff - stride);
        const double n_frames = std::ceil(
            static_cast<double>(length - k_eff + pad_left) / static_cast<double>(stride) + 1.0);
        const int64_t ideal_len =
            static_cast<int64_t>(n_frames - 1.0) * stride + (k_eff - pad_left);
        pad_right = static_cast<int>(std::max<int64_t>(0, ideal_len - length));
    } else {
        pad_left = (left_pad >= 0) ? left_pad : std::max(0, (kernel_size - 1) * conv.dilation);
        pad_right = 0;
    }

    ggml_tensor* x = input;
    if (pad_left > 0 || pad_right > 0) {
        ggml_ops_ext::ops_pad_nd_config pad_cfg;
        pad_cfg.spatial_dims = 1;
        pad_cfg.input_size[0] = static_cast<int32_t>(length);
        pad_cfg.padding_before[0] = pad_left;
        pad_cfg.padding_after[0] = pad_right;
        pad_cfg.mode = pad_mode;
        pad_cfg.value = 0.0f;
        x = functional::pad1d(context.native_handle(), x, pad_cfg, resolve_backend(context));
        if (!x) {
            throw std::runtime_error("CausalConv1d::forward pad1d returned nullptr");
        }
    }
    return conv.forward_lcn(context, x);
}

ggml_tensor* CausalConvTranspose1d::forward(Context& context, ggml_tensor* input) {
    ggml_tensor* out = conv.forward_lcn(context, input);
    const int trim = (right_trim >= 0) ? right_trim : std::max(0, kernel_size - conv.stride);
    if (trim > 0 && out->ne[0] > trim) {
        ggml_context* ctx = context.native_handle();
        const int64_t trimmed_len = out->ne[0] - trim;
        if (ggml_n_dims(out) <= 2) {
            out = ggml_view_2d(ctx, out, trimmed_len, out->ne[1], out->nb[1], 0);
        } else {
            out = ggml_view_3d(ctx, out, trimmed_len, out->ne[1], out->ne[2], out->nb[1], out->nb[2], 0);
        }
        out = ggml_cont(ctx, out);
    }
    return out;
}

ggml_tensor* Conv2d::forward(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    const Shape& shape = weight.logical_shape();
    check_weight_rank(shape, 4, "Conv2d");
    const bool use_f16 = should_use_f16_gpu_conv(context, target, input);
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, input, GGML_TYPE_F16) : input;
    ggml_tensor* out = functional::conv2d(
        ctx, conv_input, weight.tensor(), bias.local_tensor(),
        stride_width, stride_height, padding_width, padding_height, dilation_width, dilation_height,
        shape[0], shape[1], input->ne[2], shape[3], groups, target);
    if (!out) {
        throw std::runtime_error("nn::Conv2d::forward returned nullptr");
    }
    return (use_f16 && out->type != GGML_TYPE_F32)
        ? ggml_cast(ctx, out, GGML_TYPE_F32)
        : out;
}

ggml_tensor* ConvTranspose2d::forward(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    const Shape& shape = weight.logical_shape();
    check_weight_rank(shape, 4, "ConvTranspose2d");
    ggml_ops_ext::ops_conv_nd_config config;
    config.spatial_dims = 2;
    config.input_size[0] = static_cast<int32_t>(input->ne[0]);
    config.input_size[1] = static_cast<int32_t>(input->ne[1]);
    config.kernel_size[0] = static_cast<int32_t>(shape[0]);
    config.kernel_size[1] = static_cast<int32_t>(shape[1]);
    config.groups = groups;
    for (int axis = 0; axis < 2; ++axis) {
        config.stride[axis] = stride[axis];
        config.padding_before[axis] = config.padding_after[axis] = padding[axis];
        config.output_padding[axis] = output_padding[axis];
        config.dilation[axis] = dilation[axis];
    }
    ggml_tensor* direct_weight = weight.tensor();
    if (ggml_n_dims(direct_weight) == 4 && !ggml_is_quantized(direct_weight->type)) {
        direct_weight = ggml_reshape_2d(
            ctx, direct_weight, shape[0] * shape[1] * shape[2], shape[3]);
        config.weight_layout = ggml_ops_ext::ops_weight_layout::flattened_rows;
    } else if (ggml_n_dims(direct_weight) == 2) {
        config.weight_layout = ggml_ops_ext::ops_weight_layout::flattened_rows;
    }
    const bool use_f16 = should_use_f16_gpu_conv(context, target, input);
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, input, GGML_TYPE_F16) : input;
    ggml_tensor* out = functional::conv_transpose2d(
        ctx, conv_input, direct_weight, config, bias.local_tensor(), target);
    if (!out) {
        throw std::runtime_error("nn::ConvTranspose2d::forward returned nullptr");
    }
    return (use_f16 && out->type != GGML_TYPE_F32)
        ? ggml_cast(ctx, out, GGML_TYPE_F32)
        : out;
}

static ggml_ops_ext::ops_conv_nd_config make_conv3d_config(
    const Shape& shape, const int input_size[3], const int stride[3], const int padding[3],
    const int dilation[3], const int* output_padding, int groups
) {
    ggml_ops_ext::ops_conv_nd_config config;
    config.spatial_dims = 3;
    config.groups = groups;
    for (int axis = 0; axis < 3; ++axis) {
        config.input_size[axis] = input_size[axis];
        config.kernel_size[axis] = static_cast<int32_t>(shape[axis]);
        config.stride[axis] = stride[axis];
        config.padding_before[axis] = config.padding_after[axis] = padding[axis];
        config.dilation[axis] = dilation[axis];
        config.output_padding[axis] = output_padding ? output_padding[axis] : 0;
    }
    return config;
}

ggml_tensor* Conv3d::forward(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    const Shape& shape = weight.logical_shape();
    check_weight_rank(shape, 5, "Conv3d");
    auto config = make_conv3d_config(shape, input_size, stride, padding, dilation, nullptr, groups);
    if (ggml_n_dims(weight.tensor()) <= 2) {
        config.weight_layout = ggml_ops_ext::ops_weight_layout::flattened_rows;
    }
    return functional::conv3d(
        ctx, input, weight.tensor(), config, bias.local_tensor(), resolve_backend(context));
}

ggml_tensor* ConvTranspose3d::forward(Context& context, ggml_tensor* input) {
    ggml_context* ctx = context.native_handle();
    const Shape& shape = weight.logical_shape();
    check_weight_rank(shape, 5, "ConvTranspose3d");
    auto config = make_conv3d_config(shape, input_size, stride, padding, dilation, output_padding, groups);
    if (ggml_n_dims(weight.tensor()) <= 2) {
        config.weight_layout = ggml_ops_ext::ops_weight_layout::flattened_rows;
    }
    return functional::conv_transpose3d(
        ctx, input, weight.tensor(), config, bias.local_tensor(), resolve_backend(context));
}

} // namespace nn
