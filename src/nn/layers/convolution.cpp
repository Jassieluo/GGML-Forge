#include "nn/layers/convolution.h"

#include "nn/functional/convolution.h"
#include "nn/functional/padding.h"
#include "ops/builders.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace nn {
namespace {

void check_weight_rank(const tensor::Shape& shape, size_t expected, const char* layer) {
    if (shape.size() != expected) {
        throw std::logic_error(
            std::string("nn::") + layer + ": weight must have rank " +
            std::to_string(expected) + ", got " + std::to_string(shape.size()));
    }
}

bool should_use_f16_gpu_conv(
    const tensor::Context& context, ggml_backend_t target, const ggml_tensor* input) {
    if (context.compute_policy().activation_type != GGML_TYPE_F16 || !target || !input ||
        input->type != GGML_TYPE_F32) {
        return false;
    }
    ggml_backend_dev_t device = ggml_backend_get_device(target);
    return device && ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU;
}

tensor::Tensor finish_conv_tensor(
    tensor::Context& context, ggml_tensor* out, tensor::Shape pt_shape, ggml_backend_t b) {
    tensor::Tensor result = tensor::Tensor::from_ggml(context, out, std::move(pt_shape));
    if (b) {
        result = result.pin(b);
    }
    return result;
}

tensor::Shape make_conv1d_out_shape(const tensor::Tensor& input, const ggml_tensor* out) {
    if (input.ndim() == 3) {
        return {input.size(0), out->ne[1], out->ne[0]};
    }
    return {out->ne[1], out->ne[0]};
}

tensor::Shape make_conv2d_out_shape(const tensor::Tensor& input, const ggml_tensor* out) {
    if (input.ndim() == 4) {
        return {input.size(0), out->ne[2], out->ne[1], out->ne[0]};
    }
    return {out->ne[2], out->ne[1], out->ne[0]};
}

ggml_ops_ext::ops_conv_nd_config make_conv3d_config(
    const tensor::Shape& shape, const int input_size[3], const int stride[3],
    const int padding[3], const int dilation[3], const int* output_padding, int groups) {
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

} // namespace

tensor::Tensor Conv1d::forward(const tensor::Tensor& input) {
    if (!input.defined() || (input.ndim() != 2 && input.ndim() != 3)) {
        throw std::invalid_argument("nn::Conv1d::forward: expected [C, L] or [B, C, L] input");
    }
    tensor::Context& context = tensor::require_context(input);
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    ggml_tensor* raw = (input.ndim() == 3) ? input.as_ggml_3d() : input.as_ggml_2d();
    const bool use_f16 = should_use_f16_gpu_conv(context, target, raw);
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, raw, GGML_TYPE_F16) : raw;
    ggml_tensor* out = functional::detail::conv1d_no_transpose(
        ctx, conv_input, weight.tensor(), bias.local_tensor(),
        stride, padding, dilation, groups, target);
    if (!out) {
        throw std::runtime_error("nn::Conv1d::forward returned nullptr");
    }
    if (use_f16 && out->type != GGML_TYPE_F32) {
        out = ggml_cast(ctx, out, GGML_TYPE_F32);
    }
    return finish_conv_tensor(context, out, make_conv1d_out_shape(input, out), backend());
}

tensor::Tensor ConvTranspose1d::forward(const tensor::Tensor& input) {
    if (!input.defined() || (input.ndim() != 2 && input.ndim() != 3)) {
        throw std::invalid_argument("nn::ConvTranspose1d::forward: expected [C, L] or [B, C, L] input");
    }
    tensor::Context& context = tensor::require_context(input);
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    ggml_tensor* raw = (input.ndim() == 3) ? input.as_ggml_3d() : input.as_ggml_2d();
    const bool use_f16 = should_use_f16_gpu_conv(context, target, raw);
    ggml_tensor* w_t = weight.tensor();
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, raw, GGML_TYPE_F16) : raw;

    const int64_t l_in = raw->ne[0];
    const int64_t b_in = std::max<int64_t>(1, raw->ne[2]);
    const int64_t kernel = ggml_is_quantized(w_t->type) ? w_t->ne[1] : w_t->ne[0];
    const int64_t c_out = ggml_is_quantized(w_t->type) ? (w_t->ne[0] * groups) : (w_t->ne[1] * groups);

    if (output_padding > 0) {
        if (output_padding >= stride) {
            throw std::invalid_argument("nn::ConvTranspose1d::forward: output_padding must be < stride");
        }
        ggml_ops_ext::ops_pad_nd_config pcfg;
        pcfg.spatial_dims = 1;
        pcfg.input_size[0] = static_cast<int32_t>(l_in);
        pcfg.padding_before[0] = 0;
        pcfg.padding_after[0] = 1;
        pcfg.mode = ggml_ops_ext::ops_pad_mode::constant;
        pcfg.value = 0.0f;
        conv_input = functional::detail::pad1d(ctx, conv_input, pcfg, target);
        if (!conv_input) {
            throw std::runtime_error("nn::ConvTranspose1d::forward: pad1d returned nullptr");
        }
    }

    ggml_tensor* out = ggml_ops_conv_transpose_1d(
        ctx, w_t, conv_input, stride, padding, dilation, groups, target, bias.local_tensor());
    if (!out) {
        throw std::runtime_error("nn::ConvTranspose1d::forward returned nullptr");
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
    if (use_f16 && out->type != GGML_TYPE_F32) {
        out = ggml_cast(ctx, out, GGML_TYPE_F32);
    }
    return finish_conv_tensor(context, out, make_conv1d_out_shape(input, out), backend());
}

tensor::Tensor CausalConv1d::forward(const tensor::Tensor& input) {
    if (!input.defined() || (input.ndim() != 2 && input.ndim() != 3)) {
        throw std::invalid_argument("nn::CausalConv1d::forward: expected [C, L] or [B, C, L] input");
    }
    tensor::Context& context = tensor::require_context(input);
    tensor::Context::BackendGuard guard = enter_backend(context);
    const int64_t length = input.size(-1);
    int pad_left = 0;
    int pad_right = 0;
    if (auto_extra_pad) {
        const int k_eff = (kernel_size - 1) * conv.dilation + 1;
        const int s = conv.stride;
        pad_left = std::max(0, k_eff - s);
        const double n_frames = std::ceil(
            static_cast<double>(length - k_eff + pad_left) / static_cast<double>(s) + 1.0);
        const int64_t ideal_len =
            static_cast<int64_t>(n_frames - 1.0) * s + (k_eff - pad_left);
        pad_right = static_cast<int>(std::max<int64_t>(0, ideal_len - length));
    } else {
        pad_left = (left_pad >= 0) ? left_pad : std::max(0, (kernel_size - 1) * conv.dilation);
        pad_right = 0;
    }

    tensor::Tensor x = input;
    if (pad_left > 0 || pad_right > 0) {
        ggml_ops_ext::ops_pad_nd_config pad_cfg;
        pad_cfg.spatial_dims = 1;
        pad_cfg.input_size[0] = static_cast<int32_t>(length);
        pad_cfg.padding_before[0] = pad_left;
        pad_cfg.padding_after[0] = pad_right;
        pad_cfg.mode = pad_mode;
        pad_cfg.value = 0.0f;
        x = functional::pad1d(x, pad_cfg);
    }
    tensor::Tensor result = conv.forward(x);
    if (backend()) result = result.pin(backend());
    return result;
}

tensor::Tensor CausalConvTranspose1d::forward(const tensor::Tensor& input) {
    if (!input.defined() || (input.ndim() != 2 && input.ndim() != 3)) {
        throw std::invalid_argument("nn::CausalConvTranspose1d::forward: expected [C, L] or [B, C, L] input");
    }
    tensor::Context& context = tensor::require_context(input);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor out = conv.forward(input);
    const int trim = (right_trim >= 0) ? right_trim : std::max(0, kernel_size - conv.stride);
    if (trim > 0 && out.size(-1) > trim) {
        out = out.slice(-1, 0, out.size(-1) - trim).contiguous();
    }
    if (backend()) out = out.pin(backend());
    return out;
}

tensor::Tensor Conv2d::forward(const tensor::Tensor& input) {
    if (!input.defined() || (input.ndim() != 3 && input.ndim() != 4)) {
        throw std::invalid_argument("nn::Conv2d::forward: expected [C, H, W] or [B, C, H, W] input");
    }
    tensor::Context& context = tensor::require_context(input);
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    const tensor::Shape& shape = weight.logical_shape();
    check_weight_rank(shape, 4, "Conv2d");
    ggml_tensor* raw = (input.ndim() == 4) ? input.as_ggml_4d() : input.as_ggml_3d();
    const bool use_f16 = should_use_f16_gpu_conv(context, target, raw);
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, raw, GGML_TYPE_F16) : raw;
    ggml_tensor* out = functional::detail::conv2d(
        ctx, conv_input, weight.tensor(), bias.local_tensor(),
        stride_width, stride_height, padding_width, padding_height, dilation_width, dilation_height,
        shape[0], shape[1], raw->ne[2], shape[3], groups, target);
    if (!out) {
        throw std::runtime_error("nn::Conv2d::forward returned nullptr");
    }
    if (use_f16 && out->type != GGML_TYPE_F32) {
        out = ggml_cast(ctx, out, GGML_TYPE_F32);
    }
    return finish_conv_tensor(context, out, make_conv2d_out_shape(input, out), backend());
}

tensor::Tensor ConvTranspose2d::forward(const tensor::Tensor& input) {
    if (!input.defined() || (input.ndim() != 3 && input.ndim() != 4)) {
        throw std::invalid_argument("nn::ConvTranspose2d::forward: expected [C, H, W] or [B, C, H, W] input");
    }
    tensor::Context& context = tensor::require_context(input);
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = resolve_backend(context);
    const tensor::Shape& shape = weight.logical_shape();
    check_weight_rank(shape, 4, "ConvTranspose2d");
    ggml_tensor* raw = (input.ndim() == 4) ? input.as_ggml_4d() : input.as_ggml_3d();
    ggml_ops_ext::ops_conv_nd_config config;
    config.spatial_dims = 2;
    config.input_size[0] = static_cast<int32_t>(raw->ne[0]);
    config.input_size[1] = static_cast<int32_t>(raw->ne[1]);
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
    const bool use_f16 = should_use_f16_gpu_conv(context, target, raw);
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, raw, GGML_TYPE_F16) : raw;
    ggml_tensor* out = functional::detail::conv_transpose2d(
        ctx, conv_input, direct_weight, config, bias.local_tensor(), target);
    if (!out) {
        throw std::runtime_error("nn::ConvTranspose2d::forward returned nullptr");
    }
    if (use_f16 && out->type != GGML_TYPE_F32) {
        out = ggml_cast(ctx, out, GGML_TYPE_F32);
    }
    return finish_conv_tensor(context, out, make_conv2d_out_shape(input, out), backend());
}

tensor::Tensor Conv3d::forward(const tensor::Tensor& input) {
    if (!input.defined() || (input.ndim() != 4 && input.ndim() != 5)) {
        throw std::invalid_argument("nn::Conv3d::forward: expected [C, D, H, W] or [B, C, D, H, W] input");
    }
    tensor::Context& context = tensor::require_context(input);
    const bool has_batch = (input.ndim() == 5);
    const int64_t B = has_batch ? input.size(0) : 1;
    const int64_t C = input.size(has_batch ? 1 : 0);
    const int64_t D = input.size(has_batch ? 2 : 1);
    const int64_t H = input.size(has_batch ? 3 : 2);
    const int64_t W = input.size(has_batch ? 4 : 3);

    const tensor::Shape& shape = weight.logical_shape();
    check_weight_rank(shape, 5, "Conv3d");
    const int local_in_size[3] = {
        static_cast<int>(W), static_cast<int>(H), static_cast<int>(D)
    };
    ggml_ops_ext::ops_conv_nd_config config = make_conv3d_config(
        shape, local_in_size, stride, padding, dilation, nullptr, groups);
    if (ggml_n_dims(weight.tensor()) <= 2) {
        config.weight_layout = ggml_ops_ext::ops_weight_layout::flattened_rows;
    }

    tensor::Tensor packed = input.reshape({B, C, D * H * W}).contiguous();
    ggml_tensor* out = functional::detail::conv3d(
        context.native_handle(), packed.as_ggml_3d(), weight.tensor(),
        config, bias.local_tensor(), resolve_backend(context));
    if (!out) {
        throw std::runtime_error("nn::Conv3d::forward returned nullptr");
    }

    const int64_t W_out = (W + 2LL * padding[0] - static_cast<int64_t>(dilation[0]) * (shape[0] - 1) - 1) / stride[0] + 1;
    const int64_t H_out = (H + 2LL * padding[1] - static_cast<int64_t>(dilation[1]) * (shape[1] - 1) - 1) / stride[1] + 1;
    const int64_t D_out = (D + 2LL * padding[2] - static_cast<int64_t>(dilation[2]) * (shape[2] - 1) - 1) / stride[2] + 1;
    const int64_t C_out = out->ne[1];
    tensor::Shape out_shape = has_batch
        ? tensor::Shape{B, C_out, D_out, H_out, W_out}
        : tensor::Shape{C_out, D_out, H_out, W_out};
    return finish_conv_tensor(context, out, std::move(out_shape), backend());
}

tensor::Tensor ConvTranspose3d::forward(const tensor::Tensor& input) {
    if (!input.defined() || (input.ndim() != 4 && input.ndim() != 5)) {
        throw std::invalid_argument("nn::ConvTranspose3d::forward: expected [C, D, H, W] or [B, C, D, H, W] input");
    }
    tensor::Context& context = tensor::require_context(input);
    const bool has_batch = (input.ndim() == 5);
    const int64_t B = has_batch ? input.size(0) : 1;
    const int64_t C = input.size(has_batch ? 1 : 0);
    const int64_t D = input.size(has_batch ? 2 : 1);
    const int64_t H = input.size(has_batch ? 3 : 2);
    const int64_t W = input.size(has_batch ? 4 : 3);

    const tensor::Shape& shape = weight.logical_shape();
    check_weight_rank(shape, 5, "ConvTranspose3d");
    const int local_in_size[3] = {
        static_cast<int>(W), static_cast<int>(H), static_cast<int>(D)
    };
    ggml_ops_ext::ops_conv_nd_config config = make_conv3d_config(
        shape, local_in_size, stride, padding, dilation, output_padding, groups);
    if (ggml_n_dims(weight.tensor()) <= 2) {
        config.weight_layout = ggml_ops_ext::ops_weight_layout::flattened_rows;
    }

    tensor::Tensor packed = input.reshape({B, C, D * H * W}).contiguous();
    ggml_tensor* out = functional::detail::conv_transpose3d(
        context.native_handle(), packed.as_ggml_3d(), weight.tensor(),
        config, bias.local_tensor(), resolve_backend(context));
    if (!out) {
        throw std::runtime_error("nn::ConvTranspose3d::forward returned nullptr");
    }

    const int64_t W_out = (W - 1) * stride[0] - 2LL * padding[0] + static_cast<int64_t>(dilation[0]) * (shape[0] - 1) + output_padding[0] + 1;
    const int64_t H_out = (H - 1) * stride[1] - 2LL * padding[1] + static_cast<int64_t>(dilation[1]) * (shape[1] - 1) + output_padding[1] + 1;
    const int64_t D_out = (D - 1) * stride[2] - 2LL * padding[2] + static_cast<int64_t>(dilation[2]) * (shape[2] - 1) + output_padding[2] + 1;
    const int64_t C_out = out->ne[1];
    tensor::Shape out_shape = has_batch
        ? tensor::Shape{B, C_out, D_out, H_out, W_out}
        : tensor::Shape{C_out, D_out, H_out, W_out};
    return finish_conv_tensor(context, out, std::move(out_shape), backend());
}

} // namespace nn
