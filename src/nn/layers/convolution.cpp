#include "nn/layers/convolution.h"

#include "nn/core/context.h"
#include "nn/functional/convolution.h"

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

ggml_tensor* Conv1d::forward(
    Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = selected_backend ? selected_backend : backend;
    const bool use_f16 = should_use_f16_gpu_conv(context, target, input);
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, input, GGML_TYPE_F16) : input;
    ggml_tensor* out = functional::conv1d(
        ctx, conv_input, weight.tensor(), bias.local_tensor(),
        stride, padding, dilation, groups, target);
    return (use_f16 && out && out->type != GGML_TYPE_F32)
        ? ggml_cast(ctx, out, GGML_TYPE_F32)
        : out;
}

ggml_tensor* ConvTranspose1d::forward(
    Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = selected_backend ? selected_backend : backend;
    const bool use_f16 = should_use_f16_gpu_conv(context, target, input);
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, input, GGML_TYPE_F16) : input;
    ggml_tensor* out = functional::conv_transpose1d(
        ctx, conv_input, weight.tensor(), bias.local_tensor(), stride, padding, groups, target);
    return (use_f16 && out && out->type != GGML_TYPE_F32)
        ? ggml_cast(ctx, out, GGML_TYPE_F32)
        : out;
}

ggml_tensor* Conv2d::forward(
    Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = selected_backend ? selected_backend : backend;
    const Shape& shape = weight.logical_shape();
    check_weight_rank(shape, 4, "Conv2d");
    const bool use_f16 = should_use_f16_gpu_conv(context, target, input);
    ggml_tensor* conv_input = use_f16 ? ggml_cast(ctx, input, GGML_TYPE_F16) : input;
    ggml_tensor* out = functional::conv2d(
        ctx, conv_input, weight.tensor(), bias.local_tensor(),
        stride_width, stride_height, padding_width, padding_height, dilation_width, dilation_height,
        shape[0], shape[1], input->ne[2], shape[3], groups, target);
    return (use_f16 && out && out->type != GGML_TYPE_F32)
        ? ggml_cast(ctx, out, GGML_TYPE_F32)
        : out;
}

ggml_tensor* ConvTranspose2d::forward(
    Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t target = selected_backend ? selected_backend : backend;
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
    return (use_f16 && out && out->type != GGML_TYPE_F32)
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

ggml_tensor* Conv3d::forward(
    Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    const Shape& shape = weight.logical_shape();
    check_weight_rank(shape, 5, "Conv3d");
    auto config = make_conv3d_config(shape, input_size, stride, padding, dilation, nullptr, groups);
    if (ggml_n_dims(weight.tensor()) <= 2) {
        config.weight_layout = ggml_ops_ext::ops_weight_layout::flattened_rows;
    }
    return functional::conv3d(
        ctx, input, weight.tensor(), config, bias.local_tensor(),
        selected_backend ? selected_backend : backend);
}

ggml_tensor* ConvTranspose3d::forward(
    Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    const Shape& shape = weight.logical_shape();
    check_weight_rank(shape, 5, "ConvTranspose3d");
    auto config = make_conv3d_config(shape, input_size, stride, padding, dilation, output_padding, groups);
    if (ggml_n_dims(weight.tensor()) <= 2) {
        config.weight_layout = ggml_ops_ext::ops_weight_layout::flattened_rows;
    }
    return functional::conv_transpose3d(
        ctx, input, weight.tensor(), config, bias.local_tensor(),
        selected_backend ? selected_backend : backend);
}

} // namespace nn
