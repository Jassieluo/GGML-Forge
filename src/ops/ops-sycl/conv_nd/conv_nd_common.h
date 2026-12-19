#pragma once

#include "ops/ops.h"
#include "../ops_sycl.h"
#include "common.hpp"
#include "../quantized_conv.h"

#include <vector>

namespace ggml_ops_ext::sycl {

template <int QuantType, typename WeightT, typename ValueT, bool Transposed>
class ConvNDKernel;

template <int QuantType, typename WeightT, typename ValueT, bool Transposed>
class ConvNDImplicitGemmKernel;

template <int QuantType, typename WeightT, typename ValueT, int Dims>
class ConvTransposeNDPhaseGemmKernel;

template <typename ValueT>
class ConvNDBiasKernel;

template <int QuantType, typename WeightT, typename ValueT>
class ConvNDIm2ColFloatKernel;

template <int QuantType, typename WeightT, typename ValueT>
class ConvNDIm2colBiasKernel;

template <int QuantType, typename WeightT, typename ValueT>
class ConvNDPackWeightFloatKernel;

template <int QuantType, typename WeightT, typename ValueT, typename PackedT>
class ConvTransposeNDPackWeightKernel;

template <int QuantType, typename WeightT, typename ValueT>
class ConvTransposeNDCol2ImFloatKernel;

template <int QuantType, typename WeightT, typename ValueT>
class ConvNDOutFromFloatKernel;

inline int conv_nd_bias_type_sycl(const ggml_tensor* bias) {
    if (!bias || bias->type == GGML_TYPE_F32) return 0;
    return bias->type == GGML_TYPE_F16 ? 1 : 2;
}

inline float conv_nd_bias_sycl(const void* bias, int bias_type, int64_t channel) {
    if (bias_type == 0) return static_cast<const float*>(bias)[channel];
    if (bias_type == 1) return static_cast<float>(static_cast<const ::sycl::half*>(bias)[channel]);
    return static_cast<float>(static_cast<const ops_sycl_bf16*>(bias)[channel]);
}

template <int QuantType, typename WeightT>
inline float conv_nd_weight_sycl(
    const void* weight, int64_t kernel, int64_t outer, int64_t inner,
    int64_t row_elements, int64_t kernel_volume, ops_weight_layout layout,
    size_t nb0, size_t nb1, size_t nb2
) {
    if constexpr (QuantType >= 0) {
        const int64_t row = layout == ops_weight_layout::flattened_rows ? outer : outer * kernel_volume + kernel;
        const int64_t column = layout == ops_weight_layout::flattened_rows ? inner * kernel_volume + kernel : inner;
        return load_quantized_row_value_sycl<QuantType>(
            weight, row, column, row_elements);
    } else {
        const char* address = layout == ops_weight_layout::flattened_rows
            ? static_cast<const char*>(weight) + outer * nb1 + (inner * kernel_volume + kernel) * nb0
            : static_cast<const char*>(weight) + outer * nb2 + kernel * nb1 + inner * nb0;
        return static_cast<float>(*reinterpret_cast<const WeightT*>(address));
    }
}

template <typename ValueT>
bool launch_pointwise_conv_nd_mkl_sycl(
    ::sycl::queue* queue, bool transposed, const ops_conv_nd_node_params& values,
    const ops_conv_nd_desc& desc, ggml_tensor* output
) {
    if (desc.kernel_volume != 1 || values.weight->type != values.input->type ||
        output->type != values.input->type || !ggml_is_contiguous(values.weight) ||
        !ggml_is_contiguous(values.input) || !ggml_is_contiguous(output)) return false;
    for (int axis = 0; axis < 3; ++axis) {
        if (values.encoded.stride[axis] != 1 || values.encoded.dilation[axis] != 1 ||
            values.encoded.padding_before[axis] != 0 || values.encoded.padding_after[axis] != 0 ||
            values.encoded.output_padding[axis] != 0) return false;
    }

    const int64_t spatial = desc.output_size[0] * desc.output_size[1] * desc.output_size[2];
    if (spatial < 16 || desc.input_channels_per_group < 16 ||
        desc.output_channels_per_group < 16) return false;
    const size_t weight_outer_stride = desc.weight_layout == ops_weight_layout::flattened_rows
        ? values.weight->nb[1] : values.weight->nb[2];
    const size_t expected_weight_stride = static_cast<size_t>(transposed
        ? desc.output_channels_per_group : desc.input_channels_per_group) * sizeof(ValueT);
    if (weight_outer_stride != expected_weight_stride) return false;

    const size_t input_channel_stride = desc.spatial_dims == 2 ? values.input->nb[2] : values.input->nb[1];
    const size_t input_batch_stride = desc.spatial_dims == 2 ? values.input->nb[3] : values.input->nb[2];
    const size_t output_channel_stride = desc.spatial_dims == 2 ? output->nb[2] : output->nb[1];
    const size_t output_batch_stride = desc.spatial_dims == 2 ? output->nb[3] : output->nb[2];
    const char* weight_base = static_cast<const char*>(values.weight->data);
    const char* input_base = static_cast<const char*>(values.input->data);
    char* output_base = static_cast<char*>(output->data);
    std::vector<::sycl::event> events;
    events.reserve(static_cast<size_t>(desc.batch * desc.groups));
    try {
        for (int64_t batch = 0; batch < desc.batch; ++batch) {
            for (int64_t group = 0; group < desc.groups; ++group) {
                const int64_t weight_outer = group * (transposed
                    ? desc.input_channels_per_group : desc.output_channels_per_group);
                const ValueT* weight = reinterpret_cast<const ValueT*>(
                    weight_base + weight_outer * weight_outer_stride);
                const ValueT* input = reinterpret_cast<const ValueT*>(
                    input_base + batch * input_batch_stride +
                    group * desc.input_channels_per_group * input_channel_stride);
                ValueT* destination = reinterpret_cast<ValueT*>(
                    output_base + batch * output_batch_stride +
                    group * desc.output_channels_per_group * output_channel_stride);
                events.push_back(oneapi::mkl::blas::column_major::gemm(
                    *queue,
                    oneapi::mkl::transpose::nontrans,
                    transposed ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans,
                    spatial,
                    desc.output_channels_per_group,
                    desc.input_channels_per_group,
                    ValueT(1),
                    input,
                    spatial,
                    weight,
                    transposed ? desc.output_channels_per_group : desc.input_channels_per_group,
                    ValueT(0),
                    destination,
                    spatial));
            }
        }
    } catch (const std::exception&) {
        return false;
    }

    if (values.bias) {
        const int64_t total = ggml_nelements(output);
        const int64_t output_channels = desc.output_channels;
        const void* bias = values.bias->data;
        const int bias_type = conv_nd_bias_type_sycl(values.bias);
        ValueT* destination = static_cast<ValueT*>(output->data);
        queue->submit([&](::sycl::handler& handler) {
            handler.depends_on(events);
            handler.parallel_for<ConvNDBiasKernel<ValueT>>(
                ::sycl::range<1>(static_cast<size_t>(total)), [=](::sycl::id<1> id) {
                    const int64_t index = static_cast<int64_t>(id[0]);
                    const int64_t output_channel = (index / spatial) % output_channels;
                    const float bias_value = conv_nd_bias_sycl(bias, bias_type, output_channel);
                    destination[index] = static_cast<ValueT>(
                        static_cast<float>(destination[index]) + bias_value);
                });
        });
    }
    return true;
}

} // namespace ggml_ops_ext::sycl
