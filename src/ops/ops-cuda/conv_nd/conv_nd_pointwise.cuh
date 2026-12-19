#pragma once

#include "conv_nd_common.cuh"

namespace ggml_ops_ext::cuda {

template <typename T>
constexpr cudaDataType_t conv_nd_cuda_data_type();

template <>
constexpr cudaDataType_t conv_nd_cuda_data_type<float>() { return CUDA_R_32F; }

template <>
constexpr cudaDataType_t conv_nd_cuda_data_type<half>() { return CUDA_R_16F; }

template <>
constexpr cudaDataType_t conv_nd_cuda_data_type<__nv_bfloat16>() { return CUDA_R_16BF; }

template <typename ValueT>
__global__ void conv_nd_add_bias_kernel(
    ValueT* output, int64_t total, int64_t output_volume, int64_t output_channels,
    const void* bias, int bias_type
) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;

    const int64_t output_channel = (index / output_volume) % output_channels;
    const float bias_value = bias_type == 0
        ? static_cast<const float*>(bias)[output_channel]
        : bias_type == 1
            ? __half2float(static_cast<const half*>(bias)[output_channel])
            : __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[output_channel]);
    output[index] = conv_nd_from_float<ValueT>(conv_nd_to_float(output[index]) + bias_value);
}

template <typename WeightT, typename ValueT, typename OutputT = ValueT>
void launch_pointwise_conv_nd_cublas(
    cublasHandle_t cublas, cudaStream_t stream, bool transposed,
    const ops_conv_nd_node_params& params, const ops_conv_nd_desc& desc,
    ggml_tensor* output, int bias_type
) {
    CUBLAS_CHECK(cublasSetStream(cublas, stream));

    const int m = static_cast<int>(desc.output_size[0] * desc.output_size[1] * desc.output_size[2]);
    const int n = static_cast<int>(desc.output_channels_per_group);
    const int k = static_cast<int>(desc.input_channels_per_group);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cudaDataType_t weight_type = conv_nd_cuda_data_type<WeightT>();
    const cudaDataType_t value_type = conv_nd_cuda_data_type<ValueT>();
    const cudaDataType_t output_type = conv_nd_cuda_data_type<OutputT>();
    const cublasOperation_t weight_operation = transposed ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int weight_leading_dimension = transposed ? n : k;

    const char* weight_base = static_cast<const char*>(params.weight->data);
    const char* input_base = static_cast<const char*>(params.input->data);
    char* output_base = static_cast<char*>(output->data);
    const size_t weight_outer_stride = desc.weight_layout == ops_weight_layout::flattened_rows
        ? params.weight->nb[1] : params.weight->nb[2];
    const size_t input_channel_stride = desc.spatial_dims == 2 ? params.input->nb[2] : params.input->nb[1];
    const size_t input_batch_stride = desc.spatial_dims == 2 ? params.input->nb[3] : params.input->nb[2];
    const size_t output_channel_stride = desc.spatial_dims == 2 ? output->nb[2] : output->nb[1];
    const size_t output_batch_stride = desc.spatial_dims == 2 ? output->nb[3] : output->nb[2];
    for (int64_t batch = 0; batch < desc.batch; ++batch) {
        for (int64_t group = 0; group < desc.groups; ++group) {
            const int64_t weight_outer = group * (transposed
                ? desc.input_channels_per_group : desc.output_channels_per_group);
            const void* weight = weight_base + weight_outer * weight_outer_stride;
            const void* input = input_base + batch * input_batch_stride +
                group * desc.input_channels_per_group * input_channel_stride;
            void* destination = output_base + batch * output_batch_stride +
                group * desc.output_channels_per_group * output_channel_stride;
            CUBLAS_CHECK(cublasGemmEx(
                cublas,
                CUBLAS_OP_N,
                weight_operation,
                m,
                n,
                k,
                &alpha,
                input,
                value_type,
                m,
                weight,
                weight_type,
                weight_leading_dimension,
                &beta,
                destination,
                output_type,
                m,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }

    if (params.bias) {
        const int64_t total = ggml_nelements(output);
        constexpr int block_size = 256;
        conv_nd_add_bias_kernel<OutputT><<<
            static_cast<unsigned>((total + block_size - 1) / block_size), block_size, 0, stream>>>(
                static_cast<OutputT*>(output->data), total, m, desc.output_channels,
                params.bias->data, bias_type);
    }
}

template <int QuantType, typename DstT>
__global__ void conv_nd_dequantize_pointwise_weight_kernel(
    const void* weight, DstT* out, int64_t outer_count, int64_t inner_count,
    int64_t row_elements, int64_t kernel_volume, ops_weight_layout layout,
    size_t nb0, size_t nb1, size_t nb2
) {
    const int64_t total = outer_count * inner_count;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t outer = idx / inner_count;
    const int64_t inner = idx % inner_count;
    out[idx] = conv_nd_from_float<DstT>(conv_nd_weight<QuantType, void>(
        weight, 0, outer, inner, row_elements, kernel_volume, layout, nb0, nb1, nb2));
}

inline __global__ void conv_nd_cast_f32_to_f16_kernel(const float* src, half* dst, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half(src[idx]);
}

// Pointwise (kernel_volume == 1) quantized ConvND: dequantize the weight to
// half, cast the F32 activation to half and run the cuBLAS pointwise GEMM with
// FP16 tensor cores and F32 accumulation (same idea as the conv1d/convT
// tensor-core path).  Output stays F32 via the mixed OutputT template argument.
template <int QuantType>
bool launch_pointwise_conv_nd_quant_cublas(
    cublasHandle_t cublas, cudaStream_t stream, bool transposed,
    const ops_conv_nd_node_params& params, const ops_conv_nd_desc& desc,
    ggml_tensor* output, int bias_type
) {
    const int64_t outer_count = transposed ? desc.input_channels : desc.output_channels;
    const int64_t inner_count = transposed ? desc.output_channels_per_group : desc.input_channels_per_group;
    const int64_t total = outer_count * inner_count;
    if (total <= 0) return false;
    ops_cuda_alloc<half> weight_f16(stream);
    if (!weight_f16.alloc(static_cast<size_t>(total))) return false;
    const int64_t row_elements = desc.weight_layout == ops_weight_layout::flattened_rows
        ? desc.output_channels_per_group * desc.kernel_volume : desc.output_channels_per_group;
    const int block = 256;
    const int grid = static_cast<int>((total + block - 1) / block);
    conv_nd_dequantize_pointwise_weight_kernel<QuantType, half><<<grid, block, 0, stream>>>(
        params.weight->data, weight_f16.get(), outer_count, inner_count, row_elements,
        desc.kernel_volume, desc.weight_layout,
        params.weight->nb[0], params.weight->nb[1], params.weight->nb[2]);
    ggml_tensor wcopy = *params.weight;
    wcopy.data = weight_f16.get();
    wcopy.type = GGML_TYPE_F16;
    wcopy.nb[0] = sizeof(half);
    wcopy.nb[1] = static_cast<size_t>(inner_count) * sizeof(half);
    wcopy.nb[2] = static_cast<size_t>(inner_count) * sizeof(half);

    // F32 activation -> half (the pointwise fast path is only entered for F32 input).
    const int64_t x_len = ggml_nelements(params.input);
    ops_cuda_alloc<half> x_f16(stream);
    if (!x_f16.alloc(static_cast<size_t>(x_len))) return false;
    conv_nd_cast_f32_to_f16_kernel<<<static_cast<unsigned>((x_len + block - 1) / block), block, 0, stream>>>(
        static_cast<const float*>(params.input->data), x_f16.get(), x_len);
    ggml_tensor xcopy = *params.input;
    xcopy.data = x_f16.get();
    xcopy.type = GGML_TYPE_F16;
    xcopy.nb[0] = sizeof(half);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        xcopy.nb[i] = xcopy.nb[i - 1] * static_cast<size_t>(params.input->ne[i - 1]);
    }

    ops_conv_nd_node_params p2 = params;
    p2.weight = &wcopy;
    p2.input = &xcopy;
    launch_pointwise_conv_nd_cublas<half, half, float>(cublas, stream, transposed, p2, desc, output, bias_type);
    return true;
}

} // namespace ggml_ops_ext::cuda
