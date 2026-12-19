#include "conv_nd_kernels.cuh"
#include "conv_nd_pointwise.cuh"

#include <limits>
#include <type_traits>

namespace ggml_ops_ext::cuda {

template <int QuantType, typename WeightT, typename ValueT>
void launch_conv_nd(
    cublasHandle_t cublas, cudaStream_t stream, bool transposed, const ops_conv_nd_node_params& params,
    const ops_conv_nd_desc& desc, ggml_tensor* output, bool tensor_cores
) {
    const int64_t output_volume = desc.output_size[0] * desc.output_size[1] * desc.output_size[2];
    const int block = output_volume >= 128 ? 256 : 32;
    const dim3 grid(static_cast<unsigned>((output_volume + block - 1) / block),
                    static_cast<unsigned>(desc.output_channels), static_cast<unsigned>(desc.batch));
    const int bias_type = !params.bias || params.bias->type == GGML_TYPE_F32 ? 0
        : params.bias->type == GGML_TYPE_F16 ? 1 : 2;
    const bool pointwise = desc.kernel_volume == 1 &&
        params.encoded.stride[0] == 1 && params.encoded.stride[1] == 1 && params.encoded.stride[2] == 1 &&
        params.encoded.padding_before[0] == 0 && params.encoded.padding_before[1] == 0 &&
        params.encoded.padding_before[2] == 0 && params.encoded.padding_after[0] == 0 &&
        params.encoded.padding_after[1] == 0 && params.encoded.padding_after[2] == 0 &&
        output_volume <= std::numeric_limits<int>::max() &&
        desc.input_channels_per_group <= std::numeric_limits<int>::max() &&
        desc.output_channels_per_group <= std::numeric_limits<int>::max() &&
        ggml_is_contiguous(params.weight) && ggml_is_contiguous(params.input) && ggml_is_contiguous(output);
    if constexpr (QuantType < 0 && std::is_same_v<WeightT, ValueT>) {
        if (pointwise && cublas) {
            launch_pointwise_conv_nd_cublas<WeightT, ValueT>(
                cublas, stream, transposed, params, desc, output, bias_type);
            return;
        }
    } else if constexpr (QuantType >= 0 && std::is_same_v<ValueT, float>) {
        if (pointwise && cublas) {
            if (launch_pointwise_conv_nd_quant_cublas<QuantType>(
                    cublas, stream, transposed, params, desc, output, bias_type)) return;
        }
    }
    [[maybe_unused]] const int64_t wmma_channel_tiles = (desc.output_channels_per_group + 15) / 16;
    [[maybe_unused]] const int wmma_warps = static_cast<int>(wmma_channel_tiles < 8 ? wmma_channel_tiles : 8);
    [[maybe_unused]] const int wmma_block = wmma_warps * 32;
    [[maybe_unused]] const int64_t wmma_channel_blocks = (wmma_channel_tiles + 7) / 8;
    const int64_t max_phase_volume =
        ((desc.output_size[0] + params.encoded.stride[0] - 1) / params.encoded.stride[0]) *
        ((desc.output_size[1] + params.encoded.stride[1] - 1) / params.encoded.stride[1]);
    const int64_t transpose_phase_grid_y = static_cast<int64_t>(desc.groups) *
        params.encoded.stride[0] * params.encoded.stride[1] *
        ((desc.output_channels_per_group + 15) / 16);
#define LAUNCH_IMPLICIT() conv_nd_implicit_gemm_kernel<QuantType, WeightT, ValueT><<< \
        dim3(static_cast<unsigned>((output_volume + 15) / 16), \
             static_cast<unsigned>(desc.groups * ((desc.output_channels_per_group + 15) / 16)), \
             static_cast<unsigned>(desc.batch)), 256, 0, stream>>>( \
        params.weight->data, static_cast<const ValueT*>(params.input->data), \
        params.bias ? params.bias->data : nullptr, bias_type, static_cast<ValueT*>(output->data), \
        params.encoded, desc, params.weight->nb[0], params.weight->nb[1], params.weight->nb[2], \
        params.input->nb[0], params.input->nb[1], params.input->nb[2], params.input->nb[3], \
        output->nb[0], output->nb[1], output->nb[2], output->nb[3])
#define LAUNCH_WMMA_F16() conv_nd_wmma_kernel<-1, half, half><<< \
        dim3(static_cast<unsigned>((output_volume + 15) / 16), \
             static_cast<unsigned>(desc.groups * wmma_channel_blocks), \
             static_cast<unsigned>(desc.batch)), wmma_block, 0, stream>>>( \
        params.weight->data, static_cast<const half*>(params.input->data), \
        params.bias ? params.bias->data : nullptr, bias_type, static_cast<half*>(output->data), \
        params.encoded, desc, params.weight->nb[0], params.weight->nb[1], params.weight->nb[2], \
        params.input->nb[0], params.input->nb[1], params.input->nb[2], params.input->nb[3], \
        output->nb[0], output->nb[1], output->nb[2], output->nb[3])
#define LAUNCH_WMMA_QUANT() conv_nd_wmma_kernel<QuantType, void, float><<< \
        dim3(static_cast<unsigned>((output_volume + 15) / 16), \
             static_cast<unsigned>(desc.groups * wmma_channel_blocks), \
             static_cast<unsigned>(desc.batch)), wmma_block, 0, stream>>>( \
        params.weight->data, static_cast<const float*>(params.input->data), \
        params.bias ? params.bias->data : nullptr, bias_type, static_cast<float*>(output->data), \
        params.encoded, desc, params.weight->nb[0], params.weight->nb[1], params.weight->nb[2], \
        params.input->nb[0], params.input->nb[1], params.input->nb[2], params.input->nb[3], \
        output->nb[0], output->nb[1], output->nb[2], output->nb[3])
#define LAUNCH_TRANSPOSE_POINTWISE_WMMA_QUANT() \
    conv_nd_wmma_kernel<QuantType, void, float, true><<< \
        dim3(static_cast<unsigned>((output_volume + 15) / 16), \
             static_cast<unsigned>(desc.groups * wmma_channel_blocks), \
             static_cast<unsigned>(desc.batch)), wmma_block, 0, stream>>>( \
        params.weight->data, static_cast<const float*>(params.input->data), \
        params.bias ? params.bias->data : nullptr, bias_type, static_cast<float*>(output->data), \
        params.encoded, desc, params.weight->nb[0], params.weight->nb[1], params.weight->nb[2], \
        params.input->nb[0], params.input->nb[1], params.input->nb[2], params.input->nb[3], \
        output->nb[0], output->nb[1], output->nb[2], output->nb[3])
#define LAUNCH_TRANSPOSE_WMMA_F16() conv_transpose_2d_phase_wmma_kernel<-1, half, half><<< \
        dim3(static_cast<unsigned>((max_phase_volume + 15) / 16), \
             static_cast<unsigned>(desc.groups * params.encoded.stride[0] * \
                                   params.encoded.stride[1] * wmma_channel_blocks), \
             static_cast<unsigned>(desc.batch)), wmma_block, 0, stream>>>( \
        params.weight->data, static_cast<const half*>(params.input->data), \
        params.bias ? params.bias->data : nullptr, bias_type, static_cast<half*>(output->data), \
        params.encoded, desc, params.weight->nb[0], params.weight->nb[1], params.weight->nb[2], \
        params.input->nb[0], params.input->nb[1], params.input->nb[2], params.input->nb[3], \
        output->nb[0], output->nb[1], output->nb[2], output->nb[3])
#define LAUNCH_TRANSPOSE_WMMA_QUANT() conv_transpose_2d_phase_wmma_kernel<QuantType, void, float><<< \
        dim3(static_cast<unsigned>((max_phase_volume + 15) / 16), \
             static_cast<unsigned>(desc.groups * params.encoded.stride[0] * \
                                   params.encoded.stride[1] * wmma_channel_blocks), \
             static_cast<unsigned>(desc.batch)), wmma_block, 0, stream>>>( \
        params.weight->data, static_cast<const float*>(params.input->data), \
        params.bias ? params.bias->data : nullptr, bias_type, static_cast<float*>(output->data), \
        params.encoded, desc, params.weight->nb[0], params.weight->nb[1], params.weight->nb[2], \
        params.input->nb[0], params.input->nb[1], params.input->nb[2], params.input->nb[3], \
        output->nb[0], output->nb[1], output->nb[2], output->nb[3])
#define LAUNCH_TRANSPOSE_IMPLICIT() conv_transpose_2d_phase_gemm_kernel<QuantType, WeightT, ValueT><<< \
        dim3(static_cast<unsigned>((max_phase_volume + 15) / 16), \
             static_cast<unsigned>(transpose_phase_grid_y), \
             static_cast<unsigned>(desc.batch)), 256, 0, stream>>>( \
        params.weight->data, static_cast<const ValueT*>(params.input->data), \
        params.bias ? params.bias->data : nullptr, bias_type, static_cast<ValueT*>(output->data), \
        params.encoded, desc, params.weight->nb[0], params.weight->nb[1], params.weight->nb[2], \
        params.input->nb[0], params.input->nb[1], params.input->nb[2], params.input->nb[3], \
        output->nb[0], output->nb[1], output->nb[2], output->nb[3])
#define LAUNCH(TRANSPOSED) conv_nd_kernel<QuantType, WeightT, ValueT, TRANSPOSED><<<grid, block, 0, stream>>>( \
        params.weight->data, static_cast<const ValueT*>(params.input->data), \
        params.bias ? params.bias->data : nullptr, bias_type, static_cast<ValueT*>(output->data), \
        params.encoded, desc, params.weight->nb[0], params.weight->nb[1], params.weight->nb[2], \
        params.input->nb[0], params.input->nb[1], params.input->nb[2], params.input->nb[3], \
        output->nb[0], output->nb[1], output->nb[2], output->nb[3])
    const bool use_implicit = !transposed && output_volume >= 64 &&
        desc.input_channels_per_group >= 16 && desc.output_channels_per_group >= 16;
    [[maybe_unused]] const bool use_transpose_pointwise = transposed && desc.kernel_volume == 1 &&
        output_volume >= 64 && desc.input_channels_per_group >= 16 &&
        desc.output_channels_per_group >= 16 &&
        params.encoded.stride[0] == 1 && params.encoded.stride[1] == 1 && params.encoded.stride[2] == 1 &&
        params.encoded.padding_before[0] == 0 && params.encoded.padding_before[1] == 0 &&
        params.encoded.padding_before[2] == 0 && params.encoded.padding_after[0] == 0 &&
        params.encoded.padding_after[1] == 0 && params.encoded.padding_after[2] == 0;
    [[maybe_unused]] const bool use_transpose_implicit = transposed && desc.spatial_dims == 2 &&
        params.encoded.dilation[0] == 1 && params.encoded.dilation[1] == 1 &&
        params.encoded.stride[2] == 1 &&
        (params.encoded.stride[0] > 1 || params.encoded.stride[1] > 1) &&
        max_phase_volume >= 16 && desc.input_channels_per_group >= 16 &&
        desc.output_channels_per_group >= 16 && transpose_phase_grid_y <= 65535;
    [[maybe_unused]] constexpr bool wmma_quant_type = QuantType == GGML_TYPE_Q4_0 || QuantType == GGML_TYPE_Q4_1 ||
        QuantType == GGML_TYPE_Q5_0 || QuantType == GGML_TYPE_Q5_1 || QuantType == GGML_TYPE_Q8_0 ||
        QuantType == GGML_TYPE_Q2_K || QuantType == GGML_TYPE_Q3_K || QuantType == GGML_TYPE_Q4_K ||
        QuantType == GGML_TYPE_Q5_K || QuantType == GGML_TYPE_Q6_K ||
        QuantType == GGML_TYPE_IQ4_NL || QuantType == GGML_TYPE_IQ4_XS ||
        QuantType == GGML_TYPE_MXFP4;
    if constexpr (QuantType < 0 && std::is_same_v<WeightT, half> && std::is_same_v<ValueT, half>) {
        if (use_implicit && tensor_cores) LAUNCH_WMMA_F16();
        else if (use_implicit) LAUNCH_IMPLICIT();
        else if (use_transpose_implicit && tensor_cores) LAUNCH_TRANSPOSE_WMMA_F16();
        else if (use_transpose_implicit) LAUNCH_TRANSPOSE_IMPLICIT();
        else if (transposed) LAUNCH(true);
        else LAUNCH(false);
    } else if constexpr (wmma_quant_type && std::is_same_v<ValueT, float>) {
        if (use_implicit && tensor_cores) LAUNCH_WMMA_QUANT();
        else if (use_implicit) LAUNCH_IMPLICIT();
        else if (use_transpose_pointwise && tensor_cores) LAUNCH_TRANSPOSE_POINTWISE_WMMA_QUANT();
        else if (use_transpose_implicit && tensor_cores) LAUNCH_TRANSPOSE_WMMA_QUANT();
        else if (use_transpose_implicit) LAUNCH_TRANSPOSE_IMPLICIT();
        else if (transposed) LAUNCH(true);
        else LAUNCH(false);
    } else {
        if (use_implicit) LAUNCH_IMPLICIT();
        else if constexpr (QuantType >= 0) {
            if (use_transpose_implicit) LAUNCH_TRANSPOSE_IMPLICIT();
            else if (transposed) LAUNCH(true);
            else LAUNCH(false);
        }
        else if (transposed) LAUNCH(true);
        else LAUNCH(false);
    }
#undef LAUNCH
#undef LAUNCH_IMPLICIT
#undef LAUNCH_WMMA_F16
#undef LAUNCH_WMMA_QUANT
#undef LAUNCH_TRANSPOSE_POINTWISE_WMMA_QUANT
#undef LAUNCH_TRANSPOSE_WMMA_F16
#undef LAUNCH_TRANSPOSE_WMMA_QUANT
#undef LAUNCH_TRANSPOSE_IMPLICIT
}

template <typename ValueT>
bool dispatch_weight(cudaStream_t stream, bool transposed, const ops_conv_nd_node_params& params,
                     const ops_conv_nd_desc& desc, ggml_tensor* output, bool tensor_cores,
                     cublasHandle_t cublas) {
    switch (params.weight->type) {
#define DISPATCH(Q, W) launch_conv_nd<Q, W, ValueT>(cublas, stream, transposed, params, desc, output, tensor_cores)
        case GGML_TYPE_F32: DISPATCH(-1, float); break;
        case GGML_TYPE_F16: DISPATCH(-1, half); break;
        case GGML_TYPE_BF16: DISPATCH(-1, __nv_bfloat16); break;
        case GGML_TYPE_Q4_0: DISPATCH(GGML_TYPE_Q4_0, void); break;
        case GGML_TYPE_Q4_1: DISPATCH(GGML_TYPE_Q4_1, void); break;
        case GGML_TYPE_Q5_0: DISPATCH(GGML_TYPE_Q5_0, void); break;
        case GGML_TYPE_Q5_1: DISPATCH(GGML_TYPE_Q5_1, void); break;
        case GGML_TYPE_Q8_0: DISPATCH(GGML_TYPE_Q8_0, void); break;
        case GGML_TYPE_Q2_K: DISPATCH(GGML_TYPE_Q2_K, void); break;
        case GGML_TYPE_Q3_K: DISPATCH(GGML_TYPE_Q3_K, void); break;
        case GGML_TYPE_Q4_K: DISPATCH(GGML_TYPE_Q4_K, void); break;
        case GGML_TYPE_Q5_K: DISPATCH(GGML_TYPE_Q5_K, void); break;
        case GGML_TYPE_Q6_K: DISPATCH(GGML_TYPE_Q6_K, void); break;
        case GGML_TYPE_IQ4_NL: DISPATCH(GGML_TYPE_IQ4_NL, void); break;
        case GGML_TYPE_IQ4_XS: DISPATCH(GGML_TYPE_IQ4_XS, void); break;
        case GGML_TYPE_MXFP4: DISPATCH(GGML_TYPE_MXFP4, void); break;
        default: return false;
    }
#undef DISPATCH
    return cudaGetLastError() == cudaSuccess;
}

bool ggml_cuda_op_conv_nd_entry(ggml_backend_t backend, ggml_tensor* node) {
    ops_conv_nd_node_params params;
    if (!ops_extract_conv_nd_params(node, params)) return false;
    const int op = static_cast<int>(node->op);
    const int dims = op == GGML_OP_OPS_VIRT_CONV_2D || op == GGML_OP_OPS_VIRT_CONV_TRANSPOSE_2D ? 2 : 3;
    const bool transposed = op == GGML_OP_OPS_VIRT_CONV_TRANSPOSE_2D || op == GGML_OP_OPS_VIRT_CONV_TRANSPOSE_3D;
    ggml_tensor* srcs[] = { params.weight, params.input, params.bias };
    ops_request request = { ggml_backend_get_device(backend), op, srcs, params.bias ? 3 : 2,
                            &params.encoded, sizeof(params.encoded), node };
    ops_conv_nd_desc desc;
    if (!ops_validate_conv_nd_contract(request, dims, transposed, &desc)) return false;
    cudaStream_t stream = ggml_ops_ext_bridge_cuda_get_stream(backend);
    if (!stream) return false;
    const int device = ggml_ops_ext_bridge_cuda_get_device(backend);
    const bool tensor_cores = conv_nd_tensor_cores_available(device);
    cublasHandle_t cublas = ggml_ops_ext_bridge_cuda_get_cublas(backend);
    switch (params.input->type) {
        case GGML_TYPE_F32: return dispatch_weight<float>(stream, transposed, params, desc, node, tensor_cores, cublas);
        case GGML_TYPE_F16: return dispatch_weight<half>(stream, transposed, params, desc, node, tensor_cores, cublas);
        case GGML_TYPE_BF16: return dispatch_weight<__nv_bfloat16>(stream, transposed, params, desc, node, tensor_cores, cublas);
        default: return false;
    }
}

} // namespace ggml_ops_ext::cuda
