#include "conv_nd_im2col.h"
#include "conv_nd_kernels.h"

namespace ggml_ops_ext::sycl {

template <typename ValueT>
bool dispatch_conv_nd_weight_sycl(::sycl::queue* queue, ggml_backend_t backend, bool transposed,
    const ops_conv_nd_node_params& params, const ops_conv_nd_desc& desc, ggml_tensor* output) {
    if constexpr (std::is_same_v<ValueT, float>) {
        if (params.weight->type == GGML_TYPE_F32 &&
            launch_pointwise_conv_nd_mkl_sycl<float>(queue, transposed, params, desc, output)) return true;
    } else if constexpr (std::is_same_v<ValueT, ::sycl::half>) {
        if (params.weight->type == GGML_TYPE_F16 &&
            launch_pointwise_conv_nd_mkl_sycl<::sycl::half>(queue, transposed, params, desc, output)) return true;
    }
#define LAUNCH(Q, W) do { \
    const int64_t output_volume = desc.output_size[0] * desc.output_size[1] * desc.output_size[2]; \
    if (!transposed && launch_conv_nd_im2col_mkl_sycl<Q, W, ValueT>(queue, backend, params, desc, output)) \
        return true; \
    if (transposed && launch_conv_transpose_nd_im2col_mkl_sycl<Q, W, ValueT>(queue, backend, params, desc, output)) \
        return true; \
    const bool use_implicit = !transposed && output_volume >= 64 && \
        desc.input_channels_per_group >= 16 && desc.output_channels_per_group >= 16; \
    const bool use_transposed_pointwise = transposed && output_volume >= 64 && desc.kernel_volume == 1 && \
        desc.input_channels_per_group >= 16 && desc.output_channels_per_group >= 16 && \
        params.encoded.stride[0] == 1 && params.encoded.stride[1] == 1 && params.encoded.stride[2] == 1 && \
        params.encoded.padding_before[0] == 0 && params.encoded.padding_before[1] == 0 && \
        params.encoded.padding_before[2] == 0; \
    const int64_t max_phase_volume = \
        ((desc.output_size[0] + params.encoded.stride[0] - 1) / params.encoded.stride[0]) * \
        ((desc.output_size[1] + params.encoded.stride[1] - 1) / params.encoded.stride[1]) * \
        ((desc.output_size[2] + params.encoded.stride[2] - 1) / params.encoded.stride[2]); \
    const bool use_transposed_phase = transposed && \
        params.encoded.dilation[0] == 1 && params.encoded.dilation[1] == 1 && \
        params.encoded.dilation[2] == 1 && \
        (params.encoded.stride[0] > 1 || params.encoded.stride[1] > 1 || params.encoded.stride[2] > 1) && \
        max_phase_volume >= 16 && desc.input_channels_per_group >= 16 && \
        desc.output_channels_per_group >= 16; \
    if (use_implicit) launch_conv_nd_implicit_gemm_sycl<Q, W, ValueT, false>(queue, params, desc, output); \
    else if (use_transposed_pointwise) launch_conv_nd_implicit_gemm_sycl<Q, W, ValueT, true>(queue, params, desc, output); \
    else if (use_transposed_phase) launch_conv_transpose_nd_phase_gemm_sycl<Q, W, ValueT>(queue, params, desc, output); \
    else if (transposed) launch_conv_nd_sycl<Q, W, ValueT, true>(queue, params, desc, output); \
    else launch_conv_nd_sycl<Q, W, ValueT, false>(queue, params, desc, output); \
} while (0)
    switch (params.weight->type) {
        case GGML_TYPE_F32: LAUNCH(-1, float); break;
        case GGML_TYPE_F16: LAUNCH(-1, ::sycl::half); break;
        case GGML_TYPE_BF16: LAUNCH(-1, ops_sycl_bf16); break;
        case GGML_TYPE_Q4_0: LAUNCH(GGML_TYPE_Q4_0, void); break;
        case GGML_TYPE_Q4_1: LAUNCH(GGML_TYPE_Q4_1, void); break;
        case GGML_TYPE_Q5_0: LAUNCH(GGML_TYPE_Q5_0, void); break;
        case GGML_TYPE_Q5_1: LAUNCH(GGML_TYPE_Q5_1, void); break;
        case GGML_TYPE_Q8_0: LAUNCH(GGML_TYPE_Q8_0, void); break;
        case GGML_TYPE_Q2_K: LAUNCH(GGML_TYPE_Q2_K, void); break;
        case GGML_TYPE_Q3_K: LAUNCH(GGML_TYPE_Q3_K, void); break;
        case GGML_TYPE_Q4_K: LAUNCH(GGML_TYPE_Q4_K, void); break;
        case GGML_TYPE_Q5_K: LAUNCH(GGML_TYPE_Q5_K, void); break;
        case GGML_TYPE_Q6_K: LAUNCH(GGML_TYPE_Q6_K, void); break;
        case GGML_TYPE_IQ4_NL: LAUNCH(GGML_TYPE_IQ4_NL, void); break;
        case GGML_TYPE_IQ4_XS: LAUNCH(GGML_TYPE_IQ4_XS, void); break;
        case GGML_TYPE_MXFP4: LAUNCH(GGML_TYPE_MXFP4, void); break;
        default: return false;
    }
#undef LAUNCH
    return true;
}

bool ggml_sycl_op_conv_nd_entry(ggml_backend_t backend, ggml_tensor* node) {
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
    ::sycl::queue* queue = static_cast<::sycl::queue*>(ggml_ops_ext_bridge_sycl_get_queue(backend));
    if (!queue) return false;
    if (params.input->type == GGML_TYPE_F32) return dispatch_conv_nd_weight_sycl<float>(queue, backend, transposed, params, desc, node);
    if (params.input->type == GGML_TYPE_F16) return dispatch_conv_nd_weight_sycl<::sycl::half>(queue, backend, transposed, params, desc, node);
    if (params.input->type == GGML_TYPE_BF16) return dispatch_conv_nd_weight_sycl<ops_sycl_bf16>(queue, backend, transposed, params, desc, node);
    return false;
}

} // namespace ggml_ops_ext::sycl
