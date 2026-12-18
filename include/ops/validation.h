#pragma once

#include "ggml.h"
#include "ops/types.h"
#include "ops/virtual_ops.h"

#include "ops/contracts/conv1d.h"
#include "ops/contracts/conv_nd.h"
#include "ops/contracts/pool_nd.h"
#include "ops/contracts/pad_nd.h"
#include "ops/contracts/adaptive_pool_nd.h"
#include "ops/contracts/resize_nd.h"
#include "ops/contracts/activation.h"
#include "ops/contracts/normalization.h"
#include "ops/contracts/attention.h"
#include "ops/contracts/sequence.h"
#include "ops/contracts/quantization.h"
#include "ops/contracts/spectral.h"
#include "ops/contracts/recurrent.h"
#include "ops/contracts/reduce_nd.h"
#include "ops/contracts/selection.h"
#include "ops/contracts/grid_sample.h"

#include <cstddef>
#include <cstdint>

namespace ggml_ops_ext {

enum class ops_support_profile {
    cpu,
    gpu,
};

inline bool ops_validate_request_contract(ops_support_profile profile, const ops_request& request) {
    switch (request.op_id) {
    case GGML_OP_OPS_VIRT_MISH:
    case GGML_OP_OPS_VIRT_DOUBLE_SWISH:
        return ops_validate_unary_activation(request);
    case GGML_OP_OPS_VIRT_SNAKE:
        return ops_validate_snake(request);
    case GGML_OP_OPS_VIRT_GATED_TANH_SIGMOID:
        return ops_validate_gated_tanh_sigmoid(request);
    case GGML_OP_OPS_VIRT_GLU:
        return ops_validate_glu(request);
    case GGML_OP_OPS_VIRT_GATED_ACTIVATION:
        return ops_validate_gated_activation(request);
    case GGML_OP_OPS_VIRT_LAYER_NORM:
    case GGML_OP_OPS_VIRT_ADA_LN:
        return ops_validate_affine_norm(request);
    case GGML_OP_OPS_VIRT_FUSED_ATTN:
        return ops_validate_fused_attention(request, profile == ops_support_profile::gpu);
    case GGML_OP_OPS_VIRT_RELATIVE_PE_KEYS:
        return ops_validate_relative_pe_keys(request);
    case GGML_OP_OPS_VIRT_RELATIVE_PE_VALUES:
        return ops_validate_relative_pe_values(request);
    case GGML_OP_OPS_VIRT_INSTANCE_NORM:
        return ops_validate_instance_norm(request);
    case GGML_OP_OPS_VIRT_SNAKE_BETA:
        return ops_validate_snake_beta(request);
    case GGML_OP_OPS_VIRT_ALIAS_FREE_ACTIVATION:
        return ops_validate_alias_free_activation(request);
    case GGML_OP_OPS_VIRT_KV_CACHE_UPDATE:
        return ops_validate_kv_cache_update(request);
    case GGML_OP_OPS_VIRT_FUSED_NORM_ACT:
        return ops_validate_fused_norm_act(request);
    case GGML_OP_OPS_VIRT_POS_ENCODING:
        return ops_validate_pos_encoding(request);
    case GGML_OP_OPS_VIRT_SAMPLE_DIST:
        return ops_validate_sample_dist(request);
    case GGML_OP_OPS_VIRT_STFT:
        return ops_validate_stft(request);
    case GGML_OP_OPS_VIRT_ISTFT:
        return ops_validate_istft(request);
    case GGML_OP_OPS_VIRT_FFT:
        return ops_validate_fft(request);
    case GGML_OP_OPS_VIRT_COMPLEX_ABS:
        return ops_validate_complex_abs(request);
    case GGML_OP_OPS_VIRT_LENGTH_REGULATE:
        return ops_validate_length_regulate(request);
    case GGML_OP_OPS_VIRT_GRU:
        return ops_validate_gru(request);
    case GGML_OP_OPS_VIRT_LSTM:
        return ops_validate_lstm(request);
    case GGML_OP_OPS_VIRT_REDUCE_ND:
        return static_cast<bool>(ops_validate_reduce_nd_contract(request));
    case GGML_OP_OPS_VIRT_ARG_REDUCE_ND:
        return static_cast<bool>(ops_validate_arg_reduce_nd_contract(request));
    case GGML_OP_OPS_VIRT_COMPARE:
        return static_cast<bool>(ops_validate_compare(request));
    case GGML_OP_OPS_VIRT_LOGICAL:
        return static_cast<bool>(ops_validate_logical(request));
    case GGML_OP_OPS_VIRT_WHERE:
        return static_cast<bool>(ops_validate_where(request));
    case GGML_OP_OPS_VIRT_GRID_SAMPLE_2D:
        return static_cast<bool>(ops_validate_grid_sample_2d(request));
    default:
        return false;
    }
}

inline bool ops_describe_conv_weight(int op_id, const ggml_tensor* w, const ggml_tensor* x,
                                     int64_t groups, ops_conv_weight_desc& desc) {
    return ops_describe_conv_weight(op_id, GGML_OP_OPS_VIRT_CONV_1D,
                                    GGML_OP_OPS_VIRT_CONV_TRANSPOSE_1D, w, x, groups, desc);
}

inline bool ops_validate_conv_request(int op_id, struct ggml_tensor* const* srcs, int n_srcs,
                                      const void* raw_params, size_t params_size) {
    return (bool)ops_validate_conv_contract(op_id, GGML_OP_OPS_VIRT_CONV_1D,
                                            GGML_OP_OPS_VIRT_CONV_TRANSPOSE_1D, srcs, n_srcs,
                                            raw_params, params_size);
}

inline bool ops_validate_conv_request(const ops_request& request) {
    if (request.op_id == GGML_OP_OPS_VIRT_CONV_2D ||
        request.op_id == GGML_OP_OPS_VIRT_CONV_TRANSPOSE_2D ||
        request.op_id == GGML_OP_OPS_VIRT_CONV_3D ||
        request.op_id == GGML_OP_OPS_VIRT_CONV_TRANSPOSE_3D) {
        const int dims = request.op_id == GGML_OP_OPS_VIRT_CONV_2D ||
                                 request.op_id == GGML_OP_OPS_VIRT_CONV_TRANSPOSE_2D
                             ? 2
                             : 3;
        const bool transposed = request.op_id == GGML_OP_OPS_VIRT_CONV_TRANSPOSE_2D ||
                                request.op_id == GGML_OP_OPS_VIRT_CONV_TRANSPOSE_3D;
        return (bool)ops_validate_conv_nd_contract(request, dims, transposed);
    }
    int64_t output_length = 0;
    ops_conv_weight_desc weight_desc;
    if (!ops_validate_conv_contract(request.op_id, GGML_OP_OPS_VIRT_CONV_1D,
                                    GGML_OP_OPS_VIRT_CONV_TRANSPOSE_1D, request.srcs,
                                    request.n_srcs, request.params, request.params_size,
                                    &output_length, &weight_desc)) {
        return false;
    }
    if (!request.output) {
        return true;
    }
    const ggml_tensor* x = request.srcs[1];
    return request.output->type == x->type && request.output->ne[0] == output_length &&
           request.output->ne[1] == weight_desc.output_channels &&
           request.output->ne[2] == x->ne[2] && request.output->ne[3] == x->ne[3];
}

} // namespace ggml_ops_ext
