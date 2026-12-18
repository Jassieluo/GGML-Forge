#pragma once

#include "ggml.h"

namespace ggml_ops_ext {

// Virtual operator types starting from 2000 to avoid any conflict with GGML core
enum ops_virt_op_type {
    GGML_OP_OPS_VIRT_BASE = 2000,

    GGML_OP_OPS_VIRT_CONV_1D,
    GGML_OP_OPS_VIRT_CONV_TRANSPOSE_1D,
    GGML_OP_OPS_VIRT_MISH,
    GGML_OP_OPS_VIRT_GATED_TANH_SIGMOID,
    GGML_OP_OPS_VIRT_LAYER_NORM,
    GGML_OP_OPS_VIRT_DOUBLE_SWISH,

    // Originally reserved slots; now implemented. Keep these ids stable:
    // removing or reordering them renumbers every op id after it and breaks
    // the shared ABI between the core and backend libraries.
    GGML_OP_OPS_VIRT_FUSED_ATTN,
    GGML_OP_OPS_VIRT_FUSED_NORM_ACT,
    GGML_OP_OPS_VIRT_POS_ENCODING,

    GGML_OP_OPS_VIRT_GLU,
    GGML_OP_OPS_VIRT_RELATIVE_PE_KEYS,
    GGML_OP_OPS_VIRT_RELATIVE_PE_VALUES,
    GGML_OP_OPS_VIRT_INSTANCE_NORM,
    GGML_OP_OPS_VIRT_SNAKE,
    GGML_OP_OPS_VIRT_SNAKE_BETA,
    GGML_OP_OPS_VIRT_ADA_LN,
    GGML_OP_OPS_VIRT_ALIAS_FREE_ACTIVATION,
    GGML_OP_OPS_VIRT_KV_CACHE_UPDATE,
    GGML_OP_OPS_VIRT_CONV_2D,
    GGML_OP_OPS_VIRT_CONV_TRANSPOSE_2D,
    GGML_OP_OPS_VIRT_CONV_3D,
    GGML_OP_OPS_VIRT_CONV_TRANSPOSE_3D,
    GGML_OP_OPS_VIRT_POOL_1D,
    GGML_OP_OPS_VIRT_POOL_2D,
    GGML_OP_OPS_VIRT_POOL_3D,
    GGML_OP_OPS_VIRT_PAD_1D,
    GGML_OP_OPS_VIRT_PAD_2D,
    GGML_OP_OPS_VIRT_PAD_3D,
    GGML_OP_OPS_VIRT_ADAPTIVE_POOL_1D,
    GGML_OP_OPS_VIRT_ADAPTIVE_POOL_2D,
    GGML_OP_OPS_VIRT_ADAPTIVE_POOL_3D,
    GGML_OP_OPS_VIRT_RESIZE_1D,
    GGML_OP_OPS_VIRT_RESIZE_2D,
    GGML_OP_OPS_VIRT_RESIZE_3D,
    GGML_OP_OPS_VIRT_GATED_ACTIVATION,
    // Fused temperature-softmax + top-k/top-p sampling over a logits row.
    GGML_OP_OPS_VIRT_SAMPLE_DIST,

    // Windowed real FFT analysis/synthesis; see contracts/spectral.h.
    GGML_OP_OPS_VIRT_STFT,
    GGML_OP_OPS_VIRT_ISTFT,
    // Batched 1-D complex FFT (forward/inverse); see contracts/spectral.h.
    GGML_OP_OPS_VIRT_FFT,
    // Magnitude / power of complex-plane tensors; see contracts/spectral.h.
    GGML_OP_OPS_VIRT_COMPLEX_ABS,
    // Variable-count frame repetition for duration-based TTS; contracts/sequence.h.
    GGML_OP_OPS_VIRT_LENGTH_REGULATE,

    // Sequence-level fused recurrent cells; see contracts/recurrent.h.
    GGML_OP_OPS_VIRT_GRU,
    GGML_OP_OPS_VIRT_LSTM,

    // Arbitrary-axis tensor reductions; see contracts/reduce_nd.h.
    GGML_OP_OPS_VIRT_REDUCE_ND,
    GGML_OP_OPS_VIRT_ARG_REDUCE_ND,
    GGML_OP_OPS_VIRT_COMPARE,
    GGML_OP_OPS_VIRT_LOGICAL,
    GGML_OP_OPS_VIRT_WHERE,
    GGML_OP_OPS_VIRT_GRID_SAMPLE_2D,

    GGML_OP_OPS_VIRT_COUNT
};

// Helper to check if a tensor is a custom operator
// Helper to check if a tensor is a custom operator
inline bool ops_is_virt_op(struct ggml_tensor* tensor) {
    if (!tensor) {
        return false;
    }
    int op_val = (int)tensor->op;
    return op_val >= GGML_OP_OPS_VIRT_BASE && op_val < GGML_OP_OPS_VIRT_COUNT;
}

// Custom node factory helper
// Custom node factory helper
struct ggml_tensor* ops_new_virtual_node(struct ggml_context* ctx, ops_virt_op_type op,
                                         ggml_type type, int n_dims, const int64_t* ne, int n_srcs,
                                         struct ggml_tensor** srcs);

// Casts an operand to F32 and materializes it only when a cast was needed.
inline struct ggml_tensor* force_w_f32(struct ggml_context* ctx, struct ggml_tensor* w) {
    if (!w) {
        return nullptr;
    }
    if (w->type == GGML_TYPE_F32) {
        return w;
    }
    struct ggml_tensor* casted = ggml_cast(ctx, w, GGML_TYPE_F32);
    return ggml_cont(ctx, casted);
}

} // namespace ggml_ops_ext
