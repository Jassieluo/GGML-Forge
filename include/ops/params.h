#pragma once

#include "ggml.h"
#include "ops/virtual_ops.h"
#include "ops/contracts/conv_nd.h"

#include <cstring>

namespace ggml_ops_ext {

struct ops_conv_1d_params {
    struct ggml_tensor* w;
    struct ggml_tensor* x;
    struct ggml_tensor* bias;
    int stride;
    int padding;
    int dilation;
    int groups;
};

inline bool ops_extract_conv_1d_params(struct ggml_tensor* node, ops_conv_1d_params& params) {
    if ((int)node->op == GGML_OP_OPS_VIRT_CONV_1D) {
        params.w = node->src[0];
        params.x = node->src[1];
        params.bias = node->src[2]; // Can be nullptr
        int32_t* p = (int32_t*)node->op_params;
        params.stride = p[0];
        params.padding = p[1];
        params.dilation = p[2];
        params.groups = p[3];
        return true;
    }

    if (node->op == GGML_OP_MUL_MAT) {
        struct ggml_tensor* src0 = node->src[0];
        struct ggml_tensor* src1 = node->src[1];
        if (!src1) {
            return false;
        }

        struct ggml_tensor* im2col_node = nullptr;
        if (src1->op == GGML_OP_IM2COL) {
            im2col_node = src1;
        } else if (src1->op == GGML_OP_RESHAPE && src1->src[0] &&
                   src1->src[0]->op == GGML_OP_IM2COL) {
            im2col_node = src1->src[0];
        }

        if (im2col_node) {
            struct ggml_tensor* w = src0;
            if (w->op == GGML_OP_RESHAPE) {
                w = w->src[0];
            }
            params.w = w;
            params.x = im2col_node->src[1];
            params.bias = nullptr;
            int32_t* p = (int32_t*)im2col_node->op_params;
            params.stride = p[0];
            params.padding = p[2];
            params.dilation = p[4];
            params.groups = 1;
            return true;
        }
    }
    return false;
}

struct ops_conv_transpose_1d_params {
    struct ggml_tensor* w;
    struct ggml_tensor* x;
    struct ggml_tensor* bias;
    int stride;
    int padding;
    int dilation;
    int groups;
};

inline bool ops_extract_conv_transpose_1d_params(struct ggml_tensor* node,
                                                 ops_conv_transpose_1d_params& params) {
    if ((int)node->op == GGML_OP_OPS_VIRT_CONV_TRANSPOSE_1D) {
        params.w = node->src[0];
        params.x = node->src[1];
        params.bias = node->src[2]; // Can be nullptr
        int32_t* p = (int32_t*)node->op_params;
        params.stride = p[0];
        params.padding = p[1];
        params.dilation = p[2];
        params.groups = p[3];
        return true;
    }
    return false;
}

struct ops_attention_params {
    struct ggml_tensor* q;
    struct ggml_tensor* k;
    struct ggml_tensor* v;
    struct ggml_tensor* bias;
    struct ggml_tensor* attn_w;
    struct ggml_tensor* valid_length;
    struct ggml_tensor* dependency;
    float scale;
    int32_t window_size;
};

inline bool ops_extract_attention_params(struct ggml_tensor* node, ops_attention_params& params) {
    if ((int)node->op == GGML_OP_OPS_VIRT_FUSED_ATTN) {
        params.q = node->src[0];
        params.k = node->src[1];
        params.v = node->src[2];
        params.bias = node->src[3];
        params.attn_w = node->src[4];
        params.valid_length = node->src[5];
        params.dependency = node->src[6];

        int32_t* p = (int32_t*)node->op_params;
        std::memcpy(&params.scale, &p[0], sizeof(float));
        params.window_size = p[1];
        return true;
    }
    return false;
}

struct ops_kv_cache_update_params {
    struct ggml_tensor* cache_k;
    struct ggml_tensor* cache_v;
    struct ggml_tensor* new_k;
    struct ggml_tensor* new_v;
    struct ggml_tensor* position;
};

struct ops_conv_nd_node_params {
    ggml_tensor* weight = nullptr;
    ggml_tensor* input = nullptr;
    ggml_tensor* bias = nullptr;
    ops_conv_nd_encoded_params encoded = {};
};

inline bool ops_extract_conv_nd_params(ggml_tensor* node, ops_conv_nd_node_params& params) {
    if (!node) {
        return false;
    }
    const int op = static_cast<int>(node->op);
    if (op != GGML_OP_OPS_VIRT_CONV_2D && op != GGML_OP_OPS_VIRT_CONV_TRANSPOSE_2D &&
        op != GGML_OP_OPS_VIRT_CONV_3D && op != GGML_OP_OPS_VIRT_CONV_TRANSPOSE_3D) {
        return false;
    }
    params.weight = node->src[0];
    params.input = node->src[1];
    params.bias = node->src[2];
    std::memcpy(&params.encoded, node->op_params, sizeof(params.encoded));
    return params.weight && params.input;
}

inline bool ops_extract_kv_cache_update_params(struct ggml_tensor* node,
                                               ops_kv_cache_update_params& params) {
    if ((int)node->op != GGML_OP_OPS_VIRT_KV_CACHE_UPDATE) {
        return false;
    }
    params.cache_k = node->src[0];
    params.cache_v = node->src[1];
    params.new_k = node->src[2];
    params.new_v = node->src[3];
    params.position = node->src[4];
    return true;
}

struct ops_relative_pe_keys_params {
    struct ggml_tensor* q;
    struct ggml_tensor* emb_rel_k;
    float scale;
    int32_t window_size;
};

inline bool ops_extract_relative_pe_keys_params(struct ggml_tensor* node,
                                                ops_relative_pe_keys_params& params) {
    if ((int)node->op == GGML_OP_OPS_VIRT_RELATIVE_PE_KEYS) {
        params.q = node->src[0];
        params.emb_rel_k = node->src[1];
        int32_t* p = (int32_t*)node->op_params;
        std::memcpy(&params.scale, &p[0], sizeof(float));
        params.window_size = p[1];
        return true;
    }
    return false;
}

struct ops_relative_pe_values_params {
    struct ggml_tensor* attn_w;
    struct ggml_tensor* emb_rel_v;
    int32_t window_size;
};

inline bool ops_extract_relative_pe_values_params(struct ggml_tensor* node,
                                                  ops_relative_pe_values_params& params) {
    if ((int)node->op == GGML_OP_OPS_VIRT_RELATIVE_PE_VALUES) {
        params.attn_w = node->src[0];
        params.emb_rel_v = node->src[1];
        int32_t* p = (int32_t*)node->op_params;
        params.window_size = p[0];
        return true;
    }
    return false;
}

struct ops_instance_norm_params {
    struct ggml_tensor* x;
    struct ggml_tensor* gamma; // Optional (nullptr if none)
    struct ggml_tensor* beta;  // Optional (nullptr if none)
    float eps;
};

inline bool ops_extract_instance_norm_params(struct ggml_tensor* node,
                                             ops_instance_norm_params& params) {
    if ((int)node->op == GGML_OP_OPS_VIRT_INSTANCE_NORM) {
        params.x = node->src[0];
        params.gamma = node->src[1];
        params.beta = node->src[2];
        float* p = (float*)node->op_params;
        params.eps = p[0];
        return true;
    }
    return false;
}

struct ops_snake_params {
    struct ggml_tensor* x;
    float alpha;
};

inline bool ops_extract_snake_params(struct ggml_tensor* node, ops_snake_params& params) {
    if ((int)node->op == GGML_OP_OPS_VIRT_SNAKE) {
        params.x = node->src[0];
        float* p = (float*)node->op_params;
        params.alpha = p[0];
        return true;
    }
    return false;
}

struct ops_snake_beta_params {
    struct ggml_tensor* x;
    struct ggml_tensor* alpha;
    struct ggml_tensor* beta;
};

inline bool ops_extract_snake_beta_params(struct ggml_tensor* node, ops_snake_beta_params& params) {
    if ((int)node->op == GGML_OP_OPS_VIRT_SNAKE_BETA) {
        params.x = node->src[0];
        params.alpha = node->src[1];
        params.beta = node->src[2];
        return true;
    }
    return false;
}

} // namespace ggml_ops_ext
