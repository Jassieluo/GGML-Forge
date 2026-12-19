#include "ops/ops.h"
#include "ggml-impl.h"
#include <algorithm>

struct ggml_tensor* ggml_ops_relative_pe_keys(
    struct ggml_context* ctx,
    struct ggml_tensor* q,
    struct ggml_tensor* emb_rel_k,
    float scale,
    int32_t window_size,
    ggml_backend_t backend
) {
    struct ggml_tensor* srcs[] = { q, emb_rel_k };
    union { float f; int32_t i; } u_scale;
    u_scale.f = scale;
    int32_t params[] = { u_scale.i, window_size };
    // 2. Check if backend registers virtual node support
    if (ggml_ops_backend_supports_op(backend, ggml_ops_ext::GGML_OP_OPS_VIRT_RELATIVE_PE_KEYS,
                                     srcs, 2, params, sizeof(params))) {
        // Output scores shape: [T, T, n_head, batch]
        const int64_t T = q->ne[1];
        const int64_t n_head = q->ne[2];
        const int64_t batch = q->ne[3] > 0 ? q->ne[3] : 1;
        int64_t ne[GGML_MAX_DIMS] = { T, T, n_head, batch };
        const int n_dims = batch > 1 ? 4 : 3;
        struct ggml_tensor* result = ggml_ops_ext::ops_new_virtual_node(
            ctx, ggml_ops_ext::GGML_OP_OPS_VIRT_RELATIVE_PE_KEYS, q->type, n_dims, ne, 2, srcs);

        ggml_set_op_params(result, params, sizeof(params));
        return result;
    }

    // 3. Fallback: Coordinate Shift logic for Keys
    struct ggml_tensor* q_f32 = q->type == GGML_TYPE_F32 ? q : ggml_cast(ctx, q, GGML_TYPE_F32);
    struct ggml_tensor* emb_rel_k_f32 = emb_rel_k->type == GGML_TYPE_F32 ? emb_rel_k : ggml_cast(ctx, emb_rel_k, GGML_TYPE_F32);

    const int64_t d_k = q_f32->ne[0];
    const int64_t T = q_f32->ne[1];
    const int64_t n_head = q_f32->ne[2];
    const int64_t batch = q_f32->ne[3] > 0 ? q_f32->ne[3] : 1;
    const int limit = window_size + 1;

    const int pad_length = std::max((int)T - limit, 0);
    struct ggml_tensor* padded_emb_k = emb_rel_k_f32;
    if (pad_length > 0) {
        struct ggml_tensor* zeros_pad = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_k, pad_length, emb_rel_k_f32->ne[2]);
        zeros_pad = ggml_fill(ctx, zeros_pad, 0.0f);
        struct ggml_tensor* temp = ggml_concat(ctx, zeros_pad, emb_rel_k_f32, 1);
        padded_emb_k = ggml_concat(ctx, temp, zeros_pad, 1);
    }

    const int slice_start = std::max(limit - (int)T, 0);
    const int slice_len = 2 * (int)T - 1;
    const size_t offset_k = slice_start * padded_emb_k->nb[1];
    struct ggml_tensor* rel_emb_k = ggml_view_3d(ctx, padded_emb_k, d_k, slice_len, emb_rel_k_f32->ne[2], padded_emb_k->nb[1], padded_emb_k->nb[2], offset_k);

    struct ggml_tensor* q_scaled = ggml_scale(ctx, q_f32, scale);
    struct ggml_tensor* rel_logits = ggml_mul_mat(ctx, rel_emb_k, q_scaled);

    struct ggml_tensor* zeros_col = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, T, n_head, batch);
    zeros_col = ggml_fill(ctx, zeros_col, 0.0f);
    struct ggml_tensor* x_padded = ggml_concat(ctx, rel_logits, zeros_col, 0); // [2*T, T, n_head, batch]

    struct ggml_tensor* x_flat = ggml_reshape_3d(ctx, x_padded, T * 2 * T, n_head, batch);

    struct ggml_tensor* zeros_flat = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T - 1, n_head, batch);
    zeros_flat = ggml_fill(ctx, zeros_flat, 0.0f);
    struct ggml_tensor* x_flat_padded = ggml_concat(ctx, x_flat, zeros_flat, 0);

    struct ggml_tensor* x_final = ggml_reshape_4d(ctx, x_flat_padded, 2 * T - 1, T + 1, n_head, batch);

    const size_t view_offset = (T - 1) * sizeof(float);
    struct ggml_tensor* scores_local = ggml_view_4d(ctx, x_final, T, T, n_head, batch, x_final->nb[1], x_final->nb[2], x_final->nb[3], view_offset);
    struct ggml_tensor* res = ggml_cont(ctx, scores_local);
    if (res->type != q->type) {
        res = ggml_cast(ctx, res, q->type);
    }
    return res;
}
