#include "ops/ops.h"
#include "ggml-impl.h"
#include <algorithm>

struct ggml_tensor* ggml_ops_relative_pe_values(
    struct ggml_context* ctx,
    struct ggml_tensor* attn_w,
    struct ggml_tensor* emb_rel_v,
    struct ggml_tensor* attention_output,
    int32_t window_size,
    ggml_backend_t backend
) {
    struct ggml_tensor* srcs[] = { attn_w, emb_rel_v, attention_output };
    int32_t params[] = { window_size };
    // 2. Check if backend registers virtual node support
    if (ggml_ops_backend_supports_op(backend, ggml_ops_ext::GGML_OP_OPS_VIRT_RELATIVE_PE_VALUES,
                                     srcs, 3, params, sizeof(params))) {
        // Output bias shape: [d_k * n_head, T, batch]
        const int64_t T = attn_w->ne[1];
        const int64_t d_k = emb_rel_v->ne[0];
        const int64_t n_head = attn_w->ne[2];
        const int64_t batch = attn_w->ne[3] > 0 ? attn_w->ne[3] : 1;
        int64_t ne[GGML_MAX_DIMS] = { d_k * n_head, T, batch, 1 };
        const int n_dims = batch > 1 ? 3 : 2;
        struct ggml_tensor* result = ggml_ops_ext::ops_new_virtual_node(
            ctx, ggml_ops_ext::GGML_OP_OPS_VIRT_RELATIVE_PE_VALUES, attn_w->type, n_dims, ne, 3, srcs);

        ggml_set_op_params(result, params, sizeof(params));
        return result;
    }

    // 3. Fallback: Coordinate Shift logic for Values
    struct ggml_tensor* attn_w_f32 = attn_w->type == GGML_TYPE_F32 ? attn_w : ggml_cast(ctx, attn_w, GGML_TYPE_F32);
    struct ggml_tensor* emb_rel_v_f32 = emb_rel_v->type == GGML_TYPE_F32 ? emb_rel_v : ggml_cast(ctx, emb_rel_v, GGML_TYPE_F32);

    const int64_t T = attn_w_f32->ne[1];
    const int64_t d_k = emb_rel_v_f32->ne[0];
    const int64_t n_head = attn_w_f32->ne[2];
    const int64_t batch = attn_w_f32->ne[3] > 0 ? attn_w_f32->ne[3] : 1;
    const int limit = window_size + 1;

    const int pad_length = std::max((int)T - limit, 0);
    struct ggml_tensor* padded_emb_v = emb_rel_v_f32;
    if (pad_length > 0) {
        struct ggml_tensor* zeros_pad = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_k, pad_length, emb_rel_v_f32->ne[2]);
        zeros_pad = ggml_fill(ctx, zeros_pad, 0.0f);
        struct ggml_tensor* temp = ggml_concat(ctx, zeros_pad, emb_rel_v_f32, 1);
        padded_emb_v = ggml_concat(ctx, temp, zeros_pad, 1);
    }

    const int slice_start = std::max(limit - (int)T, 0);
    const int slice_len = 2 * (int)T - 1;
    const size_t offset_v = slice_start * padded_emb_v->nb[1];
    struct ggml_tensor* rel_emb_v = ggml_view_3d(ctx, padded_emb_v, d_k, slice_len, emb_rel_v_f32->ne[2], padded_emb_v->nb[1], padded_emb_v->nb[2], offset_v);

    struct ggml_tensor* zeros_cols = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T - 1, T, n_head, batch);
    zeros_cols = ggml_fill(ctx, zeros_cols, 0.0f);
    struct ggml_tensor* x_padded = ggml_concat(ctx, attn_w_f32, zeros_cols, 0); // [2*T-1, T, n_head, batch]

    struct ggml_tensor* x_flat = ggml_reshape_3d(ctx, x_padded, T * (2 * T - 1), n_head, batch);

    struct ggml_tensor* zeros_beg = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, n_head, batch);
    zeros_beg = ggml_fill(ctx, zeros_beg, 0.0f);
    struct ggml_tensor* x_flat_padded = ggml_concat(ctx, zeros_beg, x_flat, 0);

    struct ggml_tensor* x_final = ggml_reshape_4d(ctx, x_flat_padded, 2 * T, T, n_head, batch);

    const size_t offset_w = 1 * sizeof(float);
    struct ggml_tensor* rel_weights = ggml_cont(ctx, ggml_view_4d(ctx, x_final, 2 * T - 1, T, n_head, batch, x_final->nb[1], x_final->nb[2], x_final->nb[3], offset_w));

    struct ggml_tensor* rel_emb_v_t = ggml_cont(ctx, ggml_transpose(ctx, rel_emb_v));

    struct ggml_tensor* dummy = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, slice_len, d_k, n_head, batch);
    struct ggml_tensor* rel_emb_v_t_repeated = ggml_cont(ctx, ggml_repeat(ctx, rel_emb_v_t, dummy));
    struct ggml_tensor* rel_out_bias = ggml_mul_mat(ctx, rel_weights, rel_emb_v_t_repeated);

    rel_out_bias = ggml_cont(ctx, ggml_permute(ctx, rel_out_bias, 2, 0, 1, 3));
    struct ggml_tensor* rel_out_bias_flat = batch > 1
        ? ggml_reshape_3d(ctx, rel_out_bias, d_k * n_head, T, batch)
        : ggml_reshape_2d(ctx, rel_out_bias, d_k * n_head, T);

    struct ggml_tensor* res = rel_out_bias_flat;
    if (res->type != attn_w->type) {
        res = ggml_cast(ctx, res, attn_w->type);
    }
    return res;
}
