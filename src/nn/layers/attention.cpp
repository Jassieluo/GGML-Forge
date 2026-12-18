#include "nn/layers/attention.h"

#include "nn/functional/attention.h"
#include "nn/functional/linear.h"
#include "nn/execution/kv_cache.h"
#include "ops/ops.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace nn {

void MultiHeadAttention::enable_qk_norm(float eps) {
    if (!q_norm) {
        q_norm = &submodule<RMSNorm>("q_norm");
    }
    if (!k_norm) {
        k_norm = &submodule<RMSNorm>("k_norm");
    }
    q_norm->eps = eps;
    k_norm->eps = eps;
}

ggml_tensor* MultiHeadAttention::forward(
    Context& context,
    ggml_tensor* input,
    ggml_tensor* mask,
    ggml_tensor* position
) {
    return forward_cross(context, input, input, mask, position, position);
}

ggml_tensor* MultiHeadAttention::forward_cross(
    Context& context,
    ggml_tensor* query_input,
    ggml_tensor* kv_input,
    ggml_tensor* mask,
    ggml_tensor* q_position,
    ggml_tensor* k_position
) {
    if (!query_input || !kv_input) {
        throw std::invalid_argument("nn::MultiHeadAttention::forward: query_input and kv_input must not be null");
    }
    if (n_heads <= 0 || head_dim <= 0) {
        throw std::invalid_argument("nn::MultiHeadAttention::forward: invalid n_heads or head_dim");
    }
    const int kv_heads = (n_kv_heads > 0) ? n_kv_heads : n_heads;
    if (n_heads % kv_heads != 0) {
        throw std::invalid_argument("nn::MultiHeadAttention::forward: n_heads must be divisible by n_kv_heads");
    }

    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);

    const int64_t T_q = query_input->ne[1];
    const int64_t B_q = std::max<int64_t>(1, query_input->ne[2]);
    const int64_t T_kv = kv_input->ne[1];
    const int64_t B_kv = std::max<int64_t>(1, kv_input->ne[2]);
    if (B_q != B_kv) {
        throw std::invalid_argument("nn::MultiHeadAttention::forward: query batch must match kv batch");
    }
    const int64_t B = B_q;
    const bool was_2d = (ggml_n_dims(query_input) <= 2 && B == 1);

    ggml_tensor* q = q_proj.forward(context, query_input);
    ggml_tensor* k = k_proj.forward(context, kv_input);
    ggml_tensor* v = v_proj.forward(context, kv_input);

    // Reshape to [head_dim, heads, seq_len, batch]
    q = ggml_reshape_4d(ctx, q, head_dim, n_heads, T_q, B);
    k = ggml_reshape_4d(ctx, k, head_dim, kv_heads, T_kv, B);
    v = ggml_reshape_4d(ctx, v, head_dim, kv_heads, T_kv, B);

    if (q_norm) {
        q = q_norm->forward(context, q);
    }
    if (k_norm) {
        k = k_norm->forward(context, k);
    }

    const int r_dims = (rope_dims > 0) ? rope_dims : head_dim;
    auto apply_rope_4d = [&](ggml_tensor* tensor, int heads_count, ggml_tensor* pos) {
        if (!pos) return tensor;
        if (rope_mode == RoPEMode::FirstHeadOnly) {
            const size_t elem_bytes = ggml_element_size(tensor);
            ggml_tensor* head0 = ggml_view_4d(
                ctx, tensor, head_dim, 1, tensor->ne[2], B,
                tensor->nb[1], tensor->nb[2], tensor->nb[3], 0);
            head0 = ggml_rope_ext(
                ctx, head0, pos, nullptr, r_dims, rope_type,
                rope_n_ctx, rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            if (heads_count == 1) {
                return ggml_cont(ctx, head0);
            }
            ggml_tensor* tail = ggml_view_4d(
                ctx, tensor, head_dim, heads_count - 1, tensor->ne[2], B,
                tensor->nb[1], tensor->nb[2], tensor->nb[3],
                static_cast<size_t>(head_dim) * elem_bytes);
            return ggml_cont(ctx, ggml_concat(ctx, head0, tail, 1));
        }
        return ggml_rope_ext(
            ctx, tensor, pos, nullptr, r_dims, rope_type,
            rope_n_ctx, rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };

    q = apply_rope_4d(q, n_heads, q_position);
    k = apply_rope_4d(k, kv_heads, k_position);

    // Permute to [head_dim, seq_len, heads, batch] for ggml_ops_attention
    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    ggml_tensor* attn_out = ggml_ops_attention(ctx, q, k, v, mask, nullptr, scale, -1, b);
    if (!attn_out) {
        throw std::runtime_error(
            "nn::MultiHeadAttention::forward: ggml_ops_attention returned nullptr (q=[" +
            std::to_string(q->ne[0]) + "," + std::to_string(q->ne[1]) + "," +
            std::to_string(q->ne[2]) + "," + std::to_string(q->ne[3]) + "], kv_heads=" +
            std::to_string(kv_heads) + ")");
    }

    attn_out = ggml_cont(ctx, ggml_permute(ctx, attn_out, 0, 2, 1, 3));
    attn_out = was_2d
        ? ggml_reshape_2d(ctx, attn_out, n_heads * head_dim, T_q)
        : ggml_reshape_3d(ctx, attn_out, n_heads * head_dim, T_q, B);

    return out_proj.forward(context, attn_out);
}

// KVHeadAttention

KVHeadAttention::~KVHeadAttention() {
    reset_packed_projections();
}

void KVHeadAttention::reset_packed_projections() {
    if (packed_buffer_) {
        ggml_backend_buffer_free(packed_buffer_);
        packed_buffer_ = nullptr;
    }
    if (packed_ctx_) {
        ggml_free(packed_ctx_);
        packed_ctx_ = nullptr;
    }
    packed_weight_ = nullptr;
    packed_bias_ = nullptr;
    packed_backend_ = nullptr;
    packed_mode_ = PackedMode::None;
}

bool KVHeadAttention::pack_projections(ggml_backend_t backend) {
    reset_packed_projections();
    if (!backend || n_heads <= 0 || head_dim <= 0) return false;
    if (!q_proj.weight.is_bound() || !k_proj.weight.is_bound() || !v_proj.weight.is_bound()) {
        return false;
    }
    ggml_tensor* qw = q_proj.weight.local_tensor();
    ggml_tensor* kw = k_proj.weight.local_tensor();
    ggml_tensor* vw = v_proj.weight.local_tensor();
    const int64_t dim = static_cast<int64_t>(n_heads) * head_dim;
    auto is_square_2d = [&](const ggml_tensor* t) {
        return t && t->ne[0] == dim && t->ne[1] == dim &&
               t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
    };
    if (!is_square_2d(qw) || !is_square_2d(kw) || !is_square_2d(vw) || qw->type != kw->type) {
        return false;
    }

    const bool pack_v = (vw->type == qw->type);
    const ggml_tensor* qb = q_proj.bias.local_tensor();
    const ggml_tensor* kb = k_proj.bias.local_tensor();
    const ggml_tensor* vb = v_proj.bias.local_tensor();
    const bool has_bias = (qb != nullptr);
    auto valid_bias = [&](const ggml_tensor* b) {
        return has_bias
            ? (b && b->type == GGML_TYPE_F32 && b->ne[0] == dim && b->ne[1] == 1 && ggml_is_contiguous(b))
            : (b == nullptr);
    };
    if (!valid_bias(qb) || !valid_bias(kb) || (pack_v && !valid_bias(vb))) {
        return false;
    }

    const int n_pack = pack_v ? 3 : 2;
    ggml_init_params init_params{
        /*.mem_size   =*/ ggml_tensor_overhead() * 4,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    packed_ctx_ = ggml_init(init_params);
    if (!packed_ctx_) return false;

    packed_weight_ = ggml_new_tensor_2d(packed_ctx_, qw->type, dim, dim * n_pack);
    if (has_bias) {
        packed_bias_ = ggml_new_tensor_1d(packed_ctx_, GGML_TYPE_F32, dim * n_pack);
    }
    packed_buffer_ = ggml_backend_alloc_ctx_tensors(packed_ctx_, backend);
    if (!packed_buffer_) {
        reset_packed_projections();
        return false;
    }

    auto read_bytes = [](const ggml_tensor* t, std::vector<uint8_t>& dst) {
        const size_t nbytes = ggml_nbytes(t);
        dst.resize(nbytes);
        if (t->buffer) {
            ggml_backend_tensor_get(t, dst.data(), 0, nbytes);
        } else if (t->data) {
            std::memcpy(dst.data(), t->data, nbytes);
        }
    };

    const size_t w_bytes = ggml_nbytes(qw);
    std::vector<uint8_t> staged_w(w_bytes * n_pack);
    std::vector<uint8_t> tmp;
    read_bytes(qw, tmp);
    std::memcpy(staged_w.data(), tmp.data(), w_bytes);
    read_bytes(kw, tmp);
    std::memcpy(staged_w.data() + w_bytes, tmp.data(), w_bytes);
    if (pack_v) {
        read_bytes(vw, tmp);
        std::memcpy(staged_w.data() + 2 * w_bytes, tmp.data(), w_bytes);
    }
    ggml_backend_tensor_set(packed_weight_, staged_w.data(), 0, staged_w.size());

    if (has_bias) {
        const size_t b_bytes = ggml_nbytes(qb);
        std::vector<uint8_t> staged_b(b_bytes * n_pack);
        read_bytes(qb, tmp);
        std::memcpy(staged_b.data(), tmp.data(), b_bytes);
        read_bytes(kb, tmp);
        std::memcpy(staged_b.data() + b_bytes, tmp.data(), b_bytes);
        if (pack_v) {
            read_bytes(vb, tmp);
            std::memcpy(staged_b.data() + 2 * b_bytes, tmp.data(), b_bytes);
        }
        ggml_backend_tensor_set(packed_bias_, staged_b.data(), 0, staged_b.size());
    }

    packed_backend_ = backend;
    packed_mode_ = pack_v ? PackedMode::QKV : PackedMode::QK;
    return true;
}

struct ggml_tensor* KVHeadAttention::decode(
    Context& context,
    struct ggml_tensor* x,
    KVCache& cache,
    struct ggml_tensor* position,
    struct ggml_tensor* valid_length
) {
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);
    const int64_t seq_q = x->ne[1];
    const int64_t dim = static_cast<int64_t>(n_heads) * head_dim;

    ggml_tensor* Q = nullptr;
    ggml_tensor* K = nullptr;
    ggml_tensor* V = nullptr;

    if (seq_q == 1 && packed_mode_ != PackedMode::None && packed_backend_ == b && packed_weight_) {
        ggml_tensor* packed_out = functional::linear(
            ctx, x, packed_weight_, packed_bias_, b, context.compute_policy());
        const size_t slice_bytes = static_cast<size_t>(dim) * ggml_element_size(packed_out);
        const size_t elem_size = ggml_element_size(packed_out);
        const size_t head_stride = static_cast<size_t>(head_dim) * elem_size;
        Q = ggml_view_3d(ctx, packed_out, head_dim, 1, n_heads, head_stride, head_stride, 0);
        K = ggml_view_3d(ctx, packed_out, head_dim, 1, n_heads, head_stride, head_stride, slice_bytes);
        if (packed_mode_ == PackedMode::QKV) {
            V = ggml_view_3d(
                ctx, packed_out, head_dim, 1, n_heads, head_stride, head_stride, 2 * slice_bytes);
        } else {
            ggml_tensor* V_lin = v_proj.forward(context, x);
            V = ggml_reshape_3d(ctx, V_lin, head_dim, 1, n_heads);
        }
    } else {
        Q = q_proj.forward(context, x);
        K = k_proj.forward(context, x);
        V = v_proj.forward(context, x);
        if (seq_q == 1) {
            Q = ggml_reshape_3d(ctx, Q, head_dim, 1, n_heads);
            K = ggml_reshape_3d(ctx, K, head_dim, 1, n_heads);
            V = ggml_reshape_3d(ctx, V, head_dim, 1, n_heads);
        } else {
            Q = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, Q, head_dim, n_heads, seq_q), 0, 2, 1, 3));
            K = ggml_permute(ctx, ggml_reshape_3d(ctx, K, head_dim, n_heads, seq_q), 0, 2, 1, 3);
            V = ggml_permute(ctx, ggml_reshape_3d(ctx, V, head_dim, n_heads, seq_q), 0, 2, 1, 3);
        }
    }

    if (Q->type != GGML_TYPE_F32) Q = ggml_cont(ctx, ggml_cast(ctx, Q, GGML_TYPE_F32));
    ggml_tensor* attended = cache.decode_attention(
        context, layer_idx, Q, K, V, position, valid_length,
        1.0f / std::sqrt(static_cast<float>(head_dim)));
    if (seq_q == 1 && attended->ne[1] == 1 && ggml_is_contiguous(attended)) {
        attended = ggml_reshape_2d(ctx, attended, dim, 1);
    } else {
        attended = ggml_cont(ctx, ggml_permute(ctx, attended, 0, 2, 1, 3));
        attended = ggml_reshape_2d(ctx, attended, dim, seq_q);
    }
    return out_proj.forward(context, attended);
}

struct ggml_tensor* KVHeadAttention::prefill(
    Context& context,
    struct ggml_tensor* x,
    KVCache& cache,
    struct ggml_tensor* mask
) {
    ggml_context* ctx = context.native_handle();
    const int q_len = static_cast<int>(x->ne[1]);
    struct ggml_tensor* Q = q_proj.forward(context, x);
    struct ggml_tensor* K = k_proj.forward(context, x);
    struct ggml_tensor* V = v_proj.forward(context, x);

    Q = ggml_reshape_3d(ctx, Q, head_dim, n_heads, q_len);
    K = ggml_reshape_3d(ctx, K, head_dim, n_heads, q_len);
    V = ggml_reshape_3d(ctx, V, head_dim, n_heads, q_len);

    // Permute K and V to [head_dim, q_len, n_heads]
    struct ggml_tensor* K_perm = ggml_permute(ctx, K, 0, 2, 1, 3);
    struct ggml_tensor* V_perm = ggml_permute(ctx, V, 0, 2, 1, 3);

    struct ggml_tensor* Q_perm = ggml_permute(ctx, Q, 0, 2, 1, 3);
    struct ggml_tensor* Q_cont = ggml_cont(ctx, Q_perm);
    if (Q_cont->type != GGML_TYPE_F32) {
        Q_cont = ggml_cont(ctx, ggml_cast(ctx, Q_cont, GGML_TYPE_F32));
    }
    struct ggml_tensor* kqv = cache.prefill_attention(
        context, layer_idx, Q_cont, K_perm, V_perm,
        1.0f / std::sqrt((float)head_dim), mask);
    kqv = ggml_permute(ctx, kqv, 0, 2, 1, 3);
    kqv = ggml_cont(ctx, kqv);
    kqv = ggml_reshape_2d(ctx, kqv, n_heads * head_dim, q_len);

    struct ggml_tensor* attn_out = out_proj.forward(context, kqv);

    return attn_out;
}

} // namespace nn
