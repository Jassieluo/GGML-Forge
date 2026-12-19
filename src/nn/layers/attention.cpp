#include "nn/layers/attention.h"

#include "nn/functional/linear.h"
#include "ops/builders.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nn {

void MultiHeadAttention::enable_qk_norm(float eps) {
    if (!q_norm.has_value()) {
        q_norm.emplace(eps);
    } else {
        q_norm->eps = eps;
    }
    if (!k_norm.has_value()) {
        k_norm.emplace(eps);
    } else {
        k_norm->eps = eps;
    }
}

tensor::Tensor MultiHeadAttention::forward(
    const tensor::Tensor& input,
    const tensor::Tensor& mask,
    const tensor::Tensor& position) {
    return forward_cross(input, input, mask, position, position);
}

tensor::Tensor MultiHeadAttention::forward_cross(
    const tensor::Tensor& query_input,
    const tensor::Tensor& kv_input,
    const tensor::Tensor& mask,
    const tensor::Tensor& q_position,
    const tensor::Tensor& k_position) {
    if (!query_input.defined() || !kv_input.defined()) {
        throw std::invalid_argument("nn::MultiHeadAttention::forward_cross: inputs must not be empty");
    }
    tensor::Context& context = tensor::require_same_context(
        query_input, kv_input, mask, q_position, k_position);
    if ((query_input.ndim() != 2 && query_input.ndim() != 3) ||
        (kv_input.ndim() != 2 && kv_input.ndim() != 3)) {
        throw std::invalid_argument("nn::MultiHeadAttention::forward_cross: expected [T, C] or [B, T, C]");
    }
    if (n_heads <= 0 || head_dim <= 0) {
        throw std::invalid_argument("nn::MultiHeadAttention::forward_cross: invalid n_heads or head_dim");
    }
    const int kv_heads = (n_kv_heads > 0) ? n_kv_heads : n_heads;
    if (n_heads % kv_heads != 0) {
        throw std::invalid_argument("nn::MultiHeadAttention::forward_cross: n_heads must be divisible by n_kv_heads");
    }

    const int64_t B_q = (query_input.ndim() == 3) ? query_input.size(0) : 1;
    const int64_t T_q = query_input.size(-2);
    const int64_t B_kv = (kv_input.ndim() == 3) ? kv_input.size(0) : 1;
    const int64_t T_kv = kv_input.size(-2);
    if (B_q != B_kv) {
        throw std::invalid_argument("nn::MultiHeadAttention::forward_cross: query batch must match kv batch");
    }
    const int64_t B = B_q;
    const bool was_2d = (query_input.ndim() == 2);

    tensor::Context::BackendGuard guard = enter_backend(context);
    ggml_backend_t b = resolve_backend(context);
    ggml_context* ctx = context.native_handle();

    tensor::Tensor q_t = q_proj.forward(query_input);
    tensor::Tensor k_t = k_proj.forward(kv_input);
    tensor::Tensor v_t = v_proj.forward(kv_input);

    q_t = q_t.reshape({B, T_q, n_heads, head_dim});
    k_t = k_t.reshape({B, T_kv, kv_heads, head_dim});
    v_t = v_t.reshape({B, T_kv, kv_heads, head_dim});

    if (q_norm.has_value()) {
        q_t = q_norm->forward(q_t);
    }
    if (k_norm.has_value()) {
        k_t = k_norm->forward(k_t);
    }

    ggml_tensor* q = q_t.as_ggml_4d();
    ggml_tensor* k = k_t.as_ggml_4d();
    ggml_tensor* v = v_t.as_ggml_4d();

    const int r_dims = (rope_dims > 0) ? rope_dims : head_dim;
    auto apply_rope_4d = [&](ggml_tensor* t, int heads_count, ggml_tensor* pos) -> ggml_tensor* {
        if (!pos) return t;
        if (rope_mode == RoPEMode::FirstHeadOnly) {
            const size_t elem_bytes = ggml_element_size(t);
            ggml_tensor* head0 = ggml_view_4d(
                ctx, t, head_dim, 1, t->ne[2], B,
                t->nb[1], t->nb[2], t->nb[3], 0);
            head0 = ggml_rope_ext(
                ctx, head0, pos, nullptr, r_dims, rope_type,
                rope_n_ctx, rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            if (heads_count == 1) {
                return ggml_cont(ctx, head0);
            }
            ggml_tensor* tail = ggml_view_4d(
                ctx, t, head_dim, heads_count - 1, t->ne[2], B,
                t->nb[1], t->nb[2], t->nb[3],
                static_cast<size_t>(head_dim) * elem_bytes);
            return ggml_cont(ctx, ggml_concat(ctx, head0, tail, 1));
        }
        return ggml_rope_ext(
            ctx, t, pos, nullptr, r_dims, rope_type,
            rope_n_ctx, rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };

    ggml_tensor* q_pos_raw = q_position.defined() ? q_position.as_ggml_1d() : nullptr;
    ggml_tensor* k_pos_raw = k_position.defined() ? k_position.as_ggml_1d() : nullptr;
    q = apply_rope_4d(q, n_heads, q_pos_raw);
    k = apply_rope_4d(k, kv_heads, k_pos_raw);

    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    ggml_tensor* mask_raw = mask.defined() ? mask.as_ggml_nd() : nullptr;
    ggml_tensor* attn_out = ggml_ops_attention(ctx, q, k, v, mask_raw, nullptr, scale, -1, b);
    if (!attn_out) {
        throw std::runtime_error(
            "nn::MultiHeadAttention::forward: ggml_ops_attention returned nullptr");
    }

    attn_out = ggml_cont(ctx, ggml_permute(ctx, attn_out, 0, 2, 1, 3));
    tensor::Shape merged_shape = was_2d
        ? tensor::Shape{T_q, n_heads * head_dim}
        : tensor::Shape{B, T_q, n_heads * head_dim};
    ggml_tensor* merged_raw = was_2d
        ? ggml_reshape_2d(ctx, attn_out, n_heads * head_dim, T_q)
        : ggml_reshape_3d(ctx, attn_out, n_heads * head_dim, T_q, B);
    tensor::Tensor merged = tensor::Tensor::from_ggml(context, merged_raw, std::move(merged_shape));
    tensor::Tensor result = out_proj.forward(merged);
    if (backend()) result = result.pin(backend());
    return result;
}

// KVHeadAttention

KVHeadAttention::~KVHeadAttention() {
    reset_packed_projections();
}

KVHeadAttention::KVHeadAttention(KVHeadAttention&& other) noexcept
    : Module(std::move(other)),
      q_proj(std::move(other.q_proj)),
      k_proj(std::move(other.k_proj)),
      v_proj(std::move(other.v_proj)),
      out_proj(std::move(other.out_proj)),
      n_heads(other.n_heads),
      head_dim(other.head_dim),
      layer_idx(other.layer_idx),
      packed_mode_(std::exchange(other.packed_mode_, PackedMode::None)),
      packed_backend_(std::exchange(other.packed_backend_, nullptr)),
      packed_ctx_(std::exchange(other.packed_ctx_, nullptr)),
      packed_buffer_(std::exchange(other.packed_buffer_, nullptr)),
      packed_weight_(std::exchange(other.packed_weight_, nullptr)),
      packed_bias_(std::exchange(other.packed_bias_, nullptr)) {}

KVHeadAttention& KVHeadAttention::operator=(KVHeadAttention&& other) noexcept {
    if (this != &other) {
        reset_packed_projections();
        Module::operator=(std::move(other));
        q_proj = std::move(other.q_proj);
        k_proj = std::move(other.k_proj);
        v_proj = std::move(other.v_proj);
        out_proj = std::move(other.out_proj);
        n_heads = other.n_heads;
        head_dim = other.head_dim;
        layer_idx = other.layer_idx;
        packed_mode_ = std::exchange(other.packed_mode_, PackedMode::None);
        packed_backend_ = std::exchange(other.packed_backend_, nullptr);
        packed_ctx_ = std::exchange(other.packed_ctx_, nullptr);
        packed_buffer_ = std::exchange(other.packed_buffer_, nullptr);
        packed_weight_ = std::exchange(other.packed_weight_, nullptr);
        packed_bias_ = std::exchange(other.packed_bias_, nullptr);
    }
    return *this;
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

bool KVHeadAttention::pack_projections(ggml_backend_t b) {
    reset_packed_projections();
    if (!b || n_heads <= 0 || head_dim <= 0) return false;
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
    auto valid_bias = [&](const ggml_tensor* bias_t) {
        return has_bias
            ? (bias_t && bias_t->type == GGML_TYPE_F32 && bias_t->ne[0] == dim && bias_t->ne[1] == 1 && ggml_is_contiguous(bias_t))
            : (bias_t == nullptr);
    };
    if (!valid_bias(qb) || !valid_bias(kb) || (pack_v && !valid_bias(vb))) {
        return false;
    }

    const int n_pack = pack_v ? 3 : 2;
    packed_ctx_ = ggml_init({ggml_tensor_overhead() * 4, nullptr, true});
    if (!packed_ctx_) return false;

    packed_weight_ = ggml_new_tensor_2d(packed_ctx_, qw->type, dim, dim * n_pack);
    if (has_bias) {
        packed_bias_ = ggml_new_tensor_1d(packed_ctx_, GGML_TYPE_F32, dim * n_pack);
    }
    packed_buffer_ = ggml_backend_alloc_ctx_tensors(packed_ctx_, b);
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

    packed_backend_ = b;
    packed_mode_ = pack_v ? PackedMode::QKV : PackedMode::QK;
    return true;
}

tensor::Tensor KVHeadAttention::decode(
    const tensor::Tensor& input,
    KVCache& cache,
    const tensor::Tensor& position,
    const tensor::Tensor& valid_length) {
    if (!input.defined() || (input.ndim() != 2 && input.ndim() != 3)) {
        throw std::invalid_argument("nn::KVHeadAttention::decode: expected [T, C] or [B, T, C] input");
    }
    tensor::Context& context = tensor::require_same_context(input, position, valid_length);
    tensor::Context::BackendGuard guard = enter_backend(context);
    if (input.ndim() == 3) {
        const int64_t batch = input.size(0);
        const int64_t seq_q = input.size(1);
        tensor::Tensor Q = q_proj.forward(input).reshape({batch, seq_q, n_heads, head_dim}).transpose(1, 2).contiguous();
        if (Q.dtype() != GGML_TYPE_F32) {
            Q = Q.cast(GGML_TYPE_F32).contiguous();
        }
        tensor::Tensor K = k_proj.forward(input).reshape({batch, seq_q, n_heads, head_dim}).transpose(1, 2);
        tensor::Tensor V = v_proj.forward(input).reshape({batch, seq_q, n_heads, head_dim}).transpose(1, 2);
        tensor::Tensor attended = cache.decode_attention(
            layer_idx, Q, K, V, position, valid_length,
            1.0f / std::sqrt(static_cast<float>(head_dim)));
        tensor::Tensor merged = attended.transpose(1, 2).contiguous().reshape({batch, seq_q, n_heads * head_dim});
        tensor::Tensor out = out_proj.forward(merged);
        if (backend()) out = out.pin(backend());
        return out;
    }
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);
    ggml_tensor* x = input.as_ggml_2d();
    const int64_t seq_q = x->ne[1];
    const int64_t dim = static_cast<int64_t>(n_heads) * head_dim;

    ggml_tensor* Q = nullptr;
    ggml_tensor* K = nullptr;
    ggml_tensor* V = nullptr;

    if (seq_q == 1 && packed_mode_ != PackedMode::None && packed_backend_ == b && packed_weight_) {
        ggml_tensor* packed_out = functional::detail::linear(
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
            ggml_tensor* V_lin = v_proj.forward(input).as_ggml_2d();
            V = ggml_reshape_3d(ctx, V_lin, head_dim, 1, n_heads);
        }
    } else {
        Q = q_proj.forward(input).as_ggml_2d();
        K = k_proj.forward(input).as_ggml_2d();
        V = v_proj.forward(input).as_ggml_2d();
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
    tensor::Tensor Q_t = tensor::Tensor::from_ggml(context, Q, {n_heads, seq_q, head_dim});
    tensor::Tensor K_t = tensor::Tensor::from_ggml(context, K, {n_heads, seq_q, head_dim});
    tensor::Tensor V_t = tensor::Tensor::from_ggml(context, V, {n_heads, seq_q, head_dim});
    tensor::Tensor attended = cache.decode_attention(
        layer_idx, Q_t, K_t, V_t, position, valid_length,
        1.0f / std::sqrt(static_cast<float>(head_dim)));
    ggml_tensor* att_raw = attended.raw();
    if (seq_q == 1 && att_raw->ne[1] == 1 && ggml_is_contiguous(att_raw)) {
        att_raw = ggml_reshape_2d(ctx, att_raw, dim, 1);
    } else {
        att_raw = ggml_cont(ctx, ggml_permute(ctx, att_raw, 0, 2, 1, 3));
        att_raw = ggml_reshape_2d(ctx, att_raw, dim, seq_q);
    }
    tensor::Tensor merged = tensor::Tensor::from_ggml(context, att_raw, {seq_q, dim});
    tensor::Tensor out = out_proj.forward(merged);
    if (backend()) out = out.pin(backend());
    return out;
}

tensor::Tensor KVHeadAttention::prefill(
    const tensor::Tensor& input,
    KVCache& cache,
    const tensor::Tensor& mask) {
    if (!input.defined() || (input.ndim() != 2 && input.ndim() != 3)) {
        throw std::invalid_argument("nn::KVHeadAttention::prefill: expected [T, C] or [B, T, C] input");
    }
    tensor::Context& context = tensor::require_same_context(input, mask);
    tensor::Context::BackendGuard guard = enter_backend(context);
    if (input.ndim() == 3) {
        const int64_t batch = input.size(0);
        const int64_t q_len = input.size(1);
        tensor::Tensor Q = q_proj.forward(input).reshape({batch, q_len, n_heads, head_dim}).transpose(1, 2).contiguous();
        if (Q.dtype() != GGML_TYPE_F32) {
            Q = Q.cast(GGML_TYPE_F32).contiguous();
        }
        tensor::Tensor K = k_proj.forward(input).reshape({batch, q_len, n_heads, head_dim}).transpose(1, 2);
        tensor::Tensor V = v_proj.forward(input).reshape({batch, q_len, n_heads, head_dim}).transpose(1, 2);
        tensor::Tensor kqv = cache.prefill_attention(
            layer_idx, Q, K, V, 1.0f / std::sqrt(static_cast<float>(head_dim)), mask);
        tensor::Tensor merged = kqv.transpose(1, 2).contiguous().reshape({batch, q_len, n_heads * head_dim});
        tensor::Tensor out = out_proj.forward(merged);
        if (backend()) out = out.pin(backend());
        return out;
    }
    const int64_t q_len = input.size(0);
    tensor::Tensor Q = q_proj.forward(input).reshape({q_len, n_heads, head_dim}).transpose(0, 1).contiguous();
    if (Q.dtype() != GGML_TYPE_F32) {
        Q = Q.cast(GGML_TYPE_F32).contiguous();
    }
    tensor::Tensor K = k_proj.forward(input).reshape({q_len, n_heads, head_dim}).transpose(0, 1);
    tensor::Tensor V = v_proj.forward(input).reshape({q_len, n_heads, head_dim}).transpose(0, 1);
    tensor::Tensor kqv = cache.prefill_attention(
        layer_idx, Q, K, V, 1.0f / std::sqrt(static_cast<float>(head_dim)), mask);
    tensor::Tensor merged = kqv.transpose(0, 1).contiguous().reshape({q_len, n_heads * head_dim});
    tensor::Tensor out = out_proj.forward(merged);
    if (backend()) out = out.pin(backend());
    return out;
}

} // namespace nn
