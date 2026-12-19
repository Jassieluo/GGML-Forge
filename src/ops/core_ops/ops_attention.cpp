#include "ggml-impl.h"
#include "ops/ops.h"
#include <cmath>
#include <cstring>

namespace {

ggml_tensor *try_flash_attention(ggml_context *ctx, ggml_tensor *q,
                                 ggml_tensor *k, ggml_tensor *v,
                                 ggml_tensor *bias, ggml_tensor *attn_w,
                                 float scale, int32_t window_size,
                                 ggml_backend_t backend,
                                 ggml_tensor *valid_length,
                                 ggml_tensor *dependency) {
  if (!backend || attn_w || valid_length || dependency || window_size >= 0) {
    return nullptr;
  }

  if (q->ne[0] <= 0 || q->ne[0] != k->ne[0] || k->ne[1] != v->ne[1] ||
      k->ne[2] != v->ne[2] || k->ne[2] <= 0 || q->ne[2] % k->ne[2] != 0 ||
      q->ne[3] != k->ne[3] || q->ne[3] != v->ne[3]) {
    return nullptr;
  }
  if (q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_F16) {
    return nullptr;
  }
  // On SYCL the flash-attention kernels are slower than the composed path
  // for F32 and quantized KV prefill (measured: 4.2 ms vs 1.5-2.0 ms);
  // only F16 KV prefill is faster with flash attention.
  if (q->ne[1] > 8 && q->type == GGML_TYPE_F32 && k->type != GGML_TYPE_F16) {
    const char * backend_name = ggml_backend_name(backend);
    if (backend_name && std::strstr(backend_name, "SYCL")) {
      return nullptr;
    }
  }
  // ggml_flash_attn_ext_impl requires 16-byte aligned row/head/batch strides on Q
  // and CUDA FlashAttention requires F32 Q.
  if (q->ne[0] % 4 != 0) {
    return nullptr;
  }
  if (bias) {
    if ((bias->type != GGML_TYPE_F16 && bias->type != GGML_TYPE_F32) ||
        bias->ne[0] != k->ne[1] || bias->ne[1] < q->ne[1] ||
        bias->ne[2] <= 0 || q->ne[2] % bias->ne[2] != 0 ||
        bias->ne[3] <= 0 || q->ne[3] % bias->ne[3] != 0) {
      return nullptr;
    }
  }

  ggml_tensor *q_fa = q;
  if (q_fa->type != GGML_TYPE_F32) {
    q_fa = ggml_cast(ctx, q_fa, GGML_TYPE_F32);
    if (!ggml_backend_supports_op(backend, q_fa)) {
      return nullptr;
    }
  }
  if (!ggml_is_contiguous_rows(q_fa)) {
    q_fa = ggml_cont(ctx, q_fa);
  }
  if (q_fa->nb[1] % 16 != 0 || q_fa->nb[2] % 16 != 0 || q_fa->nb[3] % 16 != 0) {
    return nullptr;
  }

  ggml_tensor *mask_fa = nullptr;
  if (bias) {
    mask_fa = bias;
    if (mask_fa->type != GGML_TYPE_F16) {
      mask_fa = ggml_cast(ctx, mask_fa, GGML_TYPE_F16);
      if (!ggml_backend_supports_op(backend, mask_fa)) {
        return nullptr;
      }
    }
    if (!ggml_is_contiguous(mask_fa)) {
      mask_fa = ggml_cont(ctx, mask_fa);
    }
  }

  ggml_tensor *flash =
      ggml_flash_attn_ext(ctx, q_fa, k, v, mask_fa, scale, 0.0f, 0.0f);
  ggml_prec_set_acc(flash, GGML_PREC_F32);
  if (!ggml_backend_supports_op(backend, flash)) {
    return nullptr;
  }

  ggml_tensor *output = ggml_cont(ctx, ggml_permute(ctx, flash, 0, 2, 1, 3));
  if (output->type != q->type) {
    output = ggml_cast(ctx, output, q->type);
  }
  return output;
}

} // namespace

struct ggml_tensor *ggml_ops_attention(
    struct ggml_context *ctx, struct ggml_tensor *q, struct ggml_tensor *k,
    struct ggml_tensor *v, struct ggml_tensor *bias, struct ggml_tensor *attn_w,
    float scale, int32_t window_size, ggml_backend_t backend,
    struct ggml_tensor *valid_length, struct ggml_tensor *dependency) {
  if (ggml_tensor *flash =
          try_flash_attention(ctx, q, k, v, bias, attn_w, scale, window_size,
                              backend, valid_length, dependency)) {
    return flash;
  }

  const bool compressed_cache =
      k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32;
  const bool quantized_cache =
      k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_Q8_0 ||
      v->type == GGML_TYPE_Q4_0 || v->type == GGML_TYPE_Q8_0;
  const char *backend_name = backend ? ggml_backend_name(backend) : nullptr;
  const bool is_sycl =
      backend_name && std::strstr(backend_name, "SYCL") != nullptr;
  const bool is_cuda =
      backend_name && std::strstr(backend_name, "CUDA") != nullptr;
  // CUDA F16 cache decode uses the CUDA attention split-KV kernel (same as the
  // quantized decode path); the cast-to-F32 route is kept for CUDA prefill and
  // for SYCL, where the F16 decode kernel measured slower than the cast path.
  const bool gpu_f16_cache =
      (is_cuda || is_sycl) && compressed_cache && !quantized_cache &&
      (q->ne[1] > 8 || is_sycl);
  const bool gpu_quantized_prefill =
      (is_cuda || is_sycl) && quantized_cache && q->ne[1] > 8;
  if (backend && !attn_w && !valid_length && !dependency && q->type == GGML_TYPE_F32 &&
      (gpu_f16_cache || gpu_quantized_prefill)) {
    struct ggml_tensor *k_f32 =
        ggml_cont(ctx, ggml_cast(ctx, k, GGML_TYPE_F32));
    struct ggml_tensor *v_f32 =
        ggml_cont(ctx, ggml_cast(ctx, v, GGML_TYPE_F32));
    return ggml_ops_attention(ctx, q, k_f32, v_f32, bias, nullptr, scale,
                              window_size, backend);
  }
  if (backend && !attn_w && !valid_length && !dependency && (is_cuda || is_sycl) &&
      q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 &&
      v->type == GGML_TYPE_F32 && q->ne[1] > 8) {
    return ggml_ops_attention(ctx, q, k, v, bias, nullptr, scale, window_size,
                              nullptr);
  }

  struct ggml_tensor *srcs[] = {q,         k, v, bias, attn_w, valid_length,
                                dependency};
  union {
    float f;
    int32_t i;
  } u_scale;
  u_scale.f = scale;
  int32_t params[] = {u_scale.i, window_size};
  // 2. Otherwise check if it supports direct handler execution (virtual node)
  if (ggml_ops_backend_supports_op(backend,
                                   ggml_ops_ext::GGML_OP_OPS_VIRT_FUSED_ATTN,
                                   srcs, 7, params, sizeof(params))) {
    struct ggml_tensor *result = ggml_ops_ext::ops_new_virtual_node(
        ctx, ggml_ops_ext::GGML_OP_OPS_VIRT_FUSED_ATTN, q->type, ggml_n_dims(q),
        q->ne, 7, srcs);

    ggml_set_op_params(result, params, sizeof(params));
    return result;
  }

  // Runtime-length attention requires a backend kernel because a fallback
  // graph would bake the active cache length into tensor views.
  if (valid_length || dependency)
    return nullptr;

  // 3. Fallback: construct standard GGUF/GGML subgraph
  // This allows complete functionality on any backend without custom handler
  // registration.

  // Q: [head_dim, n_heads_q, seq_len_q, batch]
  // K: [head_dim, n_heads_kv, seq_len_kv, batch]
  // V: [head_dim, n_heads_kv, seq_len_kv, batch]

  // Q, K, V are expected in layout: [head_dim, seq_len, n_heads, batch]
  struct ggml_tensor *q_cont = ggml_cont(ctx, q);
  struct ggml_tensor *k_cont = ggml_cont(ctx, k);

  // Compute Q K^T: [seq_len_q, seq_len_kv, n_heads, batch]
  // ggml_mul_mat takes A [K, M] and B [K, N], yields C [N, M]
  // So k_cont [head_dim, seq_len_kv] (A) and q_cont [head_dim, seq_len_q] (B)
  // yields kq [seq_len_q, seq_len_kv, n_heads_q, batch]
  struct ggml_tensor *kq = ggml_mul_mat(ctx, k_cont, q_cont);

  // Scale scores
  kq = ggml_scale(ctx, kq, scale);

  // ggml_mul_mat already returns [seq_len_kv, seq_len_q, heads, batch].
  kq = ggml_cont(ctx, kq);

  // Add bias / mask (shape: [seq_len_kv, seq_len_q, n_heads_q, batch])
  if (bias) {
    kq = ggml_add(ctx, kq, bias);
  }

  // Softmax along ne[0] (seq_len_kv)
  struct ggml_tensor *kq_soft = ggml_soft_max(ctx, kq);

  // Write out weights if requested
  if (attn_w) {
    kq_soft = ggml_cpy(ctx, kq_soft, attn_w);
  }

  // V_perm: [seq_len_kv, head_dim, n_heads_kv, batch]
  // V is [head_dim, seq_len_kv, n_heads_kv, batch], permuting 0 and 1 yields
  // [seq_len_kv, head_dim, n_heads_kv, batch]
  struct ggml_tensor *v_perm = ggml_permute(ctx, v, 1, 0, 2, 3);
  struct ggml_tensor *v_cont = ggml_cont(ctx, v_perm);

  // Multiply by V: [head_dim, seq_len_q, n_heads, batch]
  struct ggml_tensor *kqv = ggml_mul_mat(ctx, v_cont, kq_soft);

  struct ggml_tensor *out = ggml_cont(ctx, kqv);

  return out;
}
