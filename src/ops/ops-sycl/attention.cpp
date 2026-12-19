#include "common.hpp"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "ops/ops.h"
#include "ops_sycl.h"
#include "quantized_conv.h"
#include <oneapi/mkl/blas.hpp>

namespace ggml_ops_ext {
namespace sycl {

struct SyclAttentionWorkspace {
  float *ptr = nullptr;
  size_t size = 0;

  const float **q_ptrs = nullptr;
  const float **k_ptrs = nullptr;
  const float **v_ptrs = nullptr;
  float **scores_ptrs = nullptr;
  float **dst_ptrs = nullptr;
  size_t max_ptrs_count = 0;

  ::sycl::queue *last_queue = nullptr;

  // Intentionally no freeing destructor: the workspace lives as a
  // thread_local, and at thread/process teardown the SYCL runtime (and the
  // owning queue) may already be gone 鈥?sycl::free would then crash. The USM
  // allocations are reclaimed with the device context.
  ~SyclAttentionWorkspace() = default;

  void allocate(::sycl::queue *q, size_t req_size, size_t ptrs_count) {
    if (last_queue != q || size < req_size || max_ptrs_count < ptrs_count) {
      if (last_queue) {
        if (ptr)
          ::sycl::free(ptr, *last_queue);
        if (q_ptrs)
          ::sycl::free((void *)q_ptrs, *last_queue);
        if (k_ptrs)
          ::sycl::free((void *)k_ptrs, *last_queue);
        if (v_ptrs)
          ::sycl::free((void *)v_ptrs, *last_queue);
        if (scores_ptrs)
          ::sycl::free(scores_ptrs, *last_queue);
        if (dst_ptrs)
          ::sycl::free(dst_ptrs, *last_queue);
        ptr = nullptr;
        q_ptrs = nullptr;
        k_ptrs = nullptr;
        v_ptrs = nullptr;
        scores_ptrs = nullptr;
        dst_ptrs = nullptr;
      }
      last_queue = q;

      if (req_size > 0) {
        ptr = ::sycl::malloc_device<float>(req_size, *q);
        size = req_size;
      }
      if (ptrs_count > 0) {
        q_ptrs = ::sycl::malloc_shared<const float *>(ptrs_count, *q);
        k_ptrs = ::sycl::malloc_shared<const float *>(ptrs_count, *q);
        v_ptrs = ::sycl::malloc_shared<const float *>(ptrs_count, *q);
        scores_ptrs = ::sycl::malloc_shared<float *>(ptrs_count, *q);
        dst_ptrs = ::sycl::malloc_shared<float *>(ptrs_count, *q);
        max_ptrs_count = ptrs_count;
      }
    }
  }
};

class AttentionSoftmaxBiasSYCLKernel;
class AttentionStreamingF32SYCLKernel;
class AttentionTiledQuantizedPrefillSYCLKernel;
class AttentionQuantizedDecodeSplitSYCLKernel;
class AttentionQuantizedDecodeReduceSYCLKernel;

struct SyclAttentionDecodePartials {
  float *ptr = nullptr;
  size_t size = 0;
  ::sycl::queue *last_queue = nullptr;

  void ensure(::sycl::queue *q, size_t required) {
    if (last_queue == q && size >= required)
      return;
    if (ptr && last_queue)
      ::sycl::free(ptr, *last_queue);
    ptr = ::sycl::malloc_device<float>(required, *q);
    size = required;
    last_queue = q;
  }
};

inline float attention_load_sycl(const char *row, int64_t index, size_t nb0,
                                 int64_t row_elements, int type) {
  switch (type) {
  case GGML_TYPE_F32:
    return *reinterpret_cast<const float *>(row + index * nb0);
  case GGML_TYPE_F16:
    return static_cast<float>(
        *reinterpret_cast<const ::sycl::half *>(row + index * nb0));
  case GGML_TYPE_Q8_0:
    return load_quantized_row_value_sycl<GGML_TYPE_Q8_0>(row, 0, index,
                                                         row_elements);
  default:
    return load_quantized_row_value_sycl<GGML_TYPE_Q4_0>(row, 0, index,
                                                         row_elements);
  }
}

bool ggml_sycl_op_attention(ggml_backend_t backend, struct ggml_tensor *node) {
  try {
    ops_attention_params params;
    if (!ops_extract_attention_params(node, params))
      return false;

    const struct ggml_tensor *q = params.q;
    const struct ggml_tensor *k = params.k;
    const struct ggml_tensor *v = params.v;
    const struct ggml_tensor *bias = params.bias;
    struct ggml_tensor *attn_w = params.attn_w;
    struct ggml_tensor *dst = node;

    float scale = params.scale;

    const int64_t head_dim = q->ne[0];
    const int64_t n_heads_q = q->ne[2];
    const int64_t seq_len_q = q->ne[1];
    const int64_t batch = q->ne[3] > 0 ? q->ne[3] : 1;

    const int64_t n_heads_kv = k->ne[2];
    const int64_t seq_len_kv = k->ne[1];

    const int64_t group_size = n_heads_q / n_heads_kv;

    ::sycl::queue *q_sycl =
        (::sycl::queue *)ggml_ops_ext_bridge_sycl_get_queue(backend);
    if (!q_sycl)
      return false;
    // thread_local so the allocate() reuse logic actually caches across calls;
    // a per-call stack local would malloc/free six USM buffers on every node.
    static thread_local SyclAttentionWorkspace workspace;

    const void *q_raw = q->data;
    const void *k_raw = k->data;
    const void *v_raw = v->data;
    void *dst_raw = dst->data;
    const float *q_d = static_cast<const float *>(q->data);
    const float *k_d = static_cast<const float *>(k->data);
    const float *v_d = static_cast<const float *>(v->data);
    float *dst_d = static_cast<float *>(dst->data);
    const int q_type = q->type;
    const int k_type = k->type;
    const int v_type = v->type;

    const size_t nb_q0 = q->nb[0];
    const size_t nb_q1 = q->nb[1];
    const size_t nb_q2 = q->nb[2];
    const size_t nb_q3 = q->nb[3];

    const size_t nb_k0 = k->nb[0];
    const size_t nb_k1 = k->nb[1];
    const size_t nb_k2 = k->nb[2];
    const size_t nb_k3 = k->nb[3];

    const size_t nb_v0 = v->nb[0];
    const size_t nb_v1 = v->nb[1];
    const size_t nb_v2 = v->nb[2];
    const size_t nb_v3 = v->nb[3];

    const size_t nb_dst0 = dst->nb[0];
    const size_t nb_dst1 = dst->nb[1];
    const size_t nb_dst2 = dst->nb[2];
    const size_t nb_dst3 = dst->nb[3];

    const size_t nb_bias0 = bias ? bias->nb[0] : 0;
    const size_t nb_bias1 = bias ? bias->nb[1] : 0;
    const size_t nb_bias2 = bias ? bias->nb[2] : 0;
    const size_t nb_bias3 = bias ? bias->nb[3] : 0;

    const size_t nb_w0 = attn_w ? attn_w->nb[0] : 0;
    const size_t nb_w1 = attn_w ? attn_w->nb[1] : 0;
    const size_t nb_w2 = attn_w ? attn_w->nb[2] : 0;
    const size_t nb_w3 = attn_w ? attn_w->nb[3] : 0;

    const float *bias_d = bias ? (const float *)bias->data : nullptr;
    float *attn_w_d = attn_w ? (float *)attn_w->data : nullptr;
    const int32_t *valid_length_d =
        params.valid_length
            ? static_cast<const int32_t *>(params.valid_length->data)
            : nullptr;

    const bool float_gemm_path = q->type == GGML_TYPE_F32 &&
                                 k->type == GGML_TYPE_F32 &&
                                 v->type == GGML_TYPE_F32;
    const bool quantized_cache =
        k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_Q8_0 ||
        v->type == GGML_TYPE_Q4_0 || v->type == GGML_TYPE_Q8_0;
    const bool f16_cache = k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16;
    if (!attn_w && !valid_length_d && (quantized_cache || f16_cache) &&
        seq_len_q <= 8 && head_dim <= 128) {
      // Quantized decode: split the KV range across work-groups (each a
      // 32-lane sub-group) so the device has enough parallelism, then merge
      // the partial online-softmax states in a second pass.
      const int64_t n_splits =
          ::sycl::max<int64_t>(1, ::sycl::min<int64_t>(32, seq_len_kv / 32));
      const int64_t groups = batch * n_heads_q * seq_len_q;
      const size_t partial_floats = static_cast<size_t>(groups) * n_splits *
                                    static_cast<size_t>(2 + head_dim);
      static thread_local SyclAttentionDecodePartials partials;
      partials.ensure(q_sycl, partial_floats);
      float *partials_d = partials.ptr;
      if (!partials_d)
        return false;

      q_sycl->submit([&](::sycl::handler &handler) {
        handler.parallel_for<AttentionQuantizedDecodeSplitSYCLKernel>(
            ::sycl::nd_range<1>(
                ::sycl::range<1>(static_cast<size_t>(groups) * n_splits * 32),
                ::sycl::range<1>(32)),
            [=](::sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
              const int lane = static_cast<int>(item.get_local_id(0));
              const int64_t block = static_cast<int64_t>(item.get_group(0));
              const int64_t split = block % n_splits;
              const int64_t group = block / n_splits;
              const int64_t iq = group % seq_len_q;
              const int64_t head_group = group / seq_len_q;
              const int64_t h_q = head_group % n_heads_q;
              const int64_t batch_index = head_group / n_heads_q;
              const int64_t h_kv = h_q / group_size;

              const int64_t chunk = (seq_len_kv + n_splits - 1) / n_splits;
              const int64_t ik_begin = split * chunk;
              const int64_t ik_end =
                  ::sycl::min(seq_len_kv, ik_begin + chunk);

              const char *q_row = reinterpret_cast<const char *>(q_raw) +
                                  batch_index * nb_q3 + h_q * nb_q2 +
                                  iq * nb_q1;
              float accumulator[8] = {};
              float running_max = -3.402823466e+38F;
              float running_sum = 0.0f;
              const auto subgroup = item.get_sub_group();

              for (int64_t ik = ik_begin; ik < ik_end; ++ik) {
                const char *k_row = reinterpret_cast<const char *>(k_raw) +
                                    batch_index * nb_k3 + h_kv * nb_k2 +
                                    ik * nb_k1;
                float dot = 0.0f;
                for (int64_t d = lane; d < head_dim; d += 32) {
                  dot +=
                      attention_load_sycl(q_row, d, nb_q0, head_dim, q_type) *
                      attention_load_sycl(k_row, d, nb_k0, head_dim, k_type);
                }
                const float reduced =
                    ::sycl::reduce_over_group(subgroup, dot, ::sycl::plus<float>());
                float score = reduced * scale;
                if (bias_d) {
                  const char *bias_value =
                      reinterpret_cast<const char *>(bias_d) +
                      batch_index * nb_bias3 + h_q * nb_bias2 +
                      iq * nb_bias1 + ik * nb_bias0;
                  score += *reinterpret_cast<const float *>(bias_value);
                }
                if (::sycl::isinf(score) && score < 0.0f)
                  continue;

                const float next_max = ::sycl::fmax(running_max, score);
                const float previous_scale =
                    running_sum == 0.0f
                        ? 0.0f
                        : ::sycl::exp(running_max - next_max);
                const float current_scale = ::sycl::exp(score - next_max);
                running_sum = running_sum * previous_scale + current_scale;

                const char *v_row = reinterpret_cast<const char *>(v_raw) +
                                    batch_index * nb_v3 + h_kv * nb_v2 +
                                    ik * nb_v1;
                for (int slot = 0; slot < 8; ++slot) {
                  const int64_t d = lane + slot * 32;
                  if (d < head_dim) {
                    const float value =
                        attention_load_sycl(v_row, d, nb_v0, head_dim, v_type);
                    accumulator[slot] = accumulator[slot] * previous_scale +
                                        current_scale * value;
                  }
                }
                running_max = next_max;
              }

              float *partial =
                  partials_d + (group * n_splits + split) * (2 + head_dim);
              if (lane == 0) {
                partial[0] = running_max;
                partial[1] = running_sum;
              }
              for (int slot = 0; slot < 8; ++slot) {
                const int64_t d = lane + slot * 32;
                if (d < head_dim)
                  partial[2 + d] = accumulator[slot];
              }
            });
      });

      q_sycl->submit([&](::sycl::handler &handler) {
        handler.parallel_for<AttentionQuantizedDecodeReduceSYCLKernel>(
            ::sycl::nd_range<1>(
                ::sycl::range<1>(static_cast<size_t>(groups) * 32),
                ::sycl::range<1>(32)),
            [=](::sycl::nd_item<1> item) {
              const int lane = static_cast<int>(item.get_local_id(0));
              const int64_t group = static_cast<int64_t>(item.get_group(0));
              const int64_t iq = group % seq_len_q;
              const int64_t head_group = group / seq_len_q;
              const int64_t h_q = head_group % n_heads_q;
              const int64_t batch_index = head_group / n_heads_q;
              char *dst_row = reinterpret_cast<char *>(dst_raw) +
                              batch_index * nb_dst3 + h_q * nb_dst2 +
                              iq * nb_dst1;

              const float *base =
                  partials_d + group * n_splits * (2 + head_dim);
              float M = -3.402823466e+38F;
              float S = 0.0f;
              float v[8] = {};
              for (int64_t s = 0; s < n_splits; ++s) {
                const float *p = base + s * (2 + head_dim);
                const float m = p[0];
                if (m == -3.402823466e+38F)
                  continue;
                const float ns = p[1];
                const float newM = ::sycl::fmax(M, m);
                const float old_scale = ::sycl::exp(M - newM);
                const float s_scale = ::sycl::exp(m - newM);
                S = S * old_scale + ns * s_scale;
                for (int slot = 0; slot < 8; ++slot) {
                  const int64_t d = lane + slot * 32;
                  if (d < head_dim)
                    v[slot] = v[slot] * old_scale + p[2 + d] * s_scale;
                }
                M = newM;
              }
              const float inv_sum = S > 0.0f ? 1.0f / S : 0.0f;
              for (int slot = 0; slot < 8; ++slot) {
                const int64_t d = lane + slot * 32;
                if (d < head_dim) {
                  if (q_type == GGML_TYPE_F32) {
                    *reinterpret_cast<float *>(dst_row + d * nb_dst0) =
                        v[slot] * inv_sum;
                  } else {
                    *reinterpret_cast<::sycl::half *>(dst_row + d * nb_dst0) =
                        static_cast<::sycl::half>(v[slot] * inv_sum);
                  }
                }
              }
            });
      });
      return true;
    }

    if (!attn_w && !valid_length_d && quantized_cache &&
        head_dim <= 128) {
      constexpr int warps_per_group = 16;
      constexpr int key_tile = 32;
      constexpr int local_size = warps_per_group * 32;
      const int64_t query_tiles =
          (seq_len_q + warps_per_group - 1) / warps_per_group;
      const int64_t groups = batch * n_heads_q * query_tiles;
      q_sycl->submit([&](::sycl::handler &handler) {
        ::sycl::local_accessor<float, 1> shared_k(
            ::sycl::range<1>(static_cast<size_t>(key_tile * head_dim)),
            handler);
        ::sycl::local_accessor<float, 1> shared_v(
            ::sycl::range<1>(static_cast<size_t>(key_tile * head_dim)),
            handler);
        handler.parallel_for<AttentionTiledQuantizedPrefillSYCLKernel>(
            ::sycl::nd_range<1>(
                ::sycl::range<1>(static_cast<size_t>(groups) * local_size),
                ::sycl::range<1>(local_size)),
            [=](::sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
              const int local_id = static_cast<int>(item.get_local_id(0));
              const int lane = local_id & 31;
              const int warp = local_id >> 5;
              const int64_t group_index =
                  static_cast<int64_t>(item.get_group(0));
              const int64_t query_tile = group_index % query_tiles;
              const int64_t tmp = group_index / query_tiles;
              const int64_t h_q = tmp % n_heads_q;
              const int64_t batch_index = tmp / n_heads_q;
              const int64_t h_kv = h_q / group_size;
              const int64_t iq = query_tile * warps_per_group + warp;
              const bool active = iq < seq_len_q;
              const char *q_row =
                  active ? reinterpret_cast<const char *>(q_raw) +
                               batch_index * nb_q3 + h_q * nb_q2 + iq * nb_q1
                         : nullptr;
              char *dst_row = active ? reinterpret_cast<char *>(dst_raw) +
                                           batch_index * nb_dst3 +
                                           h_q * nb_dst2 + iq * nb_dst1
                                     : nullptr;
              float accumulator[4] = {};
              float running_max = -3.402823466e+38F;
              float running_sum = 0.0f;

              for (int64_t key_start = 0; key_start < seq_len_kv;
                   key_start += key_tile) {
                const int tile_elements = key_tile * static_cast<int>(head_dim);
                for (int linear = local_id; linear < tile_elements;
                     linear += local_size) {
                  const int key_offset = linear / head_dim;
                  const int dim = linear - key_offset * head_dim;
                  const int64_t ik = key_start + key_offset;
                  float key_value = 0.0f;
                  float value_value = 0.0f;
                  if (ik < seq_len_kv) {
                    const char *k_row = reinterpret_cast<const char *>(k_raw) +
                                        batch_index * nb_k3 + h_kv * nb_k2 +
                                        ik * nb_k1;
                    const char *v_row = reinterpret_cast<const char *>(v_raw) +
                                        batch_index * nb_v3 + h_kv * nb_v2 +
                                        ik * nb_v1;
                    key_value = attention_load_sycl(k_row, dim, nb_k0, head_dim,
                                                    k_type);
                    value_value = attention_load_sycl(v_row, dim, nb_v0,
                                                      head_dim, v_type);
                  }
                  shared_k[linear] = key_value;
                  shared_v[linear] = value_value;
                }
                item.barrier(::sycl::access::fence_space::local_space);

                if (active) {
                  const int valid_keys = ::sycl::min(
                      key_tile, static_cast<int>(seq_len_kv - key_start));
                  float score = -3.402823466e+38F;
                  if (lane < valid_keys) {
                    float dot = 0.0f;
                    for (int64_t d = 0; d < head_dim; ++d) {
                      dot += attention_load_sycl(q_row, d, nb_q0, head_dim,
                                                 q_type) *
                             shared_k[lane * head_dim + d];
                    }
                    score = dot * scale;
                    if (bias_d) {
                      const char *bias_value =
                          reinterpret_cast<const char *>(bias_d) +
                          batch_index * nb_bias3 + h_q * nb_bias2 +
                          iq * nb_bias1 + (key_start + lane) * nb_bias0;
                      score += *reinterpret_cast<const float *>(bias_value);
                    }
                  }
                  const auto subgroup = item.get_sub_group();
                  const float tile_max = ::sycl::reduce_over_group(
                      subgroup, score, ::sycl::maximum<float>());
                  const float next_max = ::sycl::fmax(running_max, tile_max);
                  const float previous_scale =
                      running_sum == 0.0f ? 0.0f
                                          : ::sycl::exp(running_max - next_max);
                  const float weight =
                      lane < valid_keys &&
                              !(::sycl::isinf(score) && score < 0.0f)
                          ? ::sycl::exp(score - next_max)
                          : 0.0f;
                  const float tile_sum = ::sycl::reduce_over_group(
                      subgroup, weight, ::sycl::plus<float>());
                  for (int slot = 0; slot < 4; ++slot) {
                    const int64_t d = lane + slot * 32;
                    // select_from_group is a sub-group collective and must be
                    // reached by every lane 鈥?keep it outside the d guard so
                    // head_dim values that are not multiples of 32 stay valid.
                    float tile_value = 0.0f;
                    for (int key_offset = 0; key_offset < valid_keys;
                         ++key_offset) {
                      const float key_weight = ::sycl::select_from_group(
                          subgroup, weight,
                          static_cast<uint32_t>(key_offset));
                      if (d < head_dim) {
                        tile_value +=
                            key_weight * shared_v[key_offset * head_dim + d];
                      }
                    }
                    if (d < head_dim) {
                      accumulator[slot] =
                          accumulator[slot] * previous_scale + tile_value;
                    }
                  }
                  running_sum = running_sum * previous_scale + tile_sum;
                  running_max = next_max;
                }
                item.barrier(::sycl::access::fence_space::local_space);
              }

              if (active) {
                const float inv_sum =
                    running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
                for (int slot = 0; slot < 4; ++slot) {
                  const int64_t d = lane + slot * 32;
                  if (d < head_dim) {
                    if (q_type == GGML_TYPE_F32) {
                      *reinterpret_cast<float *>(dst_row + d * nb_dst0) =
                          accumulator[slot] * inv_sum;
                    } else {
                      *reinterpret_cast<::sycl::half *>(dst_row + d * nb_dst0) =
                          static_cast<::sycl::half>(accumulator[slot] *
                                                    inv_sum);
                    }
                  }
                }
              }
            });
      });
      return true;
    }

    if (!attn_w && (!float_gemm_path || valid_length_d) && head_dim <= 256) {
      const int64_t total_queries = batch * n_heads_q * seq_len_q;
      q_sycl->submit([&](::sycl::handler &handler) {
        ::sycl::local_accessor<float, 1> scratch(::sycl::range<1>(32), handler);
        handler.parallel_for<AttentionStreamingF32SYCLKernel>(
            ::sycl::nd_range<1>(
                ::sycl::range<1>(static_cast<size_t>(total_queries) * 32),
                ::sycl::range<1>(32)),
            [=](::sycl::nd_item<1> item) {
              const int lane = static_cast<int>(item.get_local_id(0));
              const int64_t row = static_cast<int64_t>(item.get_group(0));
              const int64_t iq = row % seq_len_q;
              const int64_t tmp = row / seq_len_q;
              const int64_t h_q = tmp % n_heads_q;
              const int64_t batch_index = tmp / n_heads_q;
              const int64_t h_kv = h_q / group_size;

              const char *q_row = reinterpret_cast<const char *>(q_raw) +
                                  batch_index * nb_q3 + h_q * nb_q2 +
                                  iq * nb_q1;
              char *dst_row = reinterpret_cast<char *>(dst_raw) +
                              batch_index * nb_dst3 + h_q * nb_dst2 +
                              iq * nb_dst1;
              float accumulator[8] = {};
              float running_max = -3.402823466e+38F;
              float running_sum = 0.0f;

              const int64_t active_kv =
                  valid_length_d
                      ? ::sycl::min(seq_len_kv,
                                    static_cast<int64_t>(*valid_length_d))
                      : seq_len_kv;
              for (int64_t ik = 0; ik < active_kv; ++ik) {
                const char *k_row = reinterpret_cast<const char *>(k_raw) +
                                    batch_index * nb_k3 + h_kv * nb_k2 +
                                    ik * nb_k1;
                float dot = 0.0f;
                for (int64_t d = lane; d < head_dim; d += 32) {
                  dot +=
                      attention_load_sycl(q_row, d, nb_q0, head_dim, q_type) *
                      attention_load_sycl(k_row, d, nb_k0, head_dim, k_type);
                }
                scratch[lane] = dot;
                item.barrier(::sycl::access::fence_space::local_space);
                for (int offset = 16; offset > 0; offset >>= 1) {
                  if (lane < offset)
                    scratch[lane] += scratch[lane + offset];
                  item.barrier(::sycl::access::fence_space::local_space);
                }
                if (lane == 0) {
                  float score = scratch[0] * scale;
                  if (bias_d) {
                    const char *bias_value =
                        reinterpret_cast<const char *>(bias_d) +
                        batch_index * nb_bias3 + h_q * nb_bias2 +
                        iq * nb_bias1 + ik * nb_bias0;
                    score += *reinterpret_cast<const float *>(bias_value);
                  }
                  scratch[0] = score;
                }
                item.barrier(::sycl::access::fence_space::local_space);
                const float score = scratch[0];
                if (::sycl::isinf(score) && score < 0.0f)
                  continue;

                const float next_max = ::sycl::fmax(running_max, score);
                const float previous_scale =
                    running_sum == 0.0f ? 0.0f
                                        : ::sycl::exp(running_max - next_max);
                const float current_scale = ::sycl::exp(score - next_max);
                running_sum = running_sum * previous_scale + current_scale;

                const char *v_row = reinterpret_cast<const char *>(v_raw) +
                                    batch_index * nb_v3 + h_kv * nb_v2 +
                                    ik * nb_v1;
                for (int slot = 0; slot < 8; ++slot) {
                  const int64_t d = lane + slot * 32;
                  if (d < head_dim) {
                    const float value =
                        attention_load_sycl(v_row, d, nb_v0, head_dim, v_type);
                    accumulator[slot] = accumulator[slot] * previous_scale +
                                        current_scale * value;
                  }
                }
                running_max = next_max;
              }

              const float inv_sum =
                  running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
              for (int slot = 0; slot < 8; ++slot) {
                const int64_t d = lane + slot * 32;
                if (d < head_dim) {
                  if (q_type == GGML_TYPE_F32) {
                    *reinterpret_cast<float *>(dst_row + d * nb_dst0) =
                        accumulator[slot] * inv_sum;
                  } else {
                    *reinterpret_cast<::sycl::half *>(dst_row + d * nb_dst0) =
                        static_cast<::sycl::half>(accumulator[slot] * inv_sum);
                  }
                }
              }
            });
      });
      return true;
    }

    // The MKL GEMM path below reads raw F32 rows and always attends over the
    // whole KV. Mixed/quantized types or a valid_length restriction must never
    // reach it (the contract rejects them; keep an honest failure regardless).
    if (!float_gemm_path || valid_length_d)
      return false;

    size_t scores_size = batch * n_heads_q * seq_len_q * seq_len_kv;
    size_t ptrs_count = batch * n_heads_q;
    const bool strided_mha =
        n_heads_q == n_heads_kv &&
        nb_q3 == static_cast<size_t>(n_heads_q) * nb_q2 &&
        nb_k3 == static_cast<size_t>(n_heads_kv) * nb_k2 &&
        nb_v3 == static_cast<size_t>(n_heads_kv) * nb_v2 &&
        nb_dst3 == static_cast<size_t>(n_heads_q) * nb_dst2;
    ops_sycl_pool_alloc<float> pooled_scores(backend);
    float *scores_base_ptr = nullptr;

    if (strided_mha) {
      if (!pooled_scores.alloc(scores_size))
        return false;
      scores_base_ptr = pooled_scores.get();
    } else {
      workspace.allocate(q_sycl, scores_size, ptrs_count);
      scores_base_ptr = workspace.ptr;
      for (int64_t b = 0; b < batch; ++b) {
        for (int64_t h_q = 0; h_q < n_heads_q; ++h_q) {
          int64_t h_kv = h_q / group_size;
          int64_t idx = b * n_heads_q + h_q;

          workspace.q_ptrs[idx] =
              (const float *)((const char *)q_d + b * nb_q3 + h_q * nb_q2);
          workspace.k_ptrs[idx] =
              (const float *)((const char *)k_d + b * nb_k3 + h_kv * nb_k2);
          workspace.v_ptrs[idx] =
              (const float *)((const char *)v_d + b * nb_v3 + h_kv * nb_v2);
          workspace.scores_ptrs[idx] =
              workspace.ptr + idx * seq_len_q * seq_len_kv;
          workspace.dst_ptrs[idx] =
              (float *)((char *)dst_d + b * nb_dst3 + h_q * nb_dst2);
        }
      }
    }

    // 1. Compute dot products: scores = scale * K^T @ Q using pointer-based
    // gemm_batch
    oneapi::mkl::transpose transa1 = oneapi::mkl::transpose::trans;
    oneapi::mkl::transpose transb1 = oneapi::mkl::transpose::nontrans;
    int64_t m1 = seq_len_kv;
    int64_t n1 = seq_len_q;
    int64_t k1 = head_dim;
    int64_t lda1 = nb_k1 / 4;
    int64_t ldb1 = nb_q1 / 4;
    int64_t ldc1 = seq_len_kv;
    float alpha1 = scale;
    float beta1 = 0.0f;
    int64_t gsize1 = ptrs_count;

    if (strided_mha) {
      oneapi::mkl::blas::column_major::gemm_batch(
          *q_sycl, transa1, transb1, m1, n1, k1, alpha1, k_d, lda1,
          static_cast<int64_t>(nb_k2 / sizeof(float)), q_d, ldb1,
          static_cast<int64_t>(nb_q2 / sizeof(float)), beta1, scores_base_ptr,
          ldc1, seq_len_q * seq_len_kv, gsize1);
    } else {
      oneapi::mkl::blas::column_major::gemm_batch(
          *q_sycl, &transa1, &transb1, &m1, &n1, &k1, &alpha1, workspace.k_ptrs,
          &lda1, workspace.q_ptrs, &ldb1, &beta1, workspace.scores_ptrs, &ldc1,
          1, &gsize1);
    }

    // 2. Compute Softmax and Add Bias on SYCL Device
    int64_t total_queries = batch * n_heads_q * seq_len_q;
    constexpr int block_size = 256;
    q_sycl->submit([&](::sycl::handler &cgh) {
      ::sycl::local_accessor<float, 1> sdata(::sycl::range<1>(block_size), cgh);

      cgh.parallel_for<AttentionSoftmaxBiasSYCLKernel>(
          ::sycl::nd_range<1>(::sycl::range<1>(total_queries * block_size),
                              ::sycl::range<1>(block_size)),
          [=](::sycl::nd_item<1> item) {
            int64_t b_h_iq = item.get_group(0);
            int tid = item.get_local_id(0);

            int64_t iq = b_h_iq % seq_len_q;
            int64_t tmp = b_h_iq / seq_len_q;
            int64_t h_q = tmp % n_heads_q;
            int64_t b = tmp / n_heads_q;

            float *score_row = scores_base_ptr + b_h_iq * seq_len_kv;
            const char *bias_row = bias_d
                                       ? ((const char *)bias_d + b * nb_bias3 +
                                          h_q * nb_bias2 + iq * nb_bias1)
                                       : nullptr;
            char *w_row =
                attn_w_d
                    ? ((char *)attn_w_d + b * nb_w3 + h_q * nb_w2 + iq * nb_w1)
                    : nullptr;

            // 1. Add optional bias & Find max_score
            float local_max = -1e20f;
            for (int64_t ik = tid; ik < seq_len_kv; ik += block_size) {
              float s = score_row[ik];
              if (bias_row) {
                const float *b_ptr = (const float *)(bias_row + ik * nb_bias0);
                s += *b_ptr;
                score_row[ik] = s;
              }
              if (s > local_max)
                local_max = s;
            }

            sdata[tid] = local_max;
            item.barrier(::sycl::access::fence_space::local_space);

            for (unsigned int s = block_size / 2; s > 0; s >>= 1) {
              if (tid < s) {
                sdata[tid] =
                    sdata[tid] > sdata[tid + s] ? sdata[tid] : sdata[tid + s];
              }
              item.barrier(::sycl::access::fence_space::local_space);
            }
            float max_score = sdata[0];

            // 2. Compute sum of exponentials
            float local_sum = 0.0f;
            for (int64_t ik = tid; ik < seq_len_kv; ik += block_size) {
              float val = ::sycl::exp(score_row[ik] - max_score);
              score_row[ik] = val;
              local_sum += val;
            }

            sdata[tid] = local_sum;
            item.barrier(::sycl::access::fence_space::local_space);

            for (unsigned int s = block_size / 2; s > 0; s >>= 1) {
              if (tid < s) {
                sdata[tid] += sdata[tid + s];
              }
              item.barrier(::sycl::access::fence_space::local_space);
            }
            float sum_exp = sdata[0];
            float inv_sum = 1.0f / (sum_exp + 1e-9f);

            // 3. Normalize & Write to attn_w if needed
            for (int64_t ik = tid; ik < seq_len_kv; ik += block_size) {
              float soft_val = score_row[ik] * inv_sum;
              score_row[ik] = soft_val;

              if (w_row) {
                float *w_ptr = (float *)(w_row + ik * nb_w0);
                *w_ptr = soft_val;
              }
            }
          });
    });

    // 3. Compute weighted sum: dst = V @ scores using pointer-based gemm_batch
    oneapi::mkl::transpose transa2 = oneapi::mkl::transpose::nontrans;
    oneapi::mkl::transpose transb2 = oneapi::mkl::transpose::nontrans;
    int64_t m2 = head_dim;
    int64_t n2 = seq_len_q;
    int64_t k2 = seq_len_kv;
    int64_t lda2 = nb_v1 / 4;
    int64_t ldb2 = seq_len_kv;
    int64_t ldc2 = nb_dst1 / 4;
    float alpha2 = 1.0f;
    float beta2 = 0.0f;
    int64_t gsize2 = ptrs_count;

    if (strided_mha) {
      oneapi::mkl::blas::column_major::gemm_batch(
          *q_sycl, transa2, transb2, m2, n2, k2, alpha2, v_d, lda2,
          static_cast<int64_t>(nb_v2 / sizeof(float)), scores_base_ptr, ldb2,
          seq_len_q * seq_len_kv, beta2, dst_d, ldc2,
          static_cast<int64_t>(nb_dst2 / sizeof(float)), gsize2);
    } else {
      oneapi::mkl::blas::column_major::gemm_batch(
          *q_sycl, &transa2, &transb2, &m2, &n2, &k2, &alpha2, workspace.v_ptrs,
          &lda2, (const float **)workspace.scores_ptrs, &ldb2, &beta2,
          workspace.dst_ptrs, &ldc2, 1, &gsize2);
      q_sycl->wait_and_throw();
    }
    return true;
  } catch (const std::exception &e) {
    fprintf(stderr, "SYCL Fused Attention Exception: %s\n", e.what());
    return false;
  } catch (...) {
    fprintf(stderr, "SYCL Fused Attention Exception: Unknown\n");
    return false;
  }
}

bool ggml_sycl_op_attention_entry(ggml_backend_t backend,
                                  struct ggml_tensor *node) {
  return ggml_sycl_op_attention(backend, node);
}

} // namespace sycl
} // namespace ggml_ops_ext
