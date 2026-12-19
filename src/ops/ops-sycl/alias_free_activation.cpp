#include "ggml.h"
#include "ops/ops.h"
#include "ops_sycl.h"
#include <sycl/sycl.hpp>

namespace ggml_ops_ext {
namespace sycl {

template <typename T>
inline float load_float(const void *data, int type, int64_t index) {
  return type == GGML_TYPE_F32
             ? static_cast<const float *>(data)[index]
             : static_cast<float>(
                   static_cast<const ::sycl::half *>(data)[index]);
}

template <typename T> class AliasFreeActivationKernel;

template <typename T>
static void
launch_alias_free_activation(::sycl::queue *q, const ggml_tensor *x,
                             const ggml_tensor *up, const ggml_tensor *down,
                             const ggml_tensor *alpha, const ggml_tensor *beta,
                             ggml_tensor *dst) {
  // Work-group size is 128; a tile of 123 outputs needs
  // 2 * 123 + 12 - 2 = 256 local samples = exactly 128 pairs, so every work
  // item computes exactly one pair with no second (mostly idle) loop round.
  constexpr int64_t tile = 123;
  constexpr int64_t group_size = 128;
  constexpr int64_t kernel = 12;
  constexpr int64_t padding = 5;
  constexpr int64_t local_samples = 2 * tile + kernel - 2;
  constexpr int64_t local_pairs = local_samples / 2;
  const int64_t length = x->ne[0];
  const int64_t channels = x->ne[1];
  const int64_t batch2 = x->ne[2];
  const int64_t batch = batch2 * x->ne[3];
  const int64_t tiles = (length + tile - 1) / tile;
  const int64_t groups = batch * channels * tiles;
  const int up_type = up->type;
  const int down_type = down->type;
  const int alpha_type = alpha->type;
  const int beta_type = beta->type;
  const void *x_data = x->data;
  const void *up_data = up->data;
  const void *down_data = down->data;
  const void *alpha_data = alpha->data;
  const void *beta_data = beta->data;
  void *dst_data = dst->data;
  const size_t x_nb0 = x->nb[0];
  const size_t x_nb1 = x->nb[1];
  const size_t x_nb2 = x->nb[2];
  const size_t x_nb3 = x->nb[3];
  const size_t up_nb0 = up->nb[0];
  const size_t up_nb2 = up->nb[2];
  const size_t down_nb0 = down->nb[0];
  const size_t down_nb2 = down->nb[2];
  const size_t dst_nb0 = dst->nb[0];
  const size_t dst_nb1 = dst->nb[1];
  const size_t dst_nb2 = dst->nb[2];
  const size_t dst_nb3 = dst->nb[3];

  q->submit([&](::sycl::handler &cgh) {
    ::sycl::local_accessor<float, 1> activated(::sycl::range<1>(local_samples),
                                               cgh);
    ::sycl::local_accessor<float, 1> filters(::sycl::range<1>(2 * kernel),
                                             cgh);
    cgh.parallel_for<AliasFreeActivationKernel<T>>(
        ::sycl::nd_range<1>(groups * group_size, group_size),
        [=](::sycl::nd_item<1> item) {
          // 32-bit group arithmetic: 64-bit division is software-emulated on
          // the SYCL device and was a significant part of the kernel cost.
          const int lane = static_cast<int>(item.get_local_id(0));
          const int group_id = static_cast<int>(item.get_group(0));
          const int tiles_i = static_cast<int>(tiles);
          const int channels_i = static_cast<int>(channels);
          const int batch2_i = static_cast<int>(batch2);
          const int tile_id = group_id % tiles_i;
          const int channel_batch = group_id / tiles_i;
          const int channel = channel_batch % channels_i;
          const int batch_index = channel_batch / channels_i;
          const int i2 = batch_index % batch2_i;
          const int i3 = batch_index / batch2_i;
          const int64_t output_start = tile_id * tile;
          const int64_t upsample_start = 2 * output_start - padding;
          const int64_t max_upsample = 2 * length - 1;

          // Stage the per-channel up/down filter taps once per work group.
          // Previously every work item re-read them from global memory for
          // each local sample (thousands of redundant loads per group).
          if (lane < kernel) {
            const int64_t up_channel_stride =
                static_cast<int64_t>(up_nb2 / up_nb0);
            const int64_t down_channel_stride =
                static_cast<int64_t>(down_nb2 / down_nb0);
            filters[lane] = load_float<T>(
                up_data, up_type, channel * up_channel_stride + lane);
            filters[kernel + lane] = load_float<T>(
                down_data, down_type, channel * down_channel_stride + lane);
          }
          item.barrier(::sycl::access::fence_space::local_space);

          const float a = load_float<T>(alpha_data, alpha_type, channel);
          const float b = load_float<T>(beta_data, beta_type, channel);
          const int64_t x_base = i3 * x_nb3 + i2 * x_nb2 + channel * x_nb1;
          const char *x_ptr = reinterpret_cast<const char *>(x_data) + x_base;

          // Polyphase form of the 12-tap x2 upsample: for an upsampled
          // position u only the taps with ku == (u + padding) & 1 are used,
          // i.e. 6 taps (ku = p + 2j) on the input index base - j.  Two
          // adjacent upsampled positions share their input window (7 values
          // instead of 12 loads), so one work item produces a pair.
          for (int pair = lane; pair < local_pairs; pair += group_size) {
            const int64_t raw_u0 = upsample_start + 2 * static_cast<int64_t>(pair);
            const int64_t raw_u1 = raw_u0 + 1;
            const int64_t u0 = raw_u0 < 0 ? 0
                : (raw_u0 > max_upsample ? max_upsample : raw_u0);
            const int64_t u1 = raw_u1 < 0 ? 0
                : (raw_u1 > max_upsample ? max_upsample : raw_u1);
            const int p0 = static_cast<int>((u0 + padding) & 1);
            const int64_t base0 = (u0 + padding - p0) >> 1;
            const int p1 = static_cast<int>((u1 + padding) & 1);
            const int64_t base1 = (u1 + padding - p1) >> 1;

            float xv[7];
#pragma unroll
            for (int k = 0; k < 7; ++k) {
              int64_t input_index = base0 + 1 - k;
              input_index = input_index < 0
                  ? 0
                  : (input_index >= length ? length - 1 : input_index);
              xv[k] = static_cast<float>(*reinterpret_cast<const T *>(
                  x_ptr + input_index * x_nb0));
            }

            float value0 = 0.0f;
            float value1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 6; ++j) {
              value0 += xv[j + 1] * filters[p0 + 2 * j];
            }
            if (base1 == base0 + 1) {
#pragma unroll
              for (int j = 0; j < 6; ++j) {
                value1 += xv[j] * filters[p1 + 2 * j];
              }
            } else {
#pragma unroll
              for (int j = 0; j < 6; ++j) {
                value1 += xv[j + 1] * filters[p1 + 2 * j];
              }
            }
            value0 *= 2.0f;
            value1 *= 2.0f;
            const float sine0 = ::sycl::sin(value0 * a);
            const float sine1 = ::sycl::sin(value1 * a);
            // Same near-zero beta convention as the snake kernels: identity.
            if (::sycl::fabs(b) >= 1e-9f) {
              value0 += sine0 * sine0 / (b + 1e-9f);
              value1 += sine1 * sine1 / (b + 1e-9f);
            }
            // Split even/odd samples into two contiguous planes so that the
            // downsample reads below are stride-1 (no 2-way bank conflicts).
            activated[pair] = value0;
            activated[local_pairs + pair] = value1;
          }
          item.barrier(::sycl::access::fence_space::local_space);

          const int64_t output_index = output_start + lane;
          if (lane < tile && output_index < length) {
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 6; ++j) {
              sum += activated[lane + j] * filters[kernel + 2 * j];
              sum += activated[local_pairs + lane + j] * filters[kernel + 2 * j + 1];
            }
            *reinterpret_cast<T *>(reinterpret_cast<char *>(dst_data) +
                                   i3 * dst_nb3 + i2 * dst_nb2 +
                                   channel * dst_nb1 + output_index * dst_nb0) =
                static_cast<T>(sum);
          }
        });
  });
}

bool ggml_sycl_op_alias_free_activation_entry(ggml_backend_t backend,
                                              ggml_tensor *node) {
  if (!node)
    return false;
  ops_request request;
  request.op_id = GGML_OP_OPS_VIRT_ALIAS_FREE_ACTIVATION;
  request.srcs = node->src;
  request.n_srcs = 5;
  request.output = node;
  if (!ops_validate_alias_free_activation(request))
    return false;
  ::sycl::queue *q =
      static_cast<::sycl::queue *>(ggml_ops_ext_bridge_sycl_get_queue(backend));
  if (!q)
    return false;
  if (node->type == GGML_TYPE_F32) {
    launch_alias_free_activation<float>(q, node->src[0], node->src[1],
                                        node->src[2], node->src[3],
                                        node->src[4], node);
  } else if (node->type == GGML_TYPE_F16) {
    launch_alias_free_activation<::sycl::half>(q, node->src[0], node->src[1],
                                               node->src[2], node->src[3],
                                               node->src[4], node);
  } else {
    return false;
  }
  return true;
}

} // namespace sycl
} // namespace ggml_ops_ext
