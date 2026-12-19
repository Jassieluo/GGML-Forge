#include "ggml-common.h"
#include "ops_cuda_common.cuh"

namespace ggml_ops_ext::cuda {

template <typename T>
__device__ float cache_source_value(const char *row, int index, size_t stride) {
  return static_cast<float>(*reinterpret_cast<const T *>(row + index * stride));
}

template <typename Source, typename Destination>
__global__ void
kv_cache_copy_kernel(void *cache, const void *values, const int32_t *position,
                     bool pos_batched,
                     int64_t width, int64_t value_length, int64_t heads,
                     int64_t rows, int64_t capacity, size_t cache_nb1,
                     size_t cache_nb2, size_t cache_nb3, size_t value_nb0,
                     size_t value_nb1, size_t value_nb2, size_t value_nb3) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows * width)
    return;
  const int64_t channel = index % width;
  int64_t row = index / width;
  const int64_t token = row % value_length;
  row /= value_length;
  const int64_t head = row % heads;
  const int64_t batch = row / heads;
  const int32_t target =
      position[pos_batched ? batch : 0] + static_cast<int32_t>(token);
  if (target < 0 || target >= capacity)
    return;
  const char *source = static_cast<const char *>(values) + batch * value_nb3 +
                       head * value_nb2 + token * value_nb1 +
                       channel * value_nb0;
  char *destination = static_cast<char *>(cache) + batch * cache_nb3 +
                      head * cache_nb2 + target * cache_nb1;
  reinterpret_cast<Destination *>(destination)[channel] =
      static_cast<Destination>(*reinterpret_cast<const Source *>(source));
}

template <typename Source, ggml_type CacheType>
__global__ void
kv_cache_update_kernel(void *cache, const void *values, const int32_t *position,
                       bool pos_batched,
                       int64_t width, int64_t value_length, int64_t heads,
                       int64_t batches, int64_t capacity, size_t cache_nb1,
                       size_t cache_nb2, size_t cache_nb3, size_t value_nb0,
                       size_t value_nb1, size_t value_nb2, size_t value_nb3) {
  const int block_in_row = blockIdx.x % (width / 32);
  int64_t row = blockIdx.x / (width / 32);
  const int64_t token = row % value_length;
  row /= value_length;
  const int64_t head = row % heads;
  const int64_t batch = row / heads;
  if (batch >= batches)
    return;
  const int32_t target =
      position[pos_batched ? batch : 0] + static_cast<int32_t>(token);
  if (target < 0 || target >= capacity)
    return;

  const char *source = static_cast<const char *>(values) + batch * value_nb3 +
                       head * value_nb2 + token * value_nb1 +
                       block_in_row * 32 * value_nb0;
  char *destination = static_cast<char *>(cache) + batch * cache_nb3 +
                      head * cache_nb2 + target * cache_nb1;
  const int lane = threadIdx.x;
  const float value = cache_source_value<Source>(source, lane, value_nb0);

  // Track the SIGNED extreme alongside its magnitude: the ggml Q4_0 reference
  // uses d = max / -8 so the extreme value maps exactly to code -8.
  float amax = fabsf(value);
  float smax = value;
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_amax = __shfl_down_sync(0xffffffff, amax, offset);
    const float other_smax = __shfl_down_sync(0xffffffff, smax, offset);
    if (other_amax > amax) {
      amax = other_amax;
      smax = other_smax;
    }
  }
  amax = __shfl_sync(0xffffffff, amax, 0);
  smax = __shfl_sync(0xffffffff, smax, 0);
  if constexpr (CacheType == GGML_TYPE_Q8_0) {
    auto *output = reinterpret_cast<block_q8_0 *>(destination) + block_in_row;
    const float d = amax / 127.0f;
    if (lane == 0)
      output->d = __float2half(d);
    output->qs[lane] =
        static_cast<int8_t>(lrintf(d == 0.0f ? 0.0f : value / d));
  } else {
    auto *output = reinterpret_cast<block_q4_0 *>(destination) + block_in_row;
    const float d = smax / -8.0f;
    if (lane == 0)
      output->d = __float2half(d);
    const float scaled = d == 0.0f ? 0.0f : value / d;
    const int quant = max(0, min(15, static_cast<int>(scaled + 8.5f)));
    const int paired_quant = __shfl_sync(0xffffffff, quant, lane ^ 16);
    if (lane < 16) {
      output->qs[lane] = static_cast<uint8_t>(quant | (paired_quant << 4));
    }
  }
}

__global__ void kv_cache_update_result(int32_t *result, const int32_t *position,
                                       int64_t pos_count, int32_t count) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < pos_count; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    result[i] = position[i] + count;
  }
}

template <typename Source, typename Destination>
__global__ void kv_cache_copy_kv_and_result_kernel(
    void *cache_k, const void *values_k, void *cache_v, const void *values_v,
    const int32_t *position, int64_t pos_count, bool pos_batched,
    int32_t *result, int64_t width,
    int64_t value_length, int64_t heads, int64_t rows, int64_t capacity,
    size_t k_cache_nb1, size_t k_cache_nb2, size_t k_cache_nb3,
    size_t v_cache_nb1, size_t v_cache_nb2, size_t v_cache_nb3,
    size_t k_val_nb0, size_t k_val_nb1, size_t k_val_nb2, size_t k_val_nb3,
    size_t v_val_nb0, size_t v_val_nb1, size_t v_val_nb2, size_t v_val_nb3) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < pos_count) {
    result[index] = position[index] + static_cast<int32_t>(value_length);
  }
  const int64_t per_tensor = rows * width;
  if (index >= 2 * per_tensor) {
    return;
  }
  const bool is_v = index >= per_tensor;
  const int64_t local_index = is_v ? (index - per_tensor) : index;
  const int64_t channel = local_index % width;
  int64_t row = local_index / width;
  const int64_t token = row % value_length;
  row /= value_length;
  const int64_t head = row % heads;
  const int64_t batch = row / heads;
  const int32_t target =
      position[pos_batched ? batch : 0] + static_cast<int32_t>(token);
  if (target < 0 || target >= capacity) {
    return;
  }
  if (!is_v) {
    const char *src = static_cast<const char *>(values_k) + batch * k_val_nb3 +
                      head * k_val_nb2 + token * k_val_nb1 + channel * k_val_nb0;
    char *dst = static_cast<char *>(cache_k) + batch * k_cache_nb3 +
                head * k_cache_nb2 + target * k_cache_nb1;
    reinterpret_cast<Destination *>(dst)[channel] =
        static_cast<Destination>(*reinterpret_cast<const Source *>(src));
  } else {
    const char *src = static_cast<const char *>(values_v) + batch * v_val_nb3 +
                      head * v_val_nb2 + token * v_val_nb1 + channel * v_val_nb0;
    char *dst = static_cast<char *>(cache_v) + batch * v_cache_nb3 +
                head * v_cache_nb2 + target * v_cache_nb1;
    reinterpret_cast<Destination *>(dst)[channel] =
        static_cast<Destination>(*reinterpret_cast<const Source *>(src));
  }
}

template <typename Source, typename Destination>
static bool launch_fused_kv_copy(cudaStream_t stream,
                                 const ops_kv_cache_update_params &params,
                                 ggml_tensor *node) {
  const ggml_tensor *nk = params.new_k;
  const ggml_tensor *nv = params.new_v;
  const ggml_tensor *ck = params.cache_k;
  const ggml_tensor *cv = params.cache_v;
  const int64_t rows = nk->ne[3] * nk->ne[2] * nk->ne[1];
  const int64_t pos_count = ggml_nelements(params.position);
  const bool pos_batched = pos_count > 1;
  const int64_t total = std::max(2 * rows * nk->ne[0], pos_count);
  constexpr int threads = 256;
  const unsigned blocks =
      total > 0 ? static_cast<unsigned>((total + threads - 1) / threads) : 1u;
  kv_cache_copy_kv_and_result_kernel<Source, Destination>
      <<<blocks, threads, 0, stream>>>(
          ck->data, nk->data, cv->data, nv->data,
          static_cast<const int32_t *>(params.position->data), pos_count,
          pos_batched, static_cast<int32_t *>(node->data), nk->ne[0], nk->ne[1],
          nk->ne[2], rows, ck->ne[1], ck->nb[1], ck->nb[2], ck->nb[3],
          cv->nb[1], cv->nb[2], cv->nb[3], nk->nb[0], nk->nb[1], nk->nb[2],
          nk->nb[3], nv->nb[0], nv->nb[1], nv->nb[2], nv->nb[3]);
  return cudaGetLastError() == cudaSuccess;
}

template <typename Source>
static bool launch_cache_update(cudaStream_t stream, ggml_tensor *cache,
                                const ggml_tensor *values,
                                const ggml_tensor *position) {
  const int64_t rows = values->ne[3] * values->ne[2] * values->ne[1];
  const bool pos_batched = ggml_nelements(position) > 1;
#define LAUNCH_COPY(TYPE)                                                      \
  do {                                                                         \
    constexpr int threads = 256;                                               \
    const int64_t elements = rows * values->ne[0];                             \
    const unsigned blocks =                                                    \
        static_cast<unsigned>((elements + threads - 1) / threads);             \
    kv_cache_copy_kernel<Source, TYPE><<<blocks, threads, 0, stream>>>(        \
        cache->data, values->data,                                             \
        static_cast<const int32_t *>(position->data), pos_batched,             \
        values->ne[0], values->ne[1], values->ne[2], rows, cache->ne[1],       \
        cache->nb[1], cache->nb[2], cache->nb[3], values->nb[0],               \
        values->nb[1], values->nb[2], values->nb[3]);                          \
  } while (false)
  if (cache->type == GGML_TYPE_F32) {
    LAUNCH_COPY(float);
    return cudaGetLastError() == cudaSuccess;
  }
  if (cache->type == GGML_TYPE_F16) {
    LAUNCH_COPY(half);
    return cudaGetLastError() == cudaSuccess;
  }
#undef LAUNCH_COPY
  const int64_t blocks = rows * (values->ne[0] / 32);
#define LAUNCH_CACHE(TYPE)                                                     \
  kv_cache_update_kernel<Source, TYPE><<<blocks, 32, 0, stream>>>(             \
      cache->data, values->data, static_cast<const int32_t *>(position->data), \
      pos_batched, values->ne[0], values->ne[1], values->ne[2], values->ne[3], \
      cache->ne[1], cache->nb[1], cache->nb[2], cache->nb[3], values->nb[0],   \
      values->nb[1], values->nb[2], values->nb[3])
  switch (cache->type) {
  case GGML_TYPE_Q8_0:
    LAUNCH_CACHE(GGML_TYPE_Q8_0);
    break;
  case GGML_TYPE_Q4_0:
    LAUNCH_CACHE(GGML_TYPE_Q4_0);
    break;
  default:
    return false;
  }
#undef LAUNCH_CACHE
  return cudaGetLastError() == cudaSuccess;
}

bool ggml_cuda_op_kv_cache_update_entry(ggml_backend_t backend,
                                        ggml_tensor *node) {
  ops_kv_cache_update_params params;
  if (!ops_extract_kv_cache_update_params(node, params))
    return false;
  const int device = ggml_ops_ext_bridge_cuda_get_device(backend);
  cudaStream_t stream =
      static_cast<cudaStream_t>(ggml_ops_ext_bridge_cuda_get_stream(backend));
  CUDA_CHECK(cudaSetDevice(device));
  if (params.cache_k->type == params.cache_v->type &&
      (params.cache_k->type == GGML_TYPE_F16 ||
       params.cache_k->type == GGML_TYPE_F32) &&
      params.new_k->type == params.new_v->type &&
      (params.new_k->type == GGML_TYPE_F16 ||
       params.new_k->type == GGML_TYPE_F32) &&
      params.cache_k->ne[1] == params.cache_v->ne[1] &&
      params.new_k->ne[0] == params.new_v->ne[0] &&
      params.new_k->ne[1] == params.new_v->ne[1] &&
      params.new_k->ne[2] == params.new_v->ne[2] &&
      params.new_k->ne[3] == params.new_v->ne[3]) {
    const bool ok =
        params.new_k->type == GGML_TYPE_F32
            ? (params.cache_k->type == GGML_TYPE_F16
                   ? launch_fused_kv_copy<float, half>(stream, params, node)
                   : launch_fused_kv_copy<float, float>(stream, params, node))
            : (params.cache_k->type == GGML_TYPE_F16
                   ? launch_fused_kv_copy<half, half>(stream, params, node)
                   : launch_fused_kv_copy<half, float>(stream, params, node));
    return ok;
  }
  const bool k_ok =
      params.new_k->type == GGML_TYPE_F32
          ? launch_cache_update<float>(stream, params.cache_k, params.new_k,
                                       params.position)
          : launch_cache_update<half>(stream, params.cache_k, params.new_k,
                                      params.position);
  const bool v_ok =
      params.new_v->type == GGML_TYPE_F32
          ? launch_cache_update<float>(stream, params.cache_v, params.new_v,
                                       params.position)
          : launch_cache_update<half>(stream, params.cache_v, params.new_v,
                                      params.position);
  if (!k_ok || !v_ok)
    return false;
  const int64_t pos_count = ggml_nelements(params.position);
  const unsigned res_blocks =
      static_cast<unsigned>((pos_count + 255) / 256);
  kv_cache_update_result<<<res_blocks, 256, 0, stream>>>(
      static_cast<int32_t *>(node->data),
      static_cast<const int32_t *>(params.position->data), pos_count,
      static_cast<int32_t>(params.new_k->ne[1]));
  CUDA_CHECK(cudaGetLastError());
  return true;
}

} // namespace ggml_ops_ext::cuda
