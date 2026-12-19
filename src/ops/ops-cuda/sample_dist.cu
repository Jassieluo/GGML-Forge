#include "ops_cuda_common.cuh"

#include <cstdint>
#include <cstring>

namespace ggml_ops_ext {
namespace cuda {

// Deterministic fused temperature-softmax + top-k/top-p sampling (batched).
//
// Mirrors src/ops/ops-cpu/sample.cpp bit-for-bit in structure: a full sort of
// (logit, index) pairs ordered by (logit desc, index asc), then a sequential
// single-threaded softmax/normalize/scan so float summation order matches the
// host reference exactly. Determinism and tie-breaking matter more than speed.
//
// Small vocabs (<= 4096) sort entirely in shared memory inside one block per
// batch item. Larger vocabs use a tiled global-memory bitonic sort with 2048-
// element shared-memory tiles followed by the same sequential selection kernel.
constexpr int64_t SAMPLE_DIST_MAX_SMEM_VOCAB = 4096;
constexpr int64_t SAMPLE_DIST_GLOBAL_TILE = 2048;

__device__ inline bool sample_comes_before(float value_a, int32_t index_a, float value_b,
                                           int32_t index_b) {
    return value_a > value_b || (value_a == value_b && index_a < index_b);
}

__device__ inline int32_t sample_select_sorted(float* vals, const int32_t* idxs, int64_t vocab,
                                               float raw_u, int32_t top_k, float top_p,
                                               float temperature) {
    const float u = fminf(fmaxf(raw_u, 0.0f), 0.999999f);
    const int64_t keep = top_k > 0 ? (top_k < vocab ? top_k : vocab) : vocab;
    const float max_logit = vals[0];

    float total = 0.0f;
    for (int64_t i = 0; i < keep; ++i) {
        const float p = expf((vals[i] - max_logit) / temperature);
        vals[i] = p;
        total += p;
    }
    for (int64_t i = 0; i < keep; ++i) {
        vals[i] /= total;
    }

    int64_t kept = keep;
    if (top_p < 1.0f) {
        float cumulative = 0.0f;
        for (int64_t i = 0; i < keep; ++i) {
            cumulative += vals[i];
            if (cumulative >= top_p) {
                kept = i + 1;
                break;
            }
        }
    }

    float kept_total = 0.0f;
    for (int64_t i = 0; i < kept; ++i) {
        kept_total += vals[i];
    }
    const float threshold = u * kept_total;

    float cumulative = 0.0f;
    int32_t selected = idxs[kept - 1];
    for (int64_t i = 0; i < kept; ++i) {
        cumulative += vals[i];
        if (cumulative > threshold) {
            selected = idxs[i];
            break;
        }
    }
    return selected;
}

template <int block_size>
__global__ void sample_dist_kernel(const float* logits, const float* uniform, int32_t* out,
                                   int vocab, int padded, int32_t top_k, float top_p,
                                   float temperature) {
    extern __shared__ char smem[];
    float* vals = reinterpret_cast<float*>(smem);
    int32_t* idxs = reinterpret_cast<int32_t*>(vals + padded);
    const int tid = threadIdx.x;
    const int batch_idx = blockIdx.x;
    const float* row_logits = logits + static_cast<int64_t>(batch_idx) * vocab;

    for (int i = tid; i < padded; i += block_size) {
        vals[i] = i < vocab ? row_logits[i] : -INFINITY;
        idxs[i] = i < vocab ? i : INT32_MAX;
    }
    __syncthreads();

    for (int k = 2; k <= padded; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < padded; i += block_size) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool ascending = (i & k) == 0;
                    const float vi = vals[i];
                    const int32_t ii = idxs[i];
                    const float vx = vals[ixj];
                    const int32_t ix = idxs[ixj];
                    const bool out_of_order = ascending
                                                  ? sample_comes_before(vx, ix, vi, ii)
                                                  : sample_comes_before(vi, ii, vx, ix);
                    if (out_of_order) {
                        vals[i] = vx;
                        idxs[i] = ix;
                        vals[ixj] = vi;
                        idxs[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        out[batch_idx] = sample_select_sorted(vals, idxs, vocab, uniform[batch_idx], top_k, top_p,
                                              temperature);
    }
}

template <int block_size, int tile_size>
__global__ void sample_dist_init_local_sort_kernel(const float* logits, float* g_vals,
                                                   int32_t* g_idxs, int64_t vocab,
                                                   int64_t padded) {
    __shared__ float s_vals[tile_size];
    __shared__ int32_t s_idxs[tile_size];
    const int tid = threadIdx.x;
    const int64_t tile_base = static_cast<int64_t>(blockIdx.x) * tile_size;
    const int64_t batch_idx = static_cast<int64_t>(blockIdx.y);
    const float* row_logits = logits + batch_idx * vocab;
    float* out_vals = g_vals + batch_idx * padded + tile_base;
    int32_t* out_idxs = g_idxs + batch_idx * padded + tile_base;

    for (int i = tid; i < tile_size; i += block_size) {
        const int64_t global_i = tile_base + i;
        s_vals[i] = global_i < vocab ? row_logits[global_i] : -INFINITY;
        s_idxs[i] = global_i < vocab ? static_cast<int32_t>(global_i) : INT32_MAX;
    }
    __syncthreads();

    for (int k = 2; k <= tile_size; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < tile_size; i += block_size) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int64_t global_i = tile_base + i;
                    const bool ascending = (global_i & k) == 0;
                    const float vi = s_vals[i];
                    const int32_t ii = s_idxs[i];
                    const float vx = s_vals[ixj];
                    const int32_t ix = s_idxs[ixj];
                    const bool out_of_order = ascending
                                                  ? sample_comes_before(vx, ix, vi, ii)
                                                  : sample_comes_before(vi, ii, vx, ix);
                    if (out_of_order) {
                        s_vals[i] = vx;
                        s_idxs[i] = ix;
                        s_vals[ixj] = vi;
                        s_idxs[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < tile_size; i += block_size) {
        out_vals[i] = s_vals[i];
        out_idxs[i] = s_idxs[i];
    }
}

__global__ void sample_dist_global_step_kernel(float* g_vals, int32_t* g_idxs, int64_t padded,
                                               int64_t k, int64_t j) {
    const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair_idx >= (padded >> 1)) {
        return;
    }
    const int64_t batch_idx = static_cast<int64_t>(blockIdx.y);
    float* vals = g_vals + batch_idx * padded;
    int32_t* idxs = g_idxs + batch_idx * padded;

    const int64_t i = (pair_idx / j) * (j << 1) + (pair_idx & (j - 1));
    const int64_t ixj = i + j;
    const bool ascending = (i & k) == 0;
    const float vi = vals[i];
    const int32_t ii = idxs[i];
    const float vx = vals[ixj];
    const int32_t ix = idxs[ixj];
    const bool out_of_order = ascending ? sample_comes_before(vx, ix, vi, ii)
                                        : sample_comes_before(vi, ii, vx, ix);
    if (out_of_order) {
        vals[i] = vx;
        idxs[i] = ix;
        vals[ixj] = vi;
        idxs[ixj] = ii;
    }
}

template <int block_size, int tile_size>
__global__ void sample_dist_local_merge_kernel(float* g_vals, int32_t* g_idxs, int64_t padded,
                                               int64_t k) {
    __shared__ float s_vals[tile_size];
    __shared__ int32_t s_idxs[tile_size];
    const int tid = threadIdx.x;
    const int64_t tile_base = static_cast<int64_t>(blockIdx.x) * tile_size;
    const int64_t batch_idx = static_cast<int64_t>(blockIdx.y);
    float* vals = g_vals + batch_idx * padded + tile_base;
    int32_t* idxs = g_idxs + batch_idx * padded + tile_base;

    const bool ascending = (tile_base & k) == 0;
    for (int i = tid; i < tile_size; i += block_size) {
        s_vals[i] = vals[i];
        s_idxs[i] = idxs[i];
    }
    __syncthreads();

    for (int j = tile_size >> 1; j > 0; j >>= 1) {
        for (int i = tid; i < tile_size; i += block_size) {
            const int ixj = i ^ j;
            if (ixj > i) {
                const float vi = s_vals[i];
                const int32_t ii = s_idxs[i];
                const float vx = s_vals[ixj];
                const int32_t ix = s_idxs[ixj];
                const bool out_of_order = ascending
                                              ? sample_comes_before(vx, ix, vi, ii)
                                              : sample_comes_before(vi, ii, vx, ix);
                if (out_of_order) {
                    s_vals[i] = vx;
                    s_idxs[i] = ix;
                    s_vals[ixj] = vi;
                    s_idxs[ixj] = ii;
                }
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < tile_size; i += block_size) {
        vals[i] = s_vals[i];
        idxs[i] = s_idxs[i];
    }
}

__global__ void sample_dist_select_kernel(float* g_vals, const int32_t* g_idxs,
                                          const float* uniform, int32_t* out, int64_t vocab,
                                          int64_t padded, int32_t top_k, float top_p,
                                          float temperature) {
    const int64_t batch_idx = static_cast<int64_t>(blockIdx.x);
    out[batch_idx] = sample_select_sorted(g_vals + batch_idx * padded,
                                          g_idxs + batch_idx * padded, vocab, uniform[batch_idx],
                                          top_k, top_p, temperature);
}

// Stage 1 of exact deterministic top-k reduction for vocab > 4096 && 0 < top_k <= 256.
__global__ void sample_dist_topk_stage1_kernel(const float* logits, float* cand_vals,
                                               int32_t* cand_idxs, int64_t vocab,
                                               int64_t chunk_elems, int64_t total_cand,
                                               int32_t top_k) {
    __shared__ float s_vals[512];
    __shared__ int32_t s_idxs[512];
    const int tid = threadIdx.x;
    const int64_t chunk_idx = static_cast<int64_t>(blockIdx.x);
    const int64_t batch_idx = static_cast<int64_t>(blockIdx.y);
    const int64_t chunk_start = chunk_idx * chunk_elems;
    const int64_t chunk_end = chunk_start + chunk_elems < vocab ? chunk_start + chunk_elems : vocab;
    const float* row_logits = logits + batch_idx * vocab;

    s_vals[tid] = -INFINITY;
    s_idxs[tid] = INT32_MAX;
    __syncthreads();

    for (int64_t base = chunk_start; base < chunk_end; base += 256) {
        const int64_t g = base + tid;
        s_vals[256 + tid] = g < chunk_end ? row_logits[g] : -INFINITY;
        s_idxs[256 + tid] = g < chunk_end ? static_cast<int32_t>(g) : INT32_MAX;
        __syncthreads();

        // Bitonic sort s[256..511] ascending (worst-first).
        for (int k = 2; k <= 256; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const bool best_first = (tid & k) != 0;
                    const float vi = s_vals[256 + tid];
                    const int32_t ii = s_idxs[256 + tid];
                    const float vx = s_vals[256 + ixj];
                    const int32_t ix = s_idxs[256 + ixj];
                    const bool out_of_order = best_first
                                                  ? sample_comes_before(vx, ix, vi, ii)
                                                  : sample_comes_before(vi, ii, vx, ix);
                    if (out_of_order) {
                        s_vals[256 + tid] = vx;
                        s_idxs[256 + tid] = ix;
                        s_vals[256 + ixj] = vi;
                        s_idxs[256 + ixj] = ii;
                    }
                }
                __syncthreads();
            }
        }

        // Bitonic merge [desc(0..255), asc(256..511)] keeping top 256.
        if (sample_comes_before(s_vals[256 + tid], s_idxs[256 + tid], s_vals[tid], s_idxs[tid])) {
            s_vals[tid] = s_vals[256 + tid];
            s_idxs[tid] = s_idxs[256 + tid];
        }
        __syncthreads();

        for (int j = 128; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const float vi = s_vals[tid];
                const int32_t ii = s_idxs[tid];
                const float vx = s_vals[ixj];
                const int32_t ix = s_idxs[ixj];
                if (sample_comes_before(vx, ix, vi, ii)) {
                    s_vals[tid] = vx;
                    s_idxs[tid] = ix;
                    s_vals[ixj] = vi;
                    s_idxs[ixj] = ii;
                }
            }
            __syncthreads();
        }
    }

    if (tid < top_k) {
        const int64_t out_off = batch_idx * total_cand + chunk_idx * top_k + tid;
        cand_vals[out_off] = s_vals[tid];
        cand_idxs[out_off] = s_idxs[tid];
    }
}

template <int block_size>
__global__ void sample_dist_topk_stage2_kernel(const float* cand_vals, const int32_t* cand_idxs,
                                               const float* uniform, int32_t* out,
                                               int64_t total_cand, int cand_pad, int32_t top_k,
                                               float top_p, float temperature) {
    extern __shared__ char smem[];
    float* vals = reinterpret_cast<float*>(smem);
    int32_t* idxs = reinterpret_cast<int32_t*>(vals + cand_pad);
    const int tid = threadIdx.x;
    const int64_t batch_idx = static_cast<int64_t>(blockIdx.x);
    const float* row_vals = cand_vals + batch_idx * total_cand;
    const int32_t* row_idxs = cand_idxs + batch_idx * total_cand;

    for (int i = tid; i < cand_pad; i += block_size) {
        vals[i] = i < total_cand ? row_vals[i] : -INFINITY;
        idxs[i] = i < total_cand ? row_idxs[i] : INT32_MAX;
    }
    __syncthreads();

    for (int k = 2; k <= cand_pad; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < cand_pad; i += block_size) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool best_first = (i & k) == 0;
                    const float vi = vals[i];
                    const int32_t ii = idxs[i];
                    const float vx = vals[ixj];
                    const int32_t ix = idxs[ixj];
                    const bool out_of_order = best_first
                                                  ? sample_comes_before(vx, ix, vi, ii)
                                                  : sample_comes_before(vi, ii, vx, ix);
                    if (out_of_order) {
                        vals[i] = vx;
                        idxs[i] = ix;
                        vals[ixj] = vi;
                        idxs[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        out[batch_idx] = sample_select_sorted(vals, idxs, total_cand, uniform[batch_idx], top_k,
                                              top_p, temperature);
    }
}

bool ggml_cuda_op_sample_dist(ggml_backend_t backend, struct ggml_tensor* logits,
                              struct ggml_tensor* uniform, struct ggml_tensor* dst, int32_t top_k,
                              float top_p, float temperature) {
    const int device = ggml_ops_ext_bridge_cuda_get_device(backend);
    cudaStream_t stream = static_cast<cudaStream_t>(ggml_ops_ext_bridge_cuda_get_stream(backend));

    CUDA_CHECK(cudaSetDevice(device));

    const int64_t vocab = logits->ne[0];
    const int64_t batch = logits->ne[1];
    if (vocab <= 0 || batch <= 0) {
        fprintf(stderr, "CUDA SampleDist: invalid shape (%lld, %lld)\n", (long long)vocab,
                (long long)batch);
        return false;
    }

    int64_t padded = 2;
    while (padded < vocab) {
        padded <<= 1;
    }

    constexpr int block_size = 256;
    if (vocab <= SAMPLE_DIST_MAX_SMEM_VOCAB) {
        const size_t shared_size = static_cast<size_t>(padded) * (sizeof(float) + sizeof(int32_t));
        sample_dist_kernel<block_size><<<static_cast<unsigned>(batch), block_size, shared_size, stream>>>(
            static_cast<const float*>(logits->data), static_cast<const float*>(uniform->data),
            static_cast<int32_t*>(dst->data), static_cast<int>(vocab), static_cast<int>(padded),
            top_k, top_p, temperature);
        return cudaGetLastError() == cudaSuccess;
    }

    if (top_k > 0 && top_k <= 256) {
        const int64_t max_chunks_by_cand = 2048 / static_cast<int64_t>(top_k);
        const int64_t max_chunks_by_vocab = (vocab + block_size - 1) / block_size;
        int64_t num_chunks = max_chunks_by_cand < max_chunks_by_vocab ? max_chunks_by_cand
                                                                      : max_chunks_by_vocab;
        if (num_chunks > 64) num_chunks = 64;
        if (num_chunks < 1) num_chunks = 1;
        const int64_t chunk_elems = (vocab + num_chunks - 1) / num_chunks;
        const int64_t total_cand = num_chunks * static_cast<int64_t>(top_k);
        int64_t cand_pad = 2;
        while (cand_pad < total_cand) {
            cand_pad <<= 1;
        }
        ops_cuda_alloc<float> cand_vals(stream);
        ops_cuda_alloc<int32_t> cand_idxs(stream);
        if (!cand_vals.alloc(static_cast<size_t>(batch * total_cand)) ||
            !cand_idxs.alloc(static_cast<size_t>(batch * total_cand))) {
            return false;
        }
        const dim3 stage1_grid(static_cast<unsigned>(num_chunks), static_cast<unsigned>(batch));
        sample_dist_topk_stage1_kernel<<<stage1_grid, block_size, 0, stream>>>(
            static_cast<const float*>(logits->data), cand_vals.get(), cand_idxs.get(), vocab,
            chunk_elems, total_cand, top_k);
        const size_t stage2_smem = static_cast<size_t>(cand_pad) * (sizeof(float) + sizeof(int32_t));
        sample_dist_topk_stage2_kernel<block_size>
            <<<static_cast<unsigned>(batch), block_size, stage2_smem, stream>>>(
                cand_vals.get(), cand_idxs.get(), static_cast<const float*>(uniform->data),
                static_cast<int32_t*>(dst->data), total_cand, static_cast<int>(cand_pad), top_k,
                top_p, temperature);
        return cudaGetLastError() == cudaSuccess;
    }

    const size_t total_padded = static_cast<size_t>(padded) * static_cast<size_t>(batch);
    ops_cuda_alloc<float> vals_alloc(stream);
    ops_cuda_alloc<int32_t> idxs_alloc(stream);
    if (!vals_alloc.alloc(total_padded) || !idxs_alloc.alloc(total_padded)) {
        return false;
    }

    const dim3 tile_grid(static_cast<unsigned>(padded / SAMPLE_DIST_GLOBAL_TILE),
                         static_cast<unsigned>(batch));
    sample_dist_init_local_sort_kernel<block_size, SAMPLE_DIST_GLOBAL_TILE>
        <<<tile_grid, block_size, 0, stream>>>(static_cast<const float*>(logits->data),
                                               vals_alloc.get(), idxs_alloc.get(), vocab, padded);

    const int64_t half_padded = padded >> 1;
    const dim3 pair_grid(static_cast<unsigned>((half_padded + block_size - 1) / block_size),
                         static_cast<unsigned>(batch));
    for (int64_t k = SAMPLE_DIST_GLOBAL_TILE << 1; k <= padded; k <<= 1) {
        for (int64_t j = k >> 1; j >= SAMPLE_DIST_GLOBAL_TILE; j >>= 1) {
            sample_dist_global_step_kernel<<<pair_grid, block_size, 0, stream>>>(
                vals_alloc.get(), idxs_alloc.get(), padded, k, j);
        }
        sample_dist_local_merge_kernel<block_size, SAMPLE_DIST_GLOBAL_TILE>
            <<<tile_grid, block_size, 0, stream>>>(vals_alloc.get(), idxs_alloc.get(), padded, k);
    }

    sample_dist_select_kernel<<<static_cast<unsigned>(batch), 1, 0, stream>>>(
        vals_alloc.get(), idxs_alloc.get(), static_cast<const float*>(uniform->data),
        static_cast<int32_t*>(dst->data), vocab, padded, top_k, top_p, temperature);

    return cudaGetLastError() == cudaSuccess;
}

bool ggml_cuda_op_sample_dist_entry(ggml_backend_t backend, struct ggml_tensor* node) {
    ops_sample_dist_params params;
    std::memcpy(&params, node->op_params, sizeof(params));
    return ggml_cuda_op_sample_dist(backend, node->src[0], node->src[1], node, params.top_k,
                                    params.top_p, params.temperature);
}

} // namespace cuda
} // namespace ggml_ops_ext
