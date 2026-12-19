#include "ops_cuda_common.cuh"

#include <cstring>

namespace ggml_ops_ext {
namespace cuda {

// Frames up to this threshold keep the (frames + 1) int32 prefix in shared
// memory (16 KiB at 4096); larger inputs use a pool-allocated global prefix.
constexpr int64_t OPS_LENGTH_REGULATE_SLM_MAX_FRAMES = 4096;

// Duration-based frame expansion. A single resident block builds the
// (clamped) duration prefix sum in shared memory, then all threads scatter
// output frames by binary-searching their source frame. Matches the CPU
// kernel's clamp behavior exactly: durations <= 0 skip the frame, excess
// output zero-fills, excess input is dropped.
__global__ void length_regulate_kernel(const float* x, const int32_t* dur, bool dur_batched,
                                       float* out, int64_t channels, int64_t frames,
                                       int64_t total) {
    extern __shared__ int32_t prefix[]; // frames + 1 entries
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const float* x_b = x + b * frames * channels;
    const int32_t* dur_b = dur + (dur_batched ? b * frames : 0);
    float* out_b = out + b * total * channels;
    if (threadIdx.x == 0) {
        prefix[0] = 0;
        for (int64_t t = 0; t < frames; ++t) {
            const int32_t d = dur_b[t] > 0 ? dur_b[t] : 0;
            int64_t next = (int64_t)prefix[t] + d;
            if (next > total) next = total;
            prefix[t + 1] = (int32_t)next;
        }
    }
    __syncthreads();

    const int64_t count = channels * total;
    for (int64_t idx = threadIdx.x; idx < count; idx += blockDim.x) {
        const int64_t pos = idx / channels;
        const int64_t c = idx % channels;
        int found = -1;
        int lo = 0, hi = (int)frames - 1;
        while (lo <= hi) {
            const int mid = (lo + hi) / 2;
            if ((int64_t)prefix[mid] <= pos && pos < (int64_t)prefix[mid + 1]) {
                found = mid;
                break;
            }
            if (pos < (int64_t)prefix[mid]) {
                hi = mid - 1;
            } else {
                lo = mid + 1;
            }
        }
        out_b[pos * channels + c] = found >= 0 ? x_b[(int64_t)found * channels + c] : 0.0f;
    }
}

// Parallel prefix scan for frames > OPS_LENGTH_REGULATE_SLM_MAX_FRAMES.
//  1) block-local inclusive scan (Hillis-Steele, saturated to total) and block sum
//  2) exclusive scan of the per-block sums (one thread per batch)
//  3) add the block offset back and clamp to total
//  4) the same scatter pass as the shared-memory kernel
// prefix is pool-allocated int32_t [batch, frames + 1]; block_sums is
// pool-allocated int32_t [batch, nblocks] and is turned into exclusive offsets.
constexpr int OPS_LENGTH_REGULATE_SCAN_BLOCK = 256;

__global__ void length_regulate_scan_local_kernel(const int32_t* dur, bool dur_batched,
                                                  int32_t* prefix, int32_t* block_sums,
                                                  int64_t frames, int64_t total, int64_t nblocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    const int64_t t = blk * OPS_LENGTH_REGULATE_SCAN_BLOCK + threadIdx.x;
    const int32_t* dur_b = dur + (dur_batched ? b * frames : 0);
    int32_t* prefix_b = prefix + b * (frames + 1);

    extern __shared__ int64_t scan[]; // OPS_LENGTH_REGULATE_SCAN_BLOCK entries
    int64_t v = 0;
    if (t < frames) {
        const int32_t d = dur_b[t];
        if (d > 0) v = static_cast<int64_t>(d);
    }
    scan[threadIdx.x] = v;
    __syncthreads();
    for (int64_t off = 1; off < OPS_LENGTH_REGULATE_SCAN_BLOCK; off <<= 1) {
        const int64_t add = threadIdx.x >= off ? scan[threadIdx.x - off] : 0;
        __syncthreads();
        if (threadIdx.x >= off) {
            const int64_t nv = scan[threadIdx.x] + add;
            scan[threadIdx.x] = nv > total ? total : nv;
        }
        __syncthreads();
    }
    if (t < frames) prefix_b[t + 1] = static_cast<int32_t>(scan[threadIdx.x]);
    if (threadIdx.x == OPS_LENGTH_REGULATE_SCAN_BLOCK - 1) {
        block_sums[b * nblocks + blk] = static_cast<int32_t>(scan[threadIdx.x]);
    }
    if (blk == 0 && threadIdx.x == 0) prefix_b[0] = 0;
}

__global__ void length_regulate_scan_block_sums_kernel(int32_t* block_sums, int64_t nblocks,
                                                       int64_t total) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    int32_t* sums = block_sums + b * nblocks;
    if (threadIdx.x == 0) {
        int64_t acc = 0;
        for (int64_t i = 0; i < nblocks; ++i) {
            const int32_t v = sums[i];
            sums[i] = static_cast<int32_t>(acc);
            acc += static_cast<int64_t>(v);
            if (acc > total) acc = total;
        }
    }
}

__global__ void length_regulate_scan_addback_kernel(int32_t* prefix, const int32_t* block_offsets,
                                                    int64_t frames, int64_t total, int64_t nblocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const int64_t t = static_cast<int64_t>(blockIdx.x) * OPS_LENGTH_REGULATE_SCAN_BLOCK + threadIdx.x;
    if (t < frames) {
        const int64_t blk = t / OPS_LENGTH_REGULATE_SCAN_BLOCK;
        int32_t* prefix_b = prefix + b * (frames + 1);
        const int64_t v = static_cast<int64_t>(prefix_b[t + 1]) + block_offsets[b * nblocks + blk];
        prefix_b[t + 1] = static_cast<int32_t>(v > total ? total : v);
    }
}

__global__ void length_regulate_scatter_kernel(const float* x, const int32_t* prefix,
                                               float* out, int64_t channels, int64_t frames,
                                               int64_t total) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const float* x_b = x + b * frames * channels;
    float* out_b = out + b * total * channels;
    const int32_t* prefix_b = prefix + b * (frames + 1);

    const int64_t count = channels * total;
    for (int64_t idx = threadIdx.x; idx < count; idx += blockDim.x) {
        const int64_t pos = idx / channels;
        const int64_t c = idx % channels;
        int found = -1;
        int lo = 0, hi = static_cast<int>(frames) - 1;
        while (lo <= hi) {
            const int mid = (lo + hi) / 2;
            if (static_cast<int64_t>(prefix_b[mid]) <= pos &&
                pos < static_cast<int64_t>(prefix_b[mid + 1])) {
                found = mid;
                break;
            }
            if (pos < static_cast<int64_t>(prefix_b[mid])) {
                hi = mid - 1;
            } else {
                lo = mid + 1;
            }
        }
        out_b[pos * channels + c] = found >= 0 ? x_b[static_cast<int64_t>(found) * channels + c] : 0.0f;
    }
}

bool ggml_cuda_op_length_regulate_entry(ggml_backend_t backend, struct ggml_tensor* node) {
    ops_length_regulate_params params;
    std::memcpy(&params, node->op_params, sizeof(params));

    const ggml_tensor* x = node->src[0];
    const ggml_tensor* durations = node->src[1];
    const int64_t channels = x->ne[0];
    const int64_t frames = x->ne[1];
    const int64_t batch = x->ne[2];
    const bool dur_batched = durations->ne[1] > 1;
    const int64_t total = params.total;

    int device = ggml_ops_ext_bridge_cuda_get_device(backend);
    cudaStream_t stream = (cudaStream_t)ggml_ops_ext_bridge_cuda_get_stream(backend);
    CUDA_CHECK(cudaSetDevice(device));

    if (frames <= OPS_LENGTH_REGULATE_SLM_MAX_FRAMES) {
        const size_t shared_bytes = (size_t)(frames + 1) * sizeof(int32_t);
        length_regulate_kernel<<<static_cast<unsigned int>(batch), 256, shared_bytes, stream>>>(
            (const float*)x->data, (const int32_t*)durations->data, dur_batched,
            (float*)node->data, channels, frames, total);
        return cudaGetLastError() == cudaSuccess;
    }

    const int64_t nblocks = (frames + OPS_LENGTH_REGULATE_SCAN_BLOCK - 1) / OPS_LENGTH_REGULATE_SCAN_BLOCK;
    const size_t prefix_count = static_cast<size_t>(batch) * static_cast<size_t>(frames + 1);
    const size_t sums_count = static_cast<size_t>(batch) * static_cast<size_t>(nblocks);
    ops_cuda_alloc<int32_t> scratch_alloc(stream);
    if (!scratch_alloc.alloc(prefix_count + sums_count)) return false;
    int32_t* prefix = scratch_alloc.get();
    int32_t* block_sums = prefix + prefix_count;

    const dim3 scan_grid(static_cast<unsigned int>(nblocks), static_cast<unsigned int>(batch));
    length_regulate_scan_local_kernel<<<scan_grid, OPS_LENGTH_REGULATE_SCAN_BLOCK,
                                        OPS_LENGTH_REGULATE_SCAN_BLOCK * sizeof(int64_t), stream>>>(
        (const int32_t*)durations->data, dur_batched, prefix, block_sums, frames, total, nblocks);
    length_regulate_scan_block_sums_kernel<<<static_cast<unsigned int>(batch), 1, 0, stream>>>(
        block_sums, nblocks, total);
    length_regulate_scan_addback_kernel<<<scan_grid, OPS_LENGTH_REGULATE_SCAN_BLOCK, 0, stream>>>(
        prefix, block_sums, frames, total, nblocks);
    length_regulate_scatter_kernel<<<static_cast<unsigned int>(batch), 256, 0, stream>>>(
        (const float*)x->data, prefix, (float*)node->data, channels, frames, total);
    return cudaGetLastError() == cudaSuccess;
}

} // namespace cuda
} // namespace ggml_ops_ext
