#include "ops_cuda_common.cuh"
#include "quantized_conv.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace ggml_ops_ext {
namespace cuda {

// Sequence-level fused GRU / LSTM (torch.nn gate order; see
// contracts/recurrent.h). Two phases:
//   1. GEMM (cuBLAS) or fallback grid-stride kernel projects x[t, b] * W_ih^T + b_ih
//      across all batch * steps frames in one shot. Non-F32 weights run on FP16
//      tensor cores (F32 accumulation) using dequantize_conv1d_weight_kernel (k=1).
//   2. Phase 2 recurrence:
//      - Narrow fast path (batch >= 24 && hidden <= 256): one block per batch
//        sequence in shared memory with zero inter-step kernel launch overhead.
//      - General default path (all other shapes/batches/weight types):
//        * batch >= 4 with cuBLAS: per-step cuBLAS GEMM (F32 or FP16 tensor
//          core for non-F32 weights prepared once) + elementwise gate update.
//          F32 / batch == 4 uses a multi-batch warp GEMV that loads each
//          weight row once across the four sequences.
//        * batch < 4 or no cuBLAS: per-step multi-block warp-per-row GEMV
//          saturating all SMs (direct F32/F16/BF16/Q8_0, or half-decoded
//          once for remaining quant types including Q4_0) + elementwise gate
//          update.

__device__ inline float recurrent_sigmoidf(float value) {
    return 1.0f / (1.0f + expf(-value));
}

__device__ inline float recurrent_bf16_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__global__ void recurrent_cast_f32_to_f16_kernel(const float* src, half* dst, int64_t n) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        dst[idx] = __float2half(src[idx]);
    }
}

__global__ void recurrent_cast_bf16_to_f16_kernel(const uint16_t* src, half* dst, int64_t n) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        dst[idx] = __float2half(recurrent_bf16_to_f32(src[idx]));
    }
}

static bool dequantize_weight_2d_to_half(ggml_type type, const void* weight, half* dst,
                                         int64_t cols, int64_t rows, cudaStream_t stream) {
    const int64_t col_blocks = (cols + 255) / 256;
    const unsigned int grid = static_cast<unsigned int>(rows * col_blocks);
#define OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_T)                                             \
    case GGML_T:                                                                            \
        dequantize_conv1d_weight_kernel<GGML_T, half><<<grid, 256, 0, stream>>>(            \
            weight, dst, cols, 1, rows);                                                    \
        return true;
    switch (type) {
        OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q4_0)
        OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q4_1)
        OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q5_0)
        OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q5_1)
        OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q8_0)
        OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q2_K)
        OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q3_K)
        OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q4_K)
        OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q5_K)
        OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_TYPE_Q6_K)
        OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_TYPE_IQ4_NL)
        OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_TYPE_IQ4_XS)
        OPS_CUDA_RECURRENT_DEQUANT_CASE(GGML_TYPE_MXFP4)
        default:
            return false;
    }
#undef OPS_CUDA_RECURRENT_DEQUANT_CASE
}

static const half* prepare_weight_half(const ggml_tensor* w, int64_t cols, int64_t rows,
                                       ops_cuda_alloc<half>& buf, cudaStream_t stream) {
    if (w->type == GGML_TYPE_F16) {
        return static_cast<const half*>(w->data);
    }
    const int64_t n = cols * rows;
    if (!buf.alloc(static_cast<size_t>(n))) {
        return nullptr;
    }
    if (w->type == GGML_TYPE_BF16) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 4096));
        recurrent_cast_bf16_to_f16_kernel<<<blocks, threads, 0, stream>>>(
            static_cast<const uint16_t*>(w->data), buf.get(), n);
        return buf.get();
    }
    if (!dequantize_weight_2d_to_half(w->type, w->data, buf.get(), cols, rows, stream)) {
        return nullptr;
    }
    return buf.get();
}

template <ggml_type WeightType, bool UseLdgH = false>
__device__ inline float recurrent_dot_row_warp(const void* w_hh, int64_t row, const float* h,
                                               int64_t hidden, int lane) {
    float sum = 0.0f;
    if constexpr (WeightType == GGML_TYPE_F32) {
        const float* w_row = static_cast<const float*>(w_hh) + row * hidden;
        const bool aligned4 = ((hidden & 3) == 0) &&
                              ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0) &&
                              ((reinterpret_cast<uintptr_t>(h) & 15) == 0);
        if (aligned4) {
            const int64_t n4 = hidden >> 2;
            const float4* w_f4 = reinterpret_cast<const float4*>(w_row);
            const float4* h_f4 = reinterpret_cast<const float4*>(h);
            for (int64_t j = lane; j < n4; j += 32) {
                const float4 wv = __ldg(&w_f4[j]);
                const float4 hv = UseLdgH ? __ldg(&h_f4[j]) : h_f4[j];
                sum += wv.x * hv.x + wv.y * hv.y + wv.z * hv.z + wv.w * hv.w;
            }
        } else {
            for (int64_t j = lane; j < hidden; j += 32) {
                const float hv = UseLdgH ? __ldg(&h[j]) : h[j];
                sum += __ldg(&w_row[j]) * hv;
            }
        }
    } else if constexpr (WeightType == GGML_TYPE_F16) {
        const half* w_row = static_cast<const half*>(w_hh) + row * hidden;
        const bool aligned2 = ((hidden & 1) == 0) &&
                              ((reinterpret_cast<uintptr_t>(w_row) & 3) == 0) &&
                              ((reinterpret_cast<uintptr_t>(h) & 7) == 0);
        if (aligned2) {
            const int64_t n2 = hidden >> 1;
            const half2* w_h2 = reinterpret_cast<const half2*>(w_row);
            const float2* h_f2 = reinterpret_cast<const float2*>(h);
            for (int64_t j = lane; j < n2; j += 32) {
                const float2 wv = __half22float2(__ldg(&w_h2[j]));
                const float2 hv = UseLdgH ? __ldg(&h_f2[j]) : h_f2[j];
                sum += wv.x * hv.x + wv.y * hv.y;
            }
        } else {
            for (int64_t j = lane; j < hidden; j += 32) {
                const float hv = UseLdgH ? __ldg(&h[j]) : h[j];
                sum += __half2float(__ldg(&w_row[j])) * hv;
            }
        }
    } else if constexpr (WeightType == GGML_TYPE_BF16) {
        const uint16_t* w_row = static_cast<const uint16_t*>(w_hh) + row * hidden;
        for (int64_t j = lane; j < hidden; j += 32) {
            const float hv = UseLdgH ? __ldg(&h[j]) : h[j];
            sum += recurrent_bf16_to_f32(__ldg(&w_row[j])) * hv;
        }
    } else if constexpr (WeightType == GGML_TYPE_Q4_0) {
        const int64_t blocks_per_row = hidden / QK4_0;
        const block_q4_0* blocks = static_cast<const block_q4_0*>(w_hh) + row * blocks_per_row;
        for (int64_t bi = 0; bi < blocks_per_row; ++bi) {
            const block_q4_0& blk = blocks[bi];
            const uint8_t packed = __ldg(&blk.qs[lane & 15]);
            const int q = ((lane < 16) ? (packed & 0x0f) : (packed >> 4)) - 8;
            const int64_t h_idx = bi * QK4_0 + lane;
            const float hv = UseLdgH ? __ldg(&h[h_idx]) : h[h_idx];
            sum += __half2float(__ldg(&blk.d)) * static_cast<float>(q) * hv;
        }
    } else if constexpr (WeightType == GGML_TYPE_Q8_0) {
        const int64_t blocks_per_row = hidden / QK8_0;
        const block_q8_0* blocks = static_cast<const block_q8_0*>(w_hh) + row * blocks_per_row;
        for (int64_t bi = 0; bi < blocks_per_row; ++bi) {
            const block_q8_0& blk = blocks[bi];
            const int64_t h_idx = bi * QK8_0 + lane;
            const float hv = UseLdgH ? __ldg(&h[h_idx]) : h[h_idx];
            sum += __half2float(__ldg(&blk.d)) * static_cast<float>(__ldg(&blk.qs[lane])) * hv;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    return sum;
}

// gates_x[t * gate_rows + row] = b_ih[row] + sum_i w_ih[row * in + i] * x[t * in + i]
__global__ void recurrent_project_inputs_kernel(const float* x, const float* w_ih,
                                                const float* b_ih, float* gates_x,
                                                int64_t input_dim, int64_t total_steps,
                                                int64_t gate_rows) {
    const int64_t count = total_steps * gate_rows;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < count;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t t = idx / gate_rows;
        const int64_t row = idx % gate_rows;
        const float* x_t = x + t * input_dim;
        const float* w_row = w_ih + row * input_dim;
        float sum = b_ih ? b_ih[row] : 0.0f;
        for (int64_t i = 0; i < input_dim; ++i) sum += w_row[i] * x_t[i];
        gates_x[idx] = sum;
    }
}

__global__ void recurrent_project_inputs_f16_kernel(const half* x, const half* w_ih,
                                                    const float* b_ih, float* gates_x,
                                                    int64_t input_dim, int64_t total_steps,
                                                    int64_t gate_rows) {
    const int64_t count = total_steps * gate_rows;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < count;
         idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t t = idx / gate_rows;
        const int64_t row = idx % gate_rows;
        const half* x_t = x + t * input_dim;
        const half* w_row = w_ih + row * input_dim;
        float sum = b_ih ? b_ih[row] : 0.0f;
        for (int64_t i = 0; i < input_dim; ++i) {
            sum += __half2float(w_row[i]) * __half2float(x_t[i]);
        }
        gates_x[idx] = sum;
    }
}

__global__ void recurrent_add_bias_kernel(float* gates_x, const float* b_ih,
                                          int64_t total_steps, int64_t gate_rows) {
    const int64_t count = total_steps * gate_rows;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < count;
         idx += (int64_t)gridDim.x * blockDim.x) {
        gates_x[idx] += b_ih[idx % gate_rows];
    }
}

// One block per sequence; state = h[hidden] + rh[3 * hidden].
template <ggml_type WeightType>
__global__ void gru_recurrence_kernel(const float* gates_x, const void* w_hh, const float* b_hh,
                                      const float* h0, bool h0_batched, float* out,
                                      float* global_state, int64_t hidden, int64_t steps,
                                      int32_t reverse) {
    extern __shared__ float shared[];
    const int64_t b = blockIdx.x;
    const int64_t gate_rows = 3 * hidden;
    float* state_base = global_state ? (global_state + b * (hidden + gate_rows)) : shared;
    float* h = state_base;           // hidden
    float* rh = state_base + hidden; // 3 * hidden
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const float* gx_seq = gates_x + b * steps * gate_rows;
    float* out_seq = out + b * steps * hidden;
    const float* h0_seq = h0 ? (h0 + (h0_batched ? b * hidden : 0)) : nullptr;
    for (int64_t j = threadIdx.x; j < hidden; j += blockDim.x) {
        h[j] = h0_seq ? h0_seq[j] : 0.0f;
    }
    __syncthreads();
    for (int64_t step = 0; step < steps; ++step) {
        const int64_t t = reverse ? steps - 1 - step : step;
        // rh[row] = b_hh[row] + w_hh[row, :] . h
        for (int64_t row = warp; row < gate_rows; row += n_warps) {
            const float dot = recurrent_dot_row_warp<WeightType>(w_hh, row, h, hidden, lane);
            if (lane == 0) {
                rh[row] = (b_hh ? b_hh[row] : 0.0f) + dot;
            }
        }
        __syncthreads(); // all reads of h done before it is overwritten
        const float* gx = gx_seq + t * gate_rows;
        float* out_t = out_seq + t * hidden;
        for (int64_t j = threadIdx.x; j < hidden; j += blockDim.x) {
            const float r = recurrent_sigmoidf(gx[j] + rh[j]);
            const float z = recurrent_sigmoidf(gx[hidden + j] + rh[hidden + j]);
            const float n = tanhf(gx[2 * hidden + j] + r * rh[2 * hidden + j]);
            h[j] = (1.0f - z) * n + z * h[j];
            out_t[j] = h[j];
        }
        __syncthreads(); // h fully updated before the next step's matvec
    }
}

// One block per sequence; state = h[hidden] + c[hidden] + rh[4 * hidden].
template <ggml_type WeightType>
__global__ void lstm_recurrence_kernel(const float* gates_x, const void* w_hh, const float* b_hh,
                                       const float* h0, bool h0_batched,
                                       const float* c0, bool c0_batched,
                                       float* out, float* global_state, int64_t hidden,
                                       int64_t steps, int32_t reverse) {
    extern __shared__ float shared[];
    const int64_t b = blockIdx.x;
    const int64_t gate_rows = 4 * hidden;
    float* state_base = global_state ? (global_state + b * (2 * hidden + gate_rows)) : shared;
    float* h = state_base;                // hidden
    float* c = state_base + hidden;       // hidden
    float* rh = state_base + 2 * hidden;  // 4 * hidden
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const float* gx_seq = gates_x + b * steps * gate_rows;
    float* out_seq = out + b * steps * hidden;
    const float* h0_seq = h0 ? (h0 + (h0_batched ? b * hidden : 0)) : nullptr;
    const float* c0_seq = c0 ? (c0 + (c0_batched ? b * hidden : 0)) : nullptr;
    for (int64_t j = threadIdx.x; j < hidden; j += blockDim.x) {
        h[j] = h0_seq ? h0_seq[j] : 0.0f;
        c[j] = c0_seq ? c0_seq[j] : 0.0f;
    }
    __syncthreads();
    for (int64_t step = 0; step < steps; ++step) {
        const int64_t t = reverse ? steps - 1 - step : step;
        for (int64_t row = warp; row < gate_rows; row += n_warps) {
            const float dot = recurrent_dot_row_warp<WeightType>(w_hh, row, h, hidden, lane);
            if (lane == 0) {
                rh[row] = (b_hh ? b_hh[row] : 0.0f) + dot;
            }
        }
        __syncthreads();
        const float* gx = gx_seq + t * gate_rows;
        float* out_t = out_seq + t * hidden;
        for (int64_t j = threadIdx.x; j < hidden; j += blockDim.x) {
            const float i = recurrent_sigmoidf(gx[j] + rh[j]);
            const float f = recurrent_sigmoidf(gx[hidden + j] + rh[hidden + j]);
            const float g = tanhf(gx[2 * hidden + j] + rh[2 * hidden + j]);
            const float o = recurrent_sigmoidf(gx[3 * hidden + j] + rh[3 * hidden + j]);
            c[j] = f * c[j] + i * g;
            h[j] = o * tanhf(c[j]);
            out_t[j] = h[j];
        }
        __syncthreads();
    }
}

__global__ void recurrent_init_state_kernel(const float* h0, bool h0_batched,
                                            const float* c0, bool c0_batched,
                                            float* h_buf, float* c_buf,
                                            int64_t hidden, int64_t batch) {
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    if (b >= batch) {
        return;
    }
    const int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= hidden) {
        return;
    }
    const int64_t dst_idx = b * hidden + j;
    h_buf[dst_idx] = h0 ? h0[(h0_batched ? b * hidden : 0) + j] : 0.0f;
    if (c_buf) {
        c_buf[dst_idx] = c0 ? c0[(c0_batched ? b * hidden : 0) + j] : 0.0f;
    }
}

// Multi-block warp-per-row GEMV: 8 warps/block (256 threads), grid = (ceil(gate_rows/8), batch).
// When UseSmemH is true, h_buf[b, :] is staged in shared memory once per block and read without __ldg().
template <ggml_type WeightType, bool UseSmemH>
__global__ void recurrent_gemv_step_kernel(const void* w_hh, const float* h_buf,
                                           const float* b_hh, float* rh_buf,
                                           int64_t hidden, int64_t gate_rows) {
    extern __shared__ float s_h[];
    constexpr int warps_per_block = 8;
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const float* h_global = h_buf + b * hidden;
    const float* h_ptr = h_global;
    if constexpr (UseSmemH) {
        for (int64_t j = threadIdx.x; j < hidden; j += blockDim.x) {
            s_h[j] = __ldg(&h_global[j]);
        }
        __syncthreads();
        h_ptr = s_h;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
    if (row >= gate_rows) {
        return;
    }
    const float dot = recurrent_dot_row_warp<WeightType, !UseSmemH>(w_hh, row, h_ptr, hidden, lane);
    if (lane == 0) {
        rh_buf[b * gate_rows + row] = (b_hh ? __ldg(&b_hh[row]) : 0.0f) + dot;
    }
}

// F32 / batch==4 fast path: one warp per gate row computes all four batch
// columns together, so every weight is loaded once instead of four times.
template <bool UseSmemH>
__global__ void recurrent_gemv_step_f32_batch4_kernel(const float* w_hh, const float* h_buf,
                                                      const float* b_hh, float* rh_buf,
                                                      int64_t hidden, int64_t gate_rows) {
    extern __shared__ float s_h[];
    const float* h_ptr = h_buf;
    if constexpr (UseSmemH) {
        for (int64_t i = threadIdx.x; i < 4 * hidden; i += blockDim.x) {
            s_h[i] = __ldg(&h_buf[i]);
        }
        __syncthreads();
        h_ptr = s_h;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (row >= gate_rows) {
        return;
    }
    const float* w_row = w_hh + row * hidden;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if ((hidden & 3) == 0) {
        const int64_t n4 = hidden >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* h4 = reinterpret_cast<const float4*>(h_ptr);
        for (int64_t j = lane; j < n4; j += 32) {
            const float4 wv = __ldg(&w4[j]);
            const float4 h0 = h4[j];
            const float4 h1 = h4[n4 + j];
            const float4 h2 = h4[2 * n4 + j];
            const float4 h3 = h4[3 * n4 + j];
            s0 += wv.x * h0.x + wv.y * h0.y + wv.z * h0.z + wv.w * h0.w;
            s1 += wv.x * h1.x + wv.y * h1.y + wv.z * h1.z + wv.w * h1.w;
            s2 += wv.x * h2.x + wv.y * h2.y + wv.z * h2.z + wv.w * h2.w;
            s3 += wv.x * h3.x + wv.y * h3.y + wv.z * h3.z + wv.w * h3.w;
        }
    } else {
        for (int64_t j = lane; j < hidden; j += 32) {
            const float wv = __ldg(&w_row[j]);
            s0 += wv * h_ptr[j];
            s1 += wv * h_ptr[hidden + j];
            s2 += wv * h_ptr[2 * hidden + j];
            s3 += wv * h_ptr[3 * hidden + j];
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        s0 += __shfl_down_sync(0xffffffff, s0, offset);
        s1 += __shfl_down_sync(0xffffffff, s1, offset);
        s2 += __shfl_down_sync(0xffffffff, s2, offset);
        s3 += __shfl_down_sync(0xffffffff, s3, offset);
    }
    if (lane == 0) {
        const float bias = b_hh ? __ldg(&b_hh[row]) : 0.0f;
        rh_buf[row] = bias + s0;
        rh_buf[gate_rows + row] = bias + s1;
        rh_buf[2 * gate_rows + row] = bias + s2;
        rh_buf[3 * gate_rows + row] = bias + s3;
    }
}

__global__ void gru_gate_update_kernel(const float* gates_x, const float* rh_buf,
                                       const float* b_hh, float* h_buf, float* out,
                                       int64_t hidden, int64_t steps, int64_t t) {
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= hidden) {
        return;
    }
    const int64_t gate_rows = 3 * hidden;
    const float* gx = gates_x + (b * steps + t) * gate_rows;
    const float* rh = rh_buf + b * gate_rows;
    const float rh0 = rh[j] + (b_hh ? b_hh[j] : 0.0f);
    const float rh1 = rh[hidden + j] + (b_hh ? b_hh[hidden + j] : 0.0f);
    const float rh2 = rh[2 * hidden + j] + (b_hh ? b_hh[2 * hidden + j] : 0.0f);
    const float r = recurrent_sigmoidf(gx[j] + rh0);
    const float z = recurrent_sigmoidf(gx[hidden + j] + rh1);
    const float n = tanhf(gx[2 * hidden + j] + r * rh2);
    const int64_t h_idx = b * hidden + j;
    const float h_new = (1.0f - z) * n + z * h_buf[h_idx];
    h_buf[h_idx] = h_new;
    out[(b * steps + t) * hidden + j] = h_new;
}

__global__ void lstm_gate_update_kernel(const float* gates_x, const float* rh_buf,
                                        const float* b_hh, float* h_buf, float* c_buf,
                                        float* out, int64_t hidden, int64_t steps, int64_t t) {
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= hidden) {
        return;
    }
    const int64_t gate_rows = 4 * hidden;
    const float* gx = gates_x + (b * steps + t) * gate_rows;
    const float* rh = rh_buf + b * gate_rows;
    const float rh0 = rh[j] + (b_hh ? b_hh[j] : 0.0f);
    const float rh1 = rh[hidden + j] + (b_hh ? b_hh[hidden + j] : 0.0f);
    const float rh2 = rh[2 * hidden + j] + (b_hh ? b_hh[2 * hidden + j] : 0.0f);
    const float rh3 = rh[3 * hidden + j] + (b_hh ? b_hh[3 * hidden + j] : 0.0f);
    const float i = recurrent_sigmoidf(gx[j] + rh0);
    const float f = recurrent_sigmoidf(gx[hidden + j] + rh1);
    const float g = tanhf(gx[2 * hidden + j] + rh2);
    const float o = recurrent_sigmoidf(gx[3 * hidden + j] + rh3);
    const int64_t h_idx = b * hidden + j;
    const float c_new = f * c_buf[h_idx] + i * g;
    const float h_new = o * tanhf(c_new);
    c_buf[h_idx] = c_new;
    h_buf[h_idx] = h_new;
    out[(b * steps + t) * hidden + j] = h_new;
}

template <ggml_type WeightType>
static void launch_gemv_step(cudaStream_t stream, dim3 grid, int threads, size_t smem_bytes,
                             bool use_smem_h, const void* w_hh, const float* h_buf,
                             const float* b_hh, float* rh_buf, int64_t hidden, int64_t gate_rows) {
    if (use_smem_h) {
        recurrent_gemv_step_kernel<WeightType, true><<<grid, threads, smem_bytes, stream>>>(
            w_hh, h_buf, b_hh, rh_buf, hidden, gate_rows);
    } else {
        recurrent_gemv_step_kernel<WeightType, false><<<grid, threads, 0, stream>>>(
            w_hh, h_buf, b_hh, rh_buf, hidden, gate_rows);
    }
}

static void dispatch_gemv_step(cudaStream_t stream, ggml_type wtype, dim3 grid, int threads,
                               size_t smem_bytes, bool use_smem_h, const void* w_hh,
                               const float* h_buf, const float* b_hh, float* rh_buf,
                               int64_t hidden, int64_t gate_rows) {
    switch (wtype) {
        case GGML_TYPE_F32:
            launch_gemv_step<GGML_TYPE_F32>(stream, grid, threads, smem_bytes, use_smem_h,
                                            w_hh, h_buf, b_hh, rh_buf, hidden, gate_rows);
            break;
        case GGML_TYPE_F16:
            launch_gemv_step<GGML_TYPE_F16>(stream, grid, threads, smem_bytes, use_smem_h,
                                            w_hh, h_buf, b_hh, rh_buf, hidden, gate_rows);
            break;
        case GGML_TYPE_BF16:
            launch_gemv_step<GGML_TYPE_BF16>(stream, grid, threads, smem_bytes, use_smem_h,
                                             w_hh, h_buf, b_hh, rh_buf, hidden, gate_rows);
            break;
        case GGML_TYPE_Q4_0:
            launch_gemv_step<GGML_TYPE_Q4_0>(stream, grid, threads, smem_bytes, use_smem_h,
                                             w_hh, h_buf, b_hh, rh_buf, hidden, gate_rows);
            break;
        case GGML_TYPE_Q8_0:
            launch_gemv_step<GGML_TYPE_Q8_0>(stream, grid, threads, smem_bytes, use_smem_h,
                                             w_hh, h_buf, b_hh, rh_buf, hidden, gate_rows);
            break;
        default:
            break;
    }
}

template <ggml_type WeightType>
static void dispatch_recurrence(cudaStream_t stream, bool lstm, unsigned int grid,
                                int threads, size_t shared_bytes, const float* gates_x,
                                const void* w_hh, const float* b_hh,
                                const float* h0, bool h0_batched,
                                const float* c0, bool c0_batched,
                                float* out, float* global_state, int64_t hidden, int64_t steps,
                                int32_t reverse) {
    if (lstm) {
        lstm_recurrence_kernel<WeightType><<<grid, threads, shared_bytes, stream>>>(
            gates_x, w_hh, b_hh, h0, h0_batched, c0, c0_batched, out, global_state,
            hidden, steps, reverse);
    } else {
        gru_recurrence_kernel<WeightType><<<grid, threads, shared_bytes, stream>>>(
            gates_x, w_hh, b_hh, h0, h0_batched, out, global_state, hidden, steps, reverse);
    }
}

static bool launch_recurrent(ggml_backend_t backend, ggml_tensor* node, bool lstm) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* w_ih = node->src[1];
    const ggml_tensor* w_hh = node->src[2];
    const ggml_tensor* b_ih = node->src[3];
    const ggml_tensor* b_hh = node->src[4];
    const ggml_tensor* h0 = node->src[5];
    const ggml_tensor* c0 = lstm ? node->src[6] : nullptr;
    ops_recurrent_params params;
    std::memcpy(&params, node->op_params, sizeof(params));

    const int64_t input_dim = x->ne[0];
    const int64_t steps = x->ne[1];
    const int64_t batch = x->ne[2];
    const int64_t total_steps = steps * batch;
    const int64_t hidden = w_hh->ne[0];
    const int64_t gate_rows = (lstm ? 4 : 3) * hidden;
    const bool h0_batched = h0 && h0->ne[1] > 1;
    const bool c0_batched = c0 && c0->ne[1] > 1;

    int device = ggml_ops_ext_bridge_cuda_get_device(backend);
    cudaStream_t stream = ggml_ops_ext_bridge_cuda_get_stream(backend);
    CUDA_CHECK(cudaSetDevice(device));

    ops_cuda_alloc<float> gates_x(stream);
    if (!gates_x.alloc((size_t)(total_steps * gate_rows))) {
        return false;
    }

    constexpr int threads = 256;
    const int64_t count = total_steps * gate_rows;
    const int blocks = (int)std::min<int64_t>((count + threads - 1) / threads, 4096);
    cublasHandle_t cublas = ggml_ops_ext_bridge_cuda_get_cublas(backend);
    ops_cuda_alloc<half> w_ih_half_buf(stream);
    ops_cuda_alloc<half> x_half_buf(stream);
    if (w_ih->type == GGML_TYPE_F32) {
        if (cublas) {
            CUBLAS_CHECK(cublasSetStream(cublas, stream));
            const float alpha = 1.0f;
            const float beta = 0.0f;
            CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                (int)gate_rows, (int)total_steps, (int)input_dim,
                &alpha,
                w_ih->data, CUDA_R_32F, (int)input_dim,
                x->data, CUDA_R_32F, (int)input_dim,
                &beta,
                gates_x.get(), CUDA_R_32F, (int)gate_rows,
                CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
            if (b_ih) {
                recurrent_add_bias_kernel<<<blocks, threads, 0, stream>>>(
                    gates_x.get(), (const float*)b_ih->data, total_steps, gate_rows);
            }
        } else {
            recurrent_project_inputs_kernel<<<blocks, threads, 0, stream>>>(
                (const float*)x->data, (const float*)w_ih->data,
                b_ih ? (const float*)b_ih->data : nullptr, gates_x.get(), input_dim, total_steps, gate_rows);
        }
    } else {
        const half* w_ih_half = prepare_weight_half(w_ih, input_dim, gate_rows, w_ih_half_buf, stream);
        if (!w_ih_half) {
            return false;
        }
        const int64_t x_count = input_dim * total_steps;
        if (!x_half_buf.alloc(static_cast<size_t>(x_count))) {
            return false;
        }
        const int x_blocks = static_cast<int>(std::min<int64_t>((x_count + threads - 1) / threads, 4096));
        recurrent_cast_f32_to_f16_kernel<<<x_blocks, threads, 0, stream>>>(
            static_cast<const float*>(x->data), x_half_buf.get(), x_count);
        if (cublas) {
            CUBLAS_CHECK(cublasSetStream(cublas, stream));
            const float alpha = 1.0f;
            const float beta = 0.0f;
            CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                (int)gate_rows, (int)total_steps, (int)input_dim,
                &alpha,
                w_ih_half, CUDA_R_16F, (int)input_dim,
                x_half_buf.get(), CUDA_R_16F, (int)input_dim,
                &beta,
                gates_x.get(), CUDA_R_32F, (int)gate_rows,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if (b_ih) {
                recurrent_add_bias_kernel<<<blocks, threads, 0, stream>>>(
                    gates_x.get(), (const float*)b_ih->data, total_steps, gate_rows);
            }
        } else {
            recurrent_project_inputs_f16_kernel<<<blocks, threads, 0, stream>>>(
                x_half_buf.get(), w_ih_half,
                b_ih ? (const float*)b_ih->data : nullptr, gates_x.get(), input_dim, total_steps, gate_rows);
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    const float* b_hh_ptr = b_hh ? static_cast<const float*>(b_hh->data) : nullptr;
    const float* h0_ptr = h0 ? static_cast<const float*>(h0->data) : nullptr;
    const float* c0_ptr = c0 ? static_cast<const float*>(c0->data) : nullptr;
    float* out_ptr = static_cast<float*>(node->data);
    ops_cuda_alloc<half> w_hh_half_buf(stream);

    // Narrow fast path: many small independent sequences saturate SMs with 1 block/sequence.
    if (batch >= 24 && hidden <= 256) {
        const int64_t state_per_batch = (lstm ? 2 : 1) * hidden + gate_rows;
        const size_t shared_bytes = static_cast<size_t>(state_per_batch) * sizeof(float);
        switch (w_hh->type) {
            case GGML_TYPE_F32:
                dispatch_recurrence<GGML_TYPE_F32>(stream, lstm, (unsigned)batch, threads, shared_bytes,
                                                   gates_x.get(), w_hh->data, b_hh_ptr, h0_ptr, h0_batched,
                                                   c0_ptr, c0_batched, out_ptr, nullptr, hidden,
                                                   steps, params.reverse);
                break;
            case GGML_TYPE_F16:
                dispatch_recurrence<GGML_TYPE_F16>(stream, lstm, (unsigned)batch, threads, shared_bytes,
                                                   gates_x.get(), w_hh->data, b_hh_ptr, h0_ptr, h0_batched,
                                                   c0_ptr, c0_batched, out_ptr, nullptr, hidden,
                                                   steps, params.reverse);
                break;
            case GGML_TYPE_BF16:
                dispatch_recurrence<GGML_TYPE_BF16>(stream, lstm, (unsigned)batch, threads, shared_bytes,
                                                    gates_x.get(), w_hh->data, b_hh_ptr, h0_ptr, h0_batched,
                                                    c0_ptr, c0_batched, out_ptr, nullptr, hidden,
                                                    steps, params.reverse);
                break;
            case GGML_TYPE_Q4_0:
                dispatch_recurrence<GGML_TYPE_Q4_0>(stream, lstm, (unsigned)batch, threads, shared_bytes,
                                                    gates_x.get(), w_hh->data, b_hh_ptr, h0_ptr, h0_batched,
                                                    c0_ptr, c0_batched, out_ptr, nullptr, hidden,
                                                    steps, params.reverse);
                break;
            case GGML_TYPE_Q8_0:
                dispatch_recurrence<GGML_TYPE_Q8_0>(stream, lstm, (unsigned)batch, threads, shared_bytes,
                                                    gates_x.get(), w_hh->data, b_hh_ptr, h0_ptr, h0_batched,
                                                    c0_ptr, c0_batched, out_ptr, nullptr, hidden,
                                                    steps, params.reverse);
                break;
            default: {
                const half* w_hh_half = prepare_weight_half(w_hh, hidden, gate_rows, w_hh_half_buf, stream);
                if (!w_hh_half) {
                    return false;
                }
                dispatch_recurrence<GGML_TYPE_F16>(stream, lstm, (unsigned)batch, threads, shared_bytes,
                                                   gates_x.get(), w_hh_half, b_hh_ptr, h0_ptr, h0_batched,
                                                   c0_ptr, c0_batched, out_ptr, nullptr, hidden,
                                                   steps, params.reverse);
                break;
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // General default path: multi-block recurrence across all hidden sizes, batches, and weight types.
    ops_cuda_alloc<float> h_buf(stream);
    ops_cuda_alloc<float> c_buf(stream);
    ops_cuda_alloc<float> rh_buf(stream);
    if (!h_buf.alloc(static_cast<size_t>(batch * hidden)) ||
        (lstm && !c_buf.alloc(static_cast<size_t>(batch * hidden))) ||
        !rh_buf.alloc(static_cast<size_t>(batch * gate_rows))) {
        return false;
    }
    const dim3 gate_grid(static_cast<unsigned int>((hidden + threads - 1) / threads),
                         static_cast<unsigned int>(batch));
    recurrent_init_state_kernel<<<gate_grid, threads, 0, stream>>>(
        h0_ptr, h0_batched, c0_ptr, c0_batched, h_buf.get(), lstm ? c_buf.get() : nullptr,
        hidden, batch);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    // F32 / batch==4: one warp per gate row reuses each weight across all four
    // sequences (the plain warp-per-row GEMV re-reads W_hh once per batch).
    if (batch == 4 && w_hh->type == GGML_TYPE_F32 && hidden <= 2048) {
        const dim3 batched_grid(static_cast<unsigned int>((gate_rows + 7) / 8));
        const size_t batched_smem = static_cast<size_t>(4 * hidden) * sizeof(float);
        for (int64_t step = 0; step < steps; ++step) {
            const int64_t t = params.reverse ? steps - 1 - step : step;
            recurrent_gemv_step_f32_batch4_kernel<true><<<batched_grid, threads, batched_smem, stream>>>(
                static_cast<const float*>(w_hh->data), h_buf.get(), b_hh_ptr, rh_buf.get(),
                hidden, gate_rows);
            if (lstm) {
                lstm_gate_update_kernel<<<gate_grid, threads, 0, stream>>>(
                    gates_x.get(), rh_buf.get(), nullptr, h_buf.get(), c_buf.get(), out_ptr,
                    hidden, steps, t);
            } else {
                gru_gate_update_kernel<<<gate_grid, threads, 0, stream>>>(
                    gates_x.get(), rh_buf.get(), nullptr, h_buf.get(), out_ptr,
                    hidden, steps, t);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    if (batch >= 4 && cublas != nullptr) {
        CUBLAS_CHECK(cublasSetStream(cublas, stream));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        if (w_hh->type == GGML_TYPE_F32) {
            for (int64_t step = 0; step < steps; ++step) {
                const int64_t t = params.reverse ? steps - 1 - step : step;
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    (int)gate_rows, (int)batch, (int)hidden,
                    &alpha,
                    w_hh->data, CUDA_R_32F, (int)hidden,
                    h_buf.get(), CUDA_R_32F, (int)hidden,
                    &beta,
                    rh_buf.get(), CUDA_R_32F, (int)gate_rows,
                    CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
                if (lstm) {
                    lstm_gate_update_kernel<<<gate_grid, threads, 0, stream>>>(
                        gates_x.get(), rh_buf.get(), b_hh_ptr, h_buf.get(), c_buf.get(), out_ptr,
                        hidden, steps, t);
                } else {
                    gru_gate_update_kernel<<<gate_grid, threads, 0, stream>>>(
                        gates_x.get(), rh_buf.get(), b_hh_ptr, h_buf.get(), out_ptr,
                        hidden, steps, t);
                }
            }
        } else {
            const half* w_hh_half = prepare_weight_half(w_hh, hidden, gate_rows, w_hh_half_buf, stream);
            if (!w_hh_half) {
                return false;
            }
            ops_cuda_alloc<half> h_half_buf(stream);
            const int64_t h_count = batch * hidden;
            if (!h_half_buf.alloc(static_cast<size_t>(h_count))) {
                return false;
            }
            const int h_blocks = static_cast<int>(std::min<int64_t>((h_count + threads - 1) / threads, 4096));
            for (int64_t step = 0; step < steps; ++step) {
                const int64_t t = params.reverse ? steps - 1 - step : step;
                recurrent_cast_f32_to_f16_kernel<<<h_blocks, threads, 0, stream>>>(
                    h_buf.get(), h_half_buf.get(), h_count);
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    (int)gate_rows, (int)batch, (int)hidden,
                    &alpha,
                    w_hh_half, CUDA_R_16F, (int)hidden,
                    h_half_buf.get(), CUDA_R_16F, (int)hidden,
                    &beta,
                    rh_buf.get(), CUDA_R_32F, (int)gate_rows,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                if (lstm) {
                    lstm_gate_update_kernel<<<gate_grid, threads, 0, stream>>>(
                        gates_x.get(), rh_buf.get(), b_hh_ptr, h_buf.get(), c_buf.get(), out_ptr,
                        hidden, steps, t);
                } else {
                    gru_gate_update_kernel<<<gate_grid, threads, 0, stream>>>(
                        gates_x.get(), rh_buf.get(), b_hh_ptr, h_buf.get(), out_ptr,
                        hidden, steps, t);
                }
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    ggml_type gemv_type = w_hh->type;
    const void* gemv_w_hh = w_hh->data;
    if (gemv_type != GGML_TYPE_F32 && gemv_type != GGML_TYPE_F16 &&
        gemv_type != GGML_TYPE_BF16 && gemv_type != GGML_TYPE_Q8_0) {
        const half* w_hh_half = prepare_weight_half(w_hh, hidden, gate_rows, w_hh_half_buf, stream);
        if (!w_hh_half) {
            return false;
        }
        gemv_type = GGML_TYPE_F16;
        gemv_w_hh = w_hh_half;
    }
    const bool use_smem_h = hidden <= 4096;
    const size_t gemv_smem = use_smem_h ? static_cast<size_t>(hidden) * sizeof(float) : 0;
    const dim3 gemv_grid(static_cast<unsigned int>((gate_rows + 7) / 8),
                         static_cast<unsigned int>(batch));
    for (int64_t step = 0; step < steps; ++step) {
        const int64_t t = params.reverse ? steps - 1 - step : step;
        dispatch_gemv_step(stream, gemv_type, gemv_grid, threads, gemv_smem, use_smem_h,
                           gemv_w_hh, h_buf.get(), b_hh_ptr, rh_buf.get(), hidden, gate_rows);
        if (lstm) {
            lstm_gate_update_kernel<<<gate_grid, threads, 0, stream>>>(
                gates_x.get(), rh_buf.get(), nullptr, h_buf.get(), c_buf.get(), out_ptr,
                hidden, steps, t);
        } else {
            gru_gate_update_kernel<<<gate_grid, threads, 0, stream>>>(
                gates_x.get(), rh_buf.get(), nullptr, h_buf.get(), out_ptr,
                hidden, steps, t);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool ggml_cuda_op_gru_entry(ggml_backend_t backend, struct ggml_tensor* node) {
    return launch_recurrent(backend, node, false);
}

bool ggml_cuda_op_lstm_entry(ggml_backend_t backend, struct ggml_tensor* node) {
    return launch_recurrent(backend, node, true);
}

} // namespace cuda
} // namespace ggml_ops_ext
