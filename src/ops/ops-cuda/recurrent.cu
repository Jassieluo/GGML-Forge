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
//   2. One block per batch sequence runs the sequential recurrence with h (and c
//      for LSTM) plus the per-step gate scratch in shared memory for hidden <= 1024,
//      or global-memory scratch for hidden > 1024. Warps cooperate on each gate
//      row dot product for coalesced w_hh reads.
//      F32/F16/BF16/Q8_0/Q4_0 read weight_hh directly with zero decode buffer.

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

template <ggml_type WeightType>
__device__ inline float recurrent_dot_row_warp(const void* w_hh, int64_t row, const float* h,
                                               int64_t hidden, int lane) {
    float sum = 0.0f;
    if constexpr (WeightType == GGML_TYPE_F32) {
        const float* w_row = static_cast<const float*>(w_hh) + row * hidden;
        for (int64_t j = lane; j < hidden; j += 32) {
            sum += __ldg(&w_row[j]) * h[j];
        }
    } else if constexpr (WeightType == GGML_TYPE_F16) {
        const half* w_row = static_cast<const half*>(w_hh) + row * hidden;
        for (int64_t j = lane; j < hidden; j += 32) {
            sum += __half2float(__ldg(&w_row[j])) * h[j];
        }
    } else if constexpr (WeightType == GGML_TYPE_BF16) {
        const uint16_t* w_row = static_cast<const uint16_t*>(w_hh) + row * hidden;
        for (int64_t j = lane; j < hidden; j += 32) {
            sum += recurrent_bf16_to_f32(__ldg(&w_row[j])) * h[j];
        }
    } else if constexpr (WeightType == GGML_TYPE_Q4_0) {
        const int64_t blocks_per_row = hidden / QK4_0;
        const block_q4_0* blocks = static_cast<const block_q4_0*>(w_hh) + row * blocks_per_row;
        for (int64_t bi = 0; bi < blocks_per_row; ++bi) {
            const block_q4_0& blk = blocks[bi];
            const uint8_t packed = __ldg(&blk.qs[lane & 15]);
            const int q = ((lane < 16) ? (packed & 0x0f) : (packed >> 4)) - 8;
            sum += __half2float(blk.d) * static_cast<float>(q) * h[bi * QK4_0 + lane];
        }
    } else if constexpr (WeightType == GGML_TYPE_Q8_0) {
        const int64_t blocks_per_row = hidden / QK8_0;
        const block_q8_0* blocks = static_cast<const block_q8_0*>(w_hh) + row * blocks_per_row;
        for (int64_t bi = 0; bi < blocks_per_row; ++bi) {
            const block_q8_0& blk = blocks[bi];
            sum += __half2float(blk.d) * static_cast<float>(__ldg(&blk.qs[lane])) *
                   h[bi * QK8_0 + lane];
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

    const int64_t state_per_batch = (lstm ? 2 : 1) * hidden + gate_rows;
    const bool use_global_state = hidden > 1024;
    const size_t shared_bytes = use_global_state ? 0 : static_cast<size_t>(state_per_batch) * sizeof(float);
    ops_cuda_alloc<float> global_state_buf(stream);
    if (use_global_state) {
        if (!global_state_buf.alloc(static_cast<size_t>(batch * state_per_batch))) {
            return false;
        }
    }
    float* global_state_ptr = use_global_state ? global_state_buf.get() : nullptr;
    const float* b_hh_ptr = b_hh ? static_cast<const float*>(b_hh->data) : nullptr;
    const float* h0_ptr = h0 ? static_cast<const float*>(h0->data) : nullptr;
    const float* c0_ptr = c0 ? static_cast<const float*>(c0->data) : nullptr;
    float* out_ptr = static_cast<float*>(node->data);
    ops_cuda_alloc<half> w_hh_half_buf(stream);
    switch (w_hh->type) {
        case GGML_TYPE_F32:
            dispatch_recurrence<GGML_TYPE_F32>(stream, lstm, (unsigned)batch, threads, shared_bytes,
                                               gates_x.get(), w_hh->data, b_hh_ptr, h0_ptr, h0_batched,
                                               c0_ptr, c0_batched, out_ptr, global_state_ptr, hidden,
                                               steps, params.reverse);
            break;
        case GGML_TYPE_F16:
            dispatch_recurrence<GGML_TYPE_F16>(stream, lstm, (unsigned)batch, threads, shared_bytes,
                                               gates_x.get(), w_hh->data, b_hh_ptr, h0_ptr, h0_batched,
                                               c0_ptr, c0_batched, out_ptr, global_state_ptr, hidden,
                                               steps, params.reverse);
            break;
        case GGML_TYPE_BF16:
            dispatch_recurrence<GGML_TYPE_BF16>(stream, lstm, (unsigned)batch, threads, shared_bytes,
                                                gates_x.get(), w_hh->data, b_hh_ptr, h0_ptr, h0_batched,
                                                c0_ptr, c0_batched, out_ptr, global_state_ptr, hidden,
                                                steps, params.reverse);
            break;
        case GGML_TYPE_Q4_0:
            dispatch_recurrence<GGML_TYPE_Q4_0>(stream, lstm, (unsigned)batch, threads, shared_bytes,
                                                gates_x.get(), w_hh->data, b_hh_ptr, h0_ptr, h0_batched,
                                                c0_ptr, c0_batched, out_ptr, global_state_ptr, hidden,
                                                steps, params.reverse);
            break;
        case GGML_TYPE_Q8_0:
            dispatch_recurrence<GGML_TYPE_Q8_0>(stream, lstm, (unsigned)batch, threads, shared_bytes,
                                                gates_x.get(), w_hh->data, b_hh_ptr, h0_ptr, h0_batched,
                                                c0_ptr, c0_batched, out_ptr, global_state_ptr, hidden,
                                                steps, params.reverse);
            break;
        default: {
            const half* w_hh_half = prepare_weight_half(w_hh, hidden, gate_rows, w_hh_half_buf, stream);
            if (!w_hh_half) {
                return false;
            }
            dispatch_recurrence<GGML_TYPE_F16>(stream, lstm, (unsigned)batch, threads, shared_bytes,
                                               gates_x.get(), w_hh_half, b_hh_ptr, h0_ptr, h0_batched,
                                               c0_ptr, c0_batched, out_ptr, global_state_ptr, hidden,
                                               steps, params.reverse);
            break;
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
