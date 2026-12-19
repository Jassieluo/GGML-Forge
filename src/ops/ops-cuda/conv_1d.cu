#include "ops_cuda_common.cuh"
#include "quantized_conv.cuh"

namespace ggml_ops_ext {
namespace cuda {

template <typename T>
__device__ inline float to_float(T val) {
    return (float)val;
}

#if defined(__CUDACC__)
__device__ inline float to_float(half val) {
    return __half2float(val);
}

__device__ inline float load_val(const void* ptr, int64_t idx, int type) {
    if (type == 0) { // GGML_TYPE_F32
        return ((const float*)ptr)[idx];
    } else { // GGML_TYPE_F16
        return __half2float(((const half*)ptr)[idx]);
    }
}

template <typename T>
__global__ void add_bias_1d_kernel(
    T* dst, const void* bias, int bias_type, int64_t ne0, int64_t ne1, int64_t ne2,
    size_t nb0, size_t nb1, size_t nb2
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = ne0 * ne1 * ne2;
    if (idx < total) {
        int64_t i0 = idx % ne0;
        int64_t tmp = idx / ne0;
        int64_t i1 = tmp % ne1; // channel
        int64_t i2 = tmp / ne1; // batch

        T* pdst = (T*)((char*)dst + i2*nb2 + i1*nb1 + i0*nb0);
        float b_val = load_val(bias, i1, bias_type);
        *pdst = (T)(to_float(*pdst) + b_val);
    }
}
#endif

template <typename T_in, typename T_out>
__global__ void im2col_1d_kernel_chunked(
    const T_in* x, T_out* data_col,
    int64_t C, int64_t W, int64_t OW, int64_t kW,
    int stride, int padding, int dilation,
    int64_t N,
    size_t nb_x0, size_t nb_x1, size_t nb_x2,
    int64_t ow_start, int64_t cur_chunk_size
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = N * C * kW * cur_chunk_size;
    if (idx < total) {
        int64_t ow_offset = idx % cur_chunk_size;
        int64_t tmp = idx / cur_chunk_size;
        int64_t ik = tmp % kW;
        tmp = tmp / kW;
        int64_t ic = tmp % C;
        int64_t n = tmp / C;

        int64_t ow = ow_start + ow_offset;
        int64_t iw = ow * stride - padding + ik * dilation;
        T_out val = 0.0f;
        if (iw >= 0 && iw < W) {
            const T_in* px = (const T_in*)((const char*)x + n * nb_x2 + ic * nb_x1 + iw * nb_x0);
            val = (T_out)to_float(*px);
        }
        data_col[n * (C * kW * cur_chunk_size) + (ic * kW + ik) * cur_chunk_size + ow_offset] = val;
    }
}

// Grouped chunked im2col: one launch covers every group. data_col layout is
// [n][group][k][chunk] (k = ic_local * kW + ik), matching a strided batched
// GEMM with strideA = C_in_group * kW * cur_chunk_size.
template <typename T_in, typename T_out>
__global__ void grouped_im2col_1d_kernel_chunked(
    const T_in* x, T_out* data_col,
    int64_t C_in, int64_t C_in_group, int64_t W, int64_t OW, int64_t kW,
    int stride, int padding, int dilation,
    int64_t N, int64_t groups,
    size_t nb_x0, size_t nb_x1, size_t nb_x2,
    int64_t ow_start, int64_t cur_chunk_size
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = N * C_in * kW * cur_chunk_size;
    if (idx < total) {
        int64_t ow_offset = idx % cur_chunk_size;
        int64_t tmp = idx / cur_chunk_size;
        int64_t ik = tmp % kW;
        tmp /= kW;
        int64_t ic = tmp % C_in;
        int64_t n = tmp / C_in;
        int64_t g = ic / C_in_group;
        int64_t ic_local = ic % C_in_group;

        int64_t ow = ow_start + ow_offset;
        int64_t iw = ow * stride - padding + ik * dilation;
        T_out val = 0.0f;
        if (iw >= 0 && iw < W) {
            const T_in* px = (const T_in*)((const char*)x + n * nb_x2 + ic * nb_x1 + iw * nb_x0);
            val = (T_out)to_float(*px);
        }
        data_col[((n * groups + g) * (C_in_group * kW) + ic_local * kW + ik) * cur_chunk_size +
                 ow_offset] = val;
    }
}

namespace {
__global__ void cast_half_to_float_kernel(const half* src, float* dst, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __half2float(src[idx]);
    }
}

__global__ void cast_float_to_half_kernel(const float* src, half* dst, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half(src[idx]);
    }
}

__global__ void cast_bf16_to_float_kernel(const unsigned short* src, float* dst, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __uint_as_float(((unsigned int)src[idx]) << 16);
    }
}

__global__ void cast_bf16_to_half_kernel(const unsigned short* src, half* dst, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half(__uint_as_float(((unsigned int)src[idx]) << 16));
    }
}

// Returns false for unsupported conversions — callers must fail the op rather
// than proceed with an unwritten destination buffer.
bool cast_tensor_cuda(const void* src, void* dst, ggml_type src_type, ggml_type dst_type, int64_t n, cudaStream_t stream) {
    const int block_size = 256;
    const int grid_size = (int)((n + block_size - 1) / block_size);
    if (src_type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F32) {
        cast_half_to_float_kernel<<<grid_size, block_size, 0, stream>>>((const half*)src, (float*)dst, n);
        return true;
    }
    if (src_type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
        cast_float_to_half_kernel<<<grid_size, block_size, 0, stream>>>((const float*)src, (half*)dst, n);
        return true;
    }
    if (src_type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32) {
        cast_bf16_to_float_kernel<<<grid_size, block_size, 0, stream>>>((const unsigned short*)src, (float*)dst, n);
        return true;
    }
    if (src_type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
        cast_bf16_to_half_kernel<<<grid_size, block_size, 0, stream>>>((const unsigned short*)src, (half*)dst, n);
        return true;
    }
    return false;
}
} // namespace

template <typename T>
__global__ void depthwise_conv_1d_kernel(
    const T* x, const T* w, T* dst,
    int64_t C, int64_t W, int64_t OW, int64_t kW,
    int stride, int padding, int dilation,
    int64_t N,
    size_t nb_x0, size_t nb_x1, size_t nb_x2,
    size_t nb_w0, size_t nb_w1,
    size_t nb_dst0, size_t nb_dst1, size_t nb_dst2
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = N * C * OW;
    if (idx < total) {
        int64_t ow = idx % OW;
        int64_t tmp = idx / OW;
        int64_t c = tmp % C;
        int64_t n = tmp / C;

        float sum = 0.0f;
        for (int64_t ik = 0; ik < kW; ++ik) {
            int64_t iw = ow * stride - padding + ik * dilation;
            if (iw >= 0 && iw < W) {
                const T* px = (const T*)((const char*)x + n * nb_x2 + c * nb_x1 + iw * nb_x0);
                const T* pw = (const T*)((const char*)w + c * nb_w1 + ik * nb_w0);
                sum += to_float(*px) * to_float(*pw);
            }
        }
        T* pdst = (T*)((char*)dst + n * nb_dst2 + c * nb_dst1 + ow * nb_dst0);
        *pdst = (T)sum;
    }
}

bool ggml_cuda_op_conv_1d(
    ggml_backend_t backend,
    struct ggml_tensor* w,
    struct ggml_tensor* x,
    struct ggml_tensor* bias,
    struct ggml_tensor* node,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    struct ggml_tensor* dst = node;
    int device = ggml_ops_ext_bridge_cuda_get_device(backend);
    cudaStream_t stream = (cudaStream_t)ggml_ops_ext_bridge_cuda_get_stream(backend);

    // Set CUDA device
    CUDA_CHECK(cudaSetDevice(device));

    ops_conv_weight_desc weight_desc = {};
    if (!ops_describe_conv_weight(GGML_OP_OPS_VIRT_CONV_1D, w, x, groups, weight_desc)) return false;
    const int64_t N = x->ne[2];
    const int64_t C = x->ne[1];
    const int64_t W = x->ne[0];
    const int64_t K = weight_desc.output_channels;
    const int64_t kW = weight_desc.kernel;
    const int64_t OW = dst->ne[0];

    const bool quantized_weight = ggml_is_quantized(w->type);
    const int64_t C_in_group = weight_desc.input_channels_per_group;
    const int64_t C_out_group = K / groups;
    const bool is_depthwise = (groups > 1 && C_in_group == 1 && K == groups);
    const int64_t w_len = ggml_nelements(w);
    const bool use_quant_gemm =
        quantized_weight && !is_depthwise &&
        C_in_group >= 16 && C_out_group >= 16 &&
        (OW >= 16 || (OW >= 4 && C_in_group >= 32 && C_out_group >= 32)) &&
        w_len <= 64LL * 1024LL * 1024LL;

    if (quantized_weight && !use_quant_gemm) {
        const int bias_type = bias && bias->type == GGML_TYPE_F16 ? 1 : 0;
        const int64_t total = N * K * OW;
        constexpr int block_size = 256;
        constexpr int time_tile = 8;
        constexpr int warps_per_block = block_size / 32;
        const bool use_cached_input = groups == 1 && C * time_tile <= 8192;
        const int64_t time_tiles = (OW + time_tile - 1) / time_tile;
        const int64_t channel_tiles = (K + warps_per_block - 1) / warps_per_block;
        // One warp per output element / one block per tile; keep the math in
        // int64 and refuse shapes whose grid would overflow the launch limit.
        const int64_t grid_size64 = (total * 32 + block_size - 1) / block_size;
        const int64_t cached_grid_size64 = N * channel_tiles * time_tiles;
        if (grid_size64 > INT32_MAX || cached_grid_size64 > INT32_MAX) return false;
        const int grid_size = static_cast<int>(grid_size64);
        const int cached_grid_size = static_cast<int>(cached_grid_size64);
        const size_t cached_shared_bytes = static_cast<size_t>(C * time_tile) * sizeof(float);
#define LAUNCH_DIRECT_QUANT_CONV(weight_type, value_type) \
        do { \
            if (use_cached_input) { \
                quantized_conv_1d_cached_input_kernel<weight_type, value_type, time_tile> \
                    <<<cached_grid_size, block_size, cached_shared_bytes, stream>>>( \
                        w->data, static_cast<const value_type*>(x->data), bias ? bias->data : nullptr, bias_type, \
                        static_cast<value_type*>(dst->data), W, OW, C, K, kW, N, stride, padding, dilation, \
                        x->nb[0], x->nb[1], x->nb[2], dst->nb[0], dst->nb[1], dst->nb[2]); \
            } else { \
                quantized_conv_1d_direct_kernel<weight_type, value_type><<<grid_size, block_size, 0, stream>>>( \
                    w->data, static_cast<const value_type*>(x->data), bias ? bias->data : nullptr, bias_type, \
                    static_cast<value_type*>(dst->data), W, OW, C, K, kW, N, stride, padding, dilation, groups, \
                    x->nb[0], x->nb[1], x->nb[2], dst->nb[0], dst->nb[1], dst->nb[2]); \
            } \
        } while (false)
#define DISPATCH_DIRECT_QUANT_CONV(value_type) \
        switch (w->type) { \
            case GGML_TYPE_Q4_0: LAUNCH_DIRECT_QUANT_CONV(GGML_TYPE_Q4_0, value_type); break; \
            case GGML_TYPE_Q4_1: LAUNCH_DIRECT_QUANT_CONV(GGML_TYPE_Q4_1, value_type); break; \
            case GGML_TYPE_Q5_0: LAUNCH_DIRECT_QUANT_CONV(GGML_TYPE_Q5_0, value_type); break; \
            case GGML_TYPE_Q5_1: LAUNCH_DIRECT_QUANT_CONV(GGML_TYPE_Q5_1, value_type); break; \
            case GGML_TYPE_Q8_0: LAUNCH_DIRECT_QUANT_CONV(GGML_TYPE_Q8_0, value_type); break; \
            case GGML_TYPE_Q2_K: LAUNCH_DIRECT_QUANT_CONV(GGML_TYPE_Q2_K, value_type); break; \
            case GGML_TYPE_Q3_K: LAUNCH_DIRECT_QUANT_CONV(GGML_TYPE_Q3_K, value_type); break; \
            case GGML_TYPE_Q4_K: LAUNCH_DIRECT_QUANT_CONV(GGML_TYPE_Q4_K, value_type); break; \
            case GGML_TYPE_Q5_K: LAUNCH_DIRECT_QUANT_CONV(GGML_TYPE_Q5_K, value_type); break; \
            case GGML_TYPE_Q6_K: LAUNCH_DIRECT_QUANT_CONV(GGML_TYPE_Q6_K, value_type); break; \
            case GGML_TYPE_IQ4_NL: LAUNCH_DIRECT_QUANT_CONV(GGML_TYPE_IQ4_NL, value_type); break; \
            case GGML_TYPE_IQ4_XS: LAUNCH_DIRECT_QUANT_CONV(GGML_TYPE_IQ4_XS, value_type); break; \
            case GGML_TYPE_MXFP4: LAUNCH_DIRECT_QUANT_CONV(GGML_TYPE_MXFP4, value_type); break; \
            default: return false; \
        }
        if (x->type == GGML_TYPE_F16) {
            DISPATCH_DIRECT_QUANT_CONV(half);
        } else {
            DISPATCH_DIRECT_QUANT_CONV(float);
        }
#undef DISPATCH_DIRECT_QUANT_CONV
#undef LAUNCH_DIRECT_QUANT_CONV
        return cudaGetLastError() == cudaSuccess;
    }

    ggml_type w_storage_type = w->type;
    const void* w_d = w->data;

    cudaDataType_t w_type = CUDA_R_32F;
    if (!quantized_weight) {
        if (w_storage_type == GGML_TYPE_F16) {
            w_type = CUDA_R_16F;
        } else if (w_storage_type == GGML_TYPE_BF16) {
            w_type = CUDA_R_16BF;
        } else if (w_storage_type != GGML_TYPE_F32) {
            return false;
        }
    }

    const void* x_d = x->data;
    void* dst_d = dst->data;
    size_t x_nb0 = x->nb[0];
    size_t x_nb1 = x->nb[1];
    size_t x_nb2 = x->nb[2];

    cudaDataType_t x_type = (x->type == GGML_TYPE_F16) ? CUDA_R_16F : CUDA_R_32F;
    cudaDataType_t dst_type = (dst->type == GGML_TYPE_F16) ? CUDA_R_16F : CUDA_R_32F;
    size_t dst_elem_size = (dst->type == GGML_TYPE_F16) ? sizeof(half) : sizeof(float);

    // Ensure weights have the same precision as activations (x->type) for cuBLAS
    const void* w_d_actual = w_d;
    cudaDataType_t w_type_actual = w_type;
    ops_cuda_alloc<float> w_f32_alloc(stream);
    ops_cuda_alloc<half> w_f16_alloc(stream);
    ops_cuda_alloc<half> x_f16_alloc(stream);

    if (use_quant_gemm) {
        const bool use_tiled_dq = (kW > 1 && kW <= 32);
        constexpr int dq_block = 256;
        const int64_t dq_col_blocks = (C_in_group + dq_block - 1) / dq_block;
        const int dq_grid = static_cast<int>(K * kW * dq_col_blocks);
        const int tiled_grid = static_cast<int>(K * ((C_in_group + 31) / 32));
        const dim3 tiled_block(32, 8);
#define LAUNCH_DEQUANT_CONV1D(weight_type, dst_t) \
        do { \
            if (use_tiled_dq) { \
                dequantize_conv_weight_tiled_kernel<weight_type, dst_t><<<tiled_grid, tiled_block, 0, stream>>>( \
                    w->data, static_cast<dst_t*>(dq_dst), C_in_group, kW, K); \
            } else { \
                dequantize_conv1d_weight_kernel<weight_type, dst_t><<<dq_grid, dq_block, 0, stream>>>( \
                    w->data, static_cast<dst_t*>(dq_dst), C_in_group, kW, K); \
            } \
        } while (false)
#define DISPATCH_DEQUANT_CONV1D(dst_t) \
        switch (w->type) { \
            case GGML_TYPE_Q4_0: LAUNCH_DEQUANT_CONV1D(GGML_TYPE_Q4_0, dst_t); break; \
            case GGML_TYPE_Q4_1: LAUNCH_DEQUANT_CONV1D(GGML_TYPE_Q4_1, dst_t); break; \
            case GGML_TYPE_Q5_0: LAUNCH_DEQUANT_CONV1D(GGML_TYPE_Q5_0, dst_t); break; \
            case GGML_TYPE_Q5_1: LAUNCH_DEQUANT_CONV1D(GGML_TYPE_Q5_1, dst_t); break; \
            case GGML_TYPE_Q8_0: LAUNCH_DEQUANT_CONV1D(GGML_TYPE_Q8_0, dst_t); break; \
            case GGML_TYPE_Q2_K: LAUNCH_DEQUANT_CONV1D(GGML_TYPE_Q2_K, dst_t); break; \
            case GGML_TYPE_Q3_K: LAUNCH_DEQUANT_CONV1D(GGML_TYPE_Q3_K, dst_t); break; \
            case GGML_TYPE_Q4_K: LAUNCH_DEQUANT_CONV1D(GGML_TYPE_Q4_K, dst_t); break; \
            case GGML_TYPE_Q5_K: LAUNCH_DEQUANT_CONV1D(GGML_TYPE_Q5_K, dst_t); break; \
            case GGML_TYPE_Q6_K: LAUNCH_DEQUANT_CONV1D(GGML_TYPE_Q6_K, dst_t); break; \
            case GGML_TYPE_IQ4_NL: LAUNCH_DEQUANT_CONV1D(GGML_TYPE_IQ4_NL, dst_t); break; \
            case GGML_TYPE_IQ4_XS: LAUNCH_DEQUANT_CONV1D(GGML_TYPE_IQ4_XS, dst_t); break; \
            case GGML_TYPE_MXFP4: LAUNCH_DEQUANT_CONV1D(GGML_TYPE_MXFP4, dst_t); break; \
            default: return false; \
        }
        if (x->type == GGML_TYPE_F16) {
            if (!w_f16_alloc.alloc(w_len)) return false;
            void* dq_dst = w_f16_alloc.get();
            DISPATCH_DEQUANT_CONV1D(half);
            w_d_actual = dq_dst;
            w_type_actual = CUDA_R_16F;
        } else if (x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) {
            // Dequantize the weight to F16 and cast the activation to F16 so
            // the GEMM runs on FP16 tensor cores instead of F32/TF32.
            if (!w_f16_alloc.alloc(w_len)) return false;
            void* dq_dst = w_f16_alloc.get();
            DISPATCH_DEQUANT_CONV1D(half);
            w_d_actual = dq_dst;
            w_type_actual = CUDA_R_16F;
            const int64_t x_len = ggml_nelements(x);
            if (!x_f16_alloc.alloc(x_len)) return false;
            if (!cast_tensor_cuda(x->data, x_f16_alloc.get(), GGML_TYPE_F32, GGML_TYPE_F16, x_len, stream)) return false;
            x_d = x_f16_alloc.get();
            x_type = CUDA_R_16F;
            x_nb0 = sizeof(half);
            x_nb1 = static_cast<size_t>(W) * sizeof(half);
            x_nb2 = static_cast<size_t>(W) * static_cast<size_t>(C) * sizeof(half);
        } else {
            if (!w_f32_alloc.alloc(w_len)) return false;
            void* dq_dst = w_f32_alloc.get();
            DISPATCH_DEQUANT_CONV1D(float);
            w_d_actual = dq_dst;
            w_type_actual = CUDA_R_32F;
        }
#undef DISPATCH_DEQUANT_CONV1D
#undef LAUNCH_DEQUANT_CONV1D
        if (cudaGetLastError() != cudaSuccess) return false;
    } else if (w_storage_type != x->type) {
        if (x->type == GGML_TYPE_F32) {
            if (!w_f32_alloc.alloc(w_len)) return false;
            if (!cast_tensor_cuda(w_d, w_f32_alloc.get(), w_storage_type, GGML_TYPE_F32, w_len, stream)) return false;
            w_d_actual = w_f32_alloc.get();
            w_type_actual = CUDA_R_32F;
        } else if (x->type == GGML_TYPE_F16) {
            if (!w_f16_alloc.alloc(w_len)) return false;
            if (!cast_tensor_cuda(w_d, w_f16_alloc.get(), w_storage_type, GGML_TYPE_F16, w_len, stream)) return false;
            w_d_actual = w_f16_alloc.get();
            w_type_actual = CUDA_R_16F;
        } else {
            return false;
        }
    }

    if (is_depthwise) {
        int64_t total_elements = N * C * OW;
        int block_size = 256;
        int grid_size = (total_elements + block_size - 1) / block_size;
        size_t w_actual_elem_size = (w_type_actual == CUDA_R_16F) ? sizeof(half) : sizeof(float);
        size_t w_stride0 = w_actual_elem_size;
        size_t w_stride2 = kW * w_actual_elem_size;

        if (x->type == GGML_TYPE_F16) {
            depthwise_conv_1d_kernel<<<grid_size, block_size, 0, stream>>>(
                (const half*)x_d, (const half*)w_d_actual, (half*)dst_d,
                C, W, OW, kW,
                stride, padding, dilation,
                N,
                x->nb[0], x->nb[1], x->nb[2],
                w_stride0, w_stride2,
                dst->nb[0], dst->nb[1], dst->nb[2]
            );
        } else {
            depthwise_conv_1d_kernel<<<grid_size, block_size, 0, stream>>>(
                (const float*)x_d, (const float*)w_d_actual, (float*)dst_d,
                C, W, OW, kW,
                stride, padding, dilation,
                N,
                x->nb[0], x->nb[1], x->nb[2],
                w_stride0, w_stride2,
                dst->nb[0], dst->nb[1], dst->nb[2]
            );
        }
        // Fall through to the shared bias pass below — an early return here
        // would silently drop the bias.
        if (cudaGetLastError() != cudaSuccess) return false;
    } else {
        // Get cuBLAS handle from backend context and set stream
        cublasHandle_t cublas = (cublasHandle_t)ggml_ops_ext_bridge_cuda_get_cublas(backend);
        CUBLAS_CHECK(cublasSetStream(cublas, stream));

        // The shortcut reads x and writes dst as packed [W, ch, N] buffers, so it
        // is only valid for contiguous tensors.
        bool is_1x1 = (kW == 1 && stride == 1 && padding == 0 && dilation == 1 && groups == 1 &&
                       ggml_is_contiguous(x) && ggml_is_contiguous(dst));
        const cublasComputeType_t gemm_compute =
            (quantized_weight || w_storage_type == GGML_TYPE_F16 ||
             w_storage_type == GGML_TYPE_BF16 || x->type == GGML_TYPE_F16)
                ? CUBLAS_COMPUTE_32F_FAST_TF32
                : CUBLAS_COMPUTE_32F;
        float alpha = 1.0f;
        float beta = 0.0f;

        if (is_1x1) {
            // 1x1 Convolution Shortcut using strided batched GEMM to write directly to swapped layout
            long long int strideA = C * OW;
            long long int strideB = 0;
            long long int strideC = K * OW;

            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas,
                CUBLAS_OP_N, CUBLAS_OP_N,
                OW, K, C,
                &alpha,
                x_d, x_type, OW, strideA,
                w_d_actual, w_type_actual, C, strideB,
                &beta,
                dst_d, dst_type, OW, strideC,
                N,
                gemm_compute,
                CUBLAS_GEMM_DEFAULT
            ));
        } else {
            // Chunked GEMM convolution to balance VRAM usage and speed
            const int64_t CHUNK_SIZE = 2048;
            const int64_t alloc_chunk = min(CHUNK_SIZE, OW);
            cudaDataType_t data_col_type = (x_type == CUDA_R_16F) ? CUDA_R_16F : CUDA_R_32F;
            size_t data_col_elem_size = (x_type == CUDA_R_16F) ? sizeof(half) : sizeof(float);
            
            int64_t C_in_group = C / groups;
            int64_t C_out_group = K / groups;

            if (groups == 1) {
            ops_cuda_alloc<uint8_t> data_col_alloc(stream);
            if (!data_col_alloc.alloc(N * C_in_group * kW * alloc_chunk * data_col_elem_size)) return false;
            void* data_col = data_col_alloc.get();
            size_t w_actual_elem_size = (w_type_actual == CUDA_R_16F) ? sizeof(half) : sizeof(float);
            size_t w_channel_stride_bytes = C_in_group * kW * w_actual_elem_size;

            for (int g = 0; g < groups; ++g) {
                const void* x_d_g = (const char*)x_d + g * C_in_group * x_nb1;
                const void* w_d_g = (const char*)w_d_actual + g * C_out_group * w_channel_stride_bytes;
                void* dst_d_g = (char*)dst_d + g * C_out_group * dst->nb[1];

                for (int64_t ow_start = 0; ow_start < OW; ow_start += CHUNK_SIZE) {
                    int64_t cur_chunk_size = min(CHUNK_SIZE, OW - ow_start);

                    // Launch chunked im2col kernel
                    int64_t total_elements = N * C_in_group * kW * cur_chunk_size;
                    int block_size = 256;
                    int grid_size = (total_elements + block_size - 1) / block_size;
                    
                    if (x_type == CUDA_R_16F) {
                        im2col_1d_kernel_chunked<half, half><<<grid_size, block_size, 0, stream>>>(
                            (const half*)x_d_g, (half*)data_col,
                            C_in_group, W, OW, kW,
                            stride, padding, dilation,
                            N,
                            x_nb0, x_nb1, x_nb2,
                            ow_start, cur_chunk_size
                        );
                    } else {
                        im2col_1d_kernel_chunked<float, float><<<grid_size, block_size, 0, stream>>>(
                            (const float*)x_d_g, (float*)data_col,
                            C_in_group, W, OW, kW,
                            stride, padding, dilation,
                            N,
                            x_nb0, x_nb1, x_nb2,
                            ow_start, cur_chunk_size
                        );
                    }

                    // Call cublasGemmStridedBatchedEx for all batch elements at once, writing directly to swapped layout
                    long long int strideA = C_in_group * kW * cur_chunk_size;
                    long long int strideB = 0;
                    long long int strideC = K * OW;


                    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                        cublas,
                        CUBLAS_OP_N, CUBLAS_OP_N,
                        cur_chunk_size, C_out_group, C_in_group * kW,
                        &alpha,
                        data_col, data_col_type, cur_chunk_size, strideA,
                        w_d_g, w_type_actual, C_in_group * kW, strideB,
                        &beta,
                        (char*)dst_d_g + ow_start * dst_elem_size, dst_type, OW, strideC,
                        N,
                        gemm_compute,
                        CUBLAS_GEMM_DEFAULT
                    ));
                }
            }
            } else {
                // Grouped path: one grouped im2col per chunk covers all groups
                // and one strided batched GEMM per batch covers all groups.
                const int64_t K_dim = C_in_group * kW;
                ops_cuda_alloc<uint8_t> data_col_alloc(stream);
                if (!data_col_alloc.alloc(N * groups * K_dim * alloc_chunk * data_col_elem_size)) return false;
                void* data_col = data_col_alloc.get();
                // Pedantic float math: the strided batched heuristic may
                // otherwise pick a TF32 path and lose ~1e-3 relative accuracy.
                const cublasComputeType_t grouped_compute = CUBLAS_COMPUTE_32F_PEDANTIC;

                for (int64_t ow_start = 0; ow_start < OW; ow_start += CHUNK_SIZE) {
                    int64_t cur_chunk_size = min(CHUNK_SIZE, OW - ow_start);

                    int64_t total_elements = N * C * kW * cur_chunk_size;
                    int block_size = 256;
                    int grid_size = (int)((total_elements + block_size - 1) / block_size);
                    if (x_type == CUDA_R_16F) {
                        grouped_im2col_1d_kernel_chunked<half, half><<<grid_size, block_size, 0, stream>>>(
                            (const half*)x_d, (half*)data_col,
                            C, C_in_group, W, OW, kW,
                            stride, padding, dilation,
                            N, groups,
                            x_nb0, x_nb1, x_nb2,
                            ow_start, cur_chunk_size
                        );
                    } else {
                        grouped_im2col_1d_kernel_chunked<float, float><<<grid_size, block_size, 0, stream>>>(
                            (const float*)x_d, (float*)data_col,
                            C, C_in_group, W, OW, kW,
                            stride, padding, dilation,
                            N, groups,
                            x_nb0, x_nb1, x_nb2,
                            ow_start, cur_chunk_size
                        );
                    }

                    long long int strideA = K_dim * cur_chunk_size;
                    long long int strideB = (long long int)C_out_group * K_dim;
                    long long int strideC = (long long int)C_out_group * OW;
                    for (int64_t n = 0; n < N; ++n) {
                        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                            cublas,
                            CUBLAS_OP_N, CUBLAS_OP_N,
                            cur_chunk_size, C_out_group, K_dim,
                            &alpha,
                            (const char*)data_col + n * groups * strideA * data_col_elem_size,
                            data_col_type, cur_chunk_size, strideA,
                            w_d_actual, w_type_actual, K_dim, strideB,
                            &beta,
                            (char*)dst_d + n * dst->nb[2] + ow_start * dst_elem_size,
                            dst_type, OW, strideC,
                            groups,
                            grouped_compute,
                            CUBLAS_GEMM_DEFAULT
                        ));
                    }
                }
            }
        }
    }
    if (bias != nullptr) {
        int bias_type = (bias->type == GGML_TYPE_F32) ? 0 : 1;
        int64_t total = dst->ne[0] * dst->ne[1] * dst->ne[2];
        int block_size = 256;
        int grid_size = (total + block_size - 1) / block_size;
        if (dst->type == GGML_TYPE_F32) {
            add_bias_1d_kernel<float><<<grid_size, block_size, 0, stream>>>(
                (float*)dst_d, bias->data, bias_type, dst->ne[0], dst->ne[1], dst->ne[2],
                dst->nb[0], dst->nb[1], dst->nb[2]
            );
        } else if (dst->type == GGML_TYPE_F16) {
            add_bias_1d_kernel<half><<<grid_size, block_size, 0, stream>>>(
                (half*)dst_d, bias->data, bias_type, dst->ne[0], dst->ne[1], dst->ne[2],
                dst->nb[0], dst->nb[1], dst->nb[2]
            );
        }
    }

    return cudaGetLastError() == cudaSuccess;
}

bool ggml_cuda_op_conv_1d_entry(ggml_backend_t backend, struct ggml_tensor* node) {
    ops_conv_1d_params params;
    if (!ops_extract_conv_1d_params(node, params)) {
        return false;
    }
    return ggml_cuda_op_conv_1d(backend, params.w, params.x, params.bias, node, params.stride, params.padding, params.dilation, params.groups);
}

} // namespace cuda
} // namespace ggml_ops_ext
