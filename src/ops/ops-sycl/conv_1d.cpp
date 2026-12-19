#include "ops/ops.h"
#include "ops_sycl.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "common.hpp" // From ggml-sycl
#include "quantized_conv.h"
#include <oneapi/mkl/blas.hpp>
#include <cstdio>
#include <cstring>
#include <algorithm>

namespace ggml_ops_ext {
namespace sycl {

// Kernel names for SYCL compilation
template <typename SrcT, typename DstT>
class CastKernel;

template <typename DstT>
class CastBf16Kernel;

template <typename DstT>
static void cast_bf16_to_tensor_sycl(::sycl::queue* q, const void* src, void* dst, int64_t n) {
    int64_t local_size = 256;
    int64_t global_size = ((n + local_size - 1) / local_size) * local_size;
    q->submit([&](::sycl::handler &cgh) {
        cgh.parallel_for<CastBf16Kernel<DstT>>(
            ::sycl::nd_range<1>(::sycl::range<1>(global_size), ::sycl::range<1>(local_size)),
            [=](::sycl::nd_item<1> item) {
                int64_t idx = item.get_global_id(0);
                if (idx < n) {
                    const uint32_t bits = static_cast<uint32_t>(static_cast<const uint16_t*>(src)[idx]) << 16;
                    ((DstT*)dst)[idx] = static_cast<DstT>(::sycl::bit_cast<float>(bits));
                }
            }
        );
    });
}

template <typename SrcT, typename DstT>
class PackWeightsKernel;

template <typename T_in, typename T_out>
class Im2ColKernel;

template <typename T_in, typename T_out>
class GroupedIm2ColKernel;

template <typename T_a, typename T_b, typename T_c>
class CustomGEMMKernel;

template <typename T_a, typename T_b, typename T_c>
class GroupedCustomGEMMKernel;

template <typename SrcT, typename DstT>
static void cast_tensor_sycl(::sycl::queue* q, const void* src, void* dst, int64_t n) {
    int64_t local_size = 256;
    int64_t global_size = ((n + local_size - 1) / local_size) * local_size;
    q->submit([&](::sycl::handler &cgh) {
        cgh.parallel_for<CastKernel<SrcT, DstT>>(
            ::sycl::nd_range<1>(::sycl::range<1>(global_size), ::sycl::range<1>(local_size)),
            [=](::sycl::nd_item<1> item) {
                int64_t idx = item.get_global_id(0);
                if (idx < n) {
                    ((DstT*)dst)[idx] = (DstT)((const SrcT*)src)[idx];
                }
            }
        );
    });
}

template <typename T>
class AddBiasKernel;

template <typename T>
static void add_bias_sycl(
    ::sycl::queue* q, T* dst, const void* bias, int bias_type, int64_t ne0, int64_t ne1, int64_t ne2,
    size_t nb0, size_t nb1, size_t nb2
) {
    int64_t total = ne0 * ne1 * ne2;
    int64_t local_size = 256;
    int64_t global_size = ((total + local_size - 1) / local_size) * local_size;

    q->submit([&](::sycl::handler &cgh) {
        cgh.parallel_for<AddBiasKernel<T>>(
            ::sycl::nd_range<1>(::sycl::range<1>(global_size), ::sycl::range<1>(local_size)),
            [=](::sycl::nd_item<1> item) {
                int64_t idx = item.get_global_id(0);
                if (idx < total) {
                    int64_t i0 = idx % ne0;
                    int64_t tmp = idx / ne0;
                    int64_t i1 = tmp % ne1; // channel
                    int64_t i2 = tmp / ne1; // batch

                    T* pdst = (T*)((char*)dst + i2*nb2 + i1*nb1 + i0*nb0);
                    float b_val = 0.0f;
                    if (bias_type == 0) { // GGML_TYPE_F32
                        b_val = ((const float*)bias)[i1];
                    } else { // GGML_TYPE_F16
                        b_val = (float)((const ::sycl::half*)bias)[i1];
                    }
                    *pdst = (T)((float)*pdst + b_val);
                }
            }
        );
    });
}

template <typename SrcT, typename DstT>
static void pack_weights_sycl(
    ::sycl::queue* q,
    const void* src,
    DstT* dst,
    int64_t kW, int64_t C_in_group, int64_t K,
    size_t nb0, size_t nb1, size_t nb2
) {
    const int64_t total = K * C_in_group * kW;
    constexpr int64_t local_size = 256;
    const int64_t global_size = ((total + local_size - 1) / local_size) * local_size;
    q->submit([&](::sycl::handler& cgh) {
        cgh.parallel_for<PackWeightsKernel<SrcT, DstT>>(
            ::sycl::nd_range<1>(::sycl::range<1>(global_size), ::sycl::range<1>(local_size)),
            [=](::sycl::nd_item<1> item) {
                const int64_t idx = item.get_global_id(0);
                if (idx >= total) return;
                const int64_t kw = idx % kW;
                const int64_t tmp = idx / kW;
                const int64_t ic = tmp % C_in_group;
                const int64_t oc = tmp / C_in_group;
                const auto* ptr = reinterpret_cast<const SrcT*>(
                    static_cast<const char*>(src) + oc * nb2 + ic * nb1 + kw * nb0);
                if constexpr (std::is_same_v<SrcT, uint16_t>) {
                    const uint32_t bits = static_cast<uint32_t>(*ptr) << 16;
                    dst[idx] = static_cast<DstT>(::sycl::bit_cast<float>(bits));
                } else {
                    dst[idx] = static_cast<DstT>(*ptr);
                }
            }
        );
    });
}

template <typename T>
class DepthwiseConv1DKernel;

template <typename T>
static void launch_depthwise_conv_1d_sycl(
    ::sycl::queue* q,
    const T* x,
    const T* w,
    T* dst,
    int64_t C,
    int64_t K,
    int64_t W,
    int64_t OW,
    int64_t kW,
    int stride,
    int padding,
    int dilation,
    int64_t N,
    size_t nb_x0,
    size_t nb_x1,
    size_t nb_x2,
    size_t nb_dst0,
    size_t nb_dst1,
    size_t nb_dst2
) {
    const int64_t total = N * K * OW;
    constexpr int64_t local_size = 256;
    const int64_t global_size = ((total + local_size - 1) / local_size) * local_size;
    const int64_t c_out_per_group = K / C;
    q->submit([&](::sycl::handler& cgh) {
        cgh.parallel_for<DepthwiseConv1DKernel<T>>(
            ::sycl::nd_range<1>(::sycl::range<1>(global_size), ::sycl::range<1>(local_size)),
            [=](::sycl::nd_item<1> item) {
                const int64_t idx = item.get_global_id(0);
                if (idx >= total) return;

                const int64_t ow = idx % OW;
                const int64_t tmp = idx / OW;
                const int64_t oc = tmp % K;
                const int64_t n = tmp / K;

                const int64_t ic = (c_out_per_group == 1) ? oc : (oc / c_out_per_group);
                const T* w_row = w + oc * kW;
                const char* x_base = reinterpret_cast<const char*>(x) + n * nb_x2 + ic * nb_x1;

                float sum = 0.0f;
                for (int64_t ik = 0; ik < kW; ++ik) {
                    const int64_t iw = ow * stride - padding + ik * dilation;
                    if (iw >= 0 && iw < W) {
                        const T* px = reinterpret_cast<const T*>(x_base + iw * nb_x0);
                        sum += static_cast<float>(*px) * static_cast<float>(w_row[ik]);
                    }
                }
                T* pdst = reinterpret_cast<T*>(
                    reinterpret_cast<char*>(dst) + n * nb_dst2 + oc * nb_dst1 + ow * nb_dst0);
                *pdst = static_cast<T>(sum);
            }
        );
    });
}

template <typename T>
static bool try_launch_conv1d_1x1_sycl(
    ::sycl::queue* q,
    const T* x,
    const T* w,
    T* dst,
    int64_t OW,
    int64_t C,
    int64_t K,
    int64_t N
) {
    if (OW < 4 || K < 16 || C < 16) {
        return false;
    }
    try {
        for (int64_t n = 0; n < N; ++n) {
            oneapi::mkl::blas::column_major::gemm(
                *q,
                oneapi::mkl::transpose::nontrans,
                oneapi::mkl::transpose::nontrans,
                OW, K, C,
                T(1), x + n * (OW * C), OW,
                w, C,
                T(0), dst + n * (OW * K), OW
            );
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

template <typename T_in, typename T_out, typename KernelName>
static void launch_im2col_1d_sycl(
    ::sycl::queue* q,
    const T_in* x, T_out* data_col,
    int64_t C, int64_t W, int64_t OW, int64_t kW,
    int stride, int padding, int dilation,
    int64_t N,
    size_t nb_x0, size_t nb_x1, size_t nb_x2,
    int64_t ow_start, int64_t cur_chunk_size
) {
    int64_t K_dim = C * kW;
    int64_t total = N * cur_chunk_size * K_dim;
    int64_t local_size = 256;
    int64_t global_size = ((total + local_size - 1) / local_size) * local_size;
    q->submit([&](::sycl::handler &cgh) {
        cgh.parallel_for<KernelName>(
            ::sycl::nd_range<1>(::sycl::range<1>(global_size), ::sycl::range<1>(local_size)),
            [=](::sycl::nd_item<1> item) {
                int64_t idx = item.get_global_id(0);
                if (idx >= total) return;

                int64_t k = idx % K_dim;
                int64_t tmp = idx / K_dim;
                int64_t ow_offset = tmp % cur_chunk_size;
                int64_t n = tmp / cur_chunk_size;

                int64_t ic = k / kW;
                int64_t ik = k % kW;

                int64_t ow = ow_start + ow_offset;
                int64_t iw = ow * stride - padding + ik * dilation;
                T_out val = 0.0f;
                if (iw >= 0 && iw < W) {
                    const T_in* px = (const T_in*)((const char*)x + n * nb_x2 + ic * nb_x1 + iw * nb_x0);
                    val = (T_out)(float)*px;
                }
                data_col[n * (cur_chunk_size * K_dim) + ow_offset * K_dim + k] = val;
            }
        );
    });
}

template <typename T_a, typename T_b, typename T_c>
static void launch_custom_gemm_sycl(
    ::sycl::queue* q,
    int64_t M, int64_t N, int64_t K_dim,
    const T_a* a,
    const T_b* b,
    T_c* c,
    int64_t ldc
) {
    constexpr int BLOCK_SIZE = 16;

    int64_t global_size_x = ((M + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
    int64_t global_size_y = ((N + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;

    q->submit([&](::sycl::handler &cgh) {
        ::sycl::local_accessor<float, 2> tile_a(::sycl::range<2>(BLOCK_SIZE, BLOCK_SIZE), cgh);
        ::sycl::local_accessor<float, 2> tile_b(::sycl::range<2>(BLOCK_SIZE, BLOCK_SIZE), cgh);

        cgh.parallel_for<CustomGEMMKernel<T_a, T_b, T_c>>(
            ::sycl::nd_range<2>(
                ::sycl::range<2>(global_size_x, global_size_y),
                ::sycl::range<2>(BLOCK_SIZE, BLOCK_SIZE)
            ),
            [=](::sycl::nd_item<2> item) {
                int64_t row = item.get_global_id(0);
                int64_t col = item.get_global_id(1);

                int tx = item.get_local_id(0);
                int ty = item.get_local_id(1);

                float sum = 0.0f;

                for (int64_t t = 0; t < (K_dim + BLOCK_SIZE - 1) / BLOCK_SIZE; ++t) {
                    int64_t a_col = t * BLOCK_SIZE + ty;
                    if (row < M && a_col < K_dim) {
                        tile_a[tx][ty] = (float)a[row * K_dim + a_col];
                    } else {
                        tile_a[tx][ty] = 0.0f;
                    }

                    int64_t b_row = t * BLOCK_SIZE + tx;
                    if (b_row < K_dim && col < N) {
                        tile_b[tx][ty] = (float)b[col * K_dim + b_row];
                    } else {
                        tile_b[tx][ty] = 0.0f;
                    }

                    item.barrier(::sycl::access::fence_space::local_space);

                    #pragma unroll
                    for (int k = 0; k < BLOCK_SIZE; ++k) {
                        sum += tile_a[tx][k] * tile_b[k][ty];
                    }

                    item.barrier(::sycl::access::fence_space::local_space);
                }

                if (row < M && col < N) {
                    c[col * ldc + row] = (T_c)sum;
                }
            }
        );
    });
}

template <typename T>
static void launch_gemm_sycl(
    ::sycl::queue* q,
    int64_t M, int64_t N, int64_t K_dim,
    const T* a,
    const T* b,
    T* c,
    int64_t ldc
) {
    // A is row-major [M, K_dim] and B is row-major [N, K_dim] (GGML's [kW, C_in_group, K]
    // layout and the direct output of dequantize_conv_weight_*). Viewing both as column-major
    // yields A_col[K_dim, M] and B_col[K_dim, N], so A_col^T * B_col writes directly to C.
    if (M >= 4 && N >= 16 && K_dim >= 16) {
        try {
            oneapi::mkl::blas::column_major::gemm(
                *q,
                oneapi::mkl::transpose::trans,
                oneapi::mkl::transpose::nontrans,
                M, N, K_dim,
                T(1), a, K_dim,
                b, K_dim,
                T(0), c, ldc
            );
            return;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ops-sycl] oneMKL Conv1D GEMM unavailable, using tiled kernel: %s\n", e.what());
        }
    }

    launch_custom_gemm_sycl<T, T, T>(q, M, N, K_dim, a, b, c, ldc);
}

// Grouped chunked im2col: one submission covers every group. data_col is
// layout [n][group][ow][k] with k = ic_local * kW + ik, matching the
// column-major transposed-A view of the strided batched GEMM below.
template <typename T_in, typename T_out>
static void launch_grouped_im2col_1d_sycl(
    ::sycl::queue* q,
    const T_in* x, T_out* data_col,
    int64_t C_in, int64_t C_in_group, int64_t W, int64_t OW, int64_t kW,
    int stride, int padding, int dilation,
    int64_t N, int64_t groups,
    size_t nb_x0, size_t nb_x1, size_t nb_x2,
    int64_t ow_start, int64_t cur_chunk_size
) {
    const int64_t K_dim = C_in_group * kW;
    const int64_t total = N * groups * cur_chunk_size * K_dim;
    constexpr int64_t local_size = 256;
    const int64_t global_size = ((total + local_size - 1) / local_size) * local_size;
    q->submit([&](::sycl::handler& cgh) {
        cgh.parallel_for<GroupedIm2ColKernel<T_in, T_out>>(
            ::sycl::nd_range<1>(::sycl::range<1>(global_size), ::sycl::range<1>(local_size)),
            [=](::sycl::nd_item<1> item) {
                const int64_t idx = item.get_global_id(0);
                if (idx >= total) return;

                const int64_t k = idx % K_dim;
                int64_t tmp = idx / K_dim;
                const int64_t ow_offset = tmp % cur_chunk_size;
                tmp /= cur_chunk_size;
                const int64_t g = tmp % groups;
                const int64_t n = tmp / groups;

                const int64_t ic_local = k / kW;
                const int64_t ik = k % kW;
                const int64_t ic = g * C_in_group + ic_local;

                const int64_t ow = ow_start + ow_offset;
                const int64_t iw = ow * stride - padding + ik * dilation;
                T_out val = 0.0f;
                if (iw >= 0 && iw < W) {
                    const T_in* px = (const T_in*)((const char*)x + n * nb_x2 + ic * nb_x1 + iw * nb_x0);
                    val = (T_out)(float)*px;
                }
                data_col[((n * groups + g) * cur_chunk_size + ow_offset) * K_dim + k] = val;
            });
    });
}

// Fallback grouped GEMM in a single kernel: one work-item per (group, row,
// column); used for small shapes where oneMKL batched GEMM is not worthwhile
// and when the oneMKL call throws.
template <typename T_a, typename T_b, typename T_c>
static void launch_grouped_custom_gemm_sycl(
    ::sycl::queue* q,
    int64_t M, int64_t N, int64_t K_dim,
    const T_a* a, const T_b* b, T_c* c, int64_t ldc,
    int64_t batch, int64_t stride_a, int64_t stride_b, int64_t stride_c
) {
    const int64_t total = batch * M * N;
    constexpr int64_t local_size = 256;
    const int64_t global_size = ((total + local_size - 1) / local_size) * local_size;
    q->submit([&](::sycl::handler& cgh) {
        cgh.parallel_for<GroupedCustomGEMMKernel<T_a, T_b, T_c>>(
            ::sycl::nd_range<1>(::sycl::range<1>(global_size), ::sycl::range<1>(local_size)),
            [=](::sycl::nd_item<1> item) {
                const int64_t idx = item.get_global_id(0);
                if (idx >= total) return;
                const int64_t col = idx % N;
                int64_t tmp = idx / N;
                const int64_t row = tmp % M;
                const int64_t bi = tmp / M;
                const T_a* a_b = a + bi * stride_a;
                const T_b* b_b = b + bi * stride_b;
                T_c* c_b = c + bi * stride_c;
                float sum = 0.0f;
                for (int64_t k = 0; k < K_dim; ++k) {
                    sum += static_cast<float>(a_b[row * K_dim + k]) *
                           static_cast<float>(b_b[col * K_dim + k]);
                }
                c_b[col * ldc + row] = static_cast<T_c>(sum);
            });
    });
}

// Strided batched GEMM covering all groups of one batch n: oneMKL
// gemm_batch when the shape is large enough, otherwise (or on exception) the
// single-kernel grouped custom GEMM.
template <typename T>
static bool launch_gemm_batched_sycl(
    ::sycl::queue* q,
    int64_t M, int64_t N, int64_t K_dim,
    const T* a, const T* b, T* c, int64_t ldc,
    int64_t batch, int64_t stride_a, int64_t stride_b, int64_t stride_c
) {
    if (M >= 4 && N >= 16 && K_dim >= 16) {
        try {
            oneapi::mkl::blas::column_major::gemm_batch(
                *q,
                oneapi::mkl::transpose::trans,
                oneapi::mkl::transpose::nontrans,
                M, N, K_dim,
                T(1), a, K_dim, stride_a,
                b, K_dim, stride_b,
                T(0), c, ldc, stride_c,
                batch
            );
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ops-sycl] oneMKL Conv1D batched GEMM unavailable, using grouped tiled kernel: %s\n", e.what());
        }
    }
    launch_grouped_custom_gemm_sycl<T, T, T>(q, M, N, K_dim, a, b, c, ldc,
                                             batch, stride_a, stride_b, stride_c);
    return true;
}

bool ggml_sycl_op_conv_1d(
    ggml_backend_t backend,
    struct ggml_tensor* w,
    struct ggml_tensor* x,
    struct ggml_tensor* bias,
    struct ggml_tensor* dst,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    ::sycl::queue* q = (::sycl::queue*)ggml_ops_ext_bridge_sycl_get_queue(backend);
    if (!q) return false;

    int64_t N = x->ne[2];
    int64_t C = x->ne[1];
    int64_t W = x->ne[0];
    ops_conv_weight_desc weight_desc = {};
    if (!ops_describe_conv_weight(GGML_OP_OPS_VIRT_CONV_1D, w, x, groups, weight_desc)) return false;
    int64_t K = weight_desc.output_channels;
    int64_t kW = weight_desc.kernel;
    int64_t OW = dst->ne[0];

    const void* w_d = w->data;
    const void* x_d = x->data;
    void* dst_d = dst->data;

    size_t dst_elem_size = (dst->type == GGML_TYPE_F16) ? sizeof(::sycl::half) : sizeof(float);

    int64_t C_in_group = C / groups;
    int64_t C_out_group = K / groups;
    const int64_t w_len = ggml_nelements(w);
    const bool quantized_weight = ggml_is_quantized(w->type);
    const bool use_quant_gemm =
        quantized_weight &&
        C_in_group >= 16 && C_out_group >= 16 &&
        (OW >= 16 || (OW >= 4 && C_in_group >= 32 && C_out_group >= 32)) &&
        w_len <= 64LL * 1024LL * 1024LL;

    if (quantized_weight && !use_quant_gemm) {
        const int bias_type = bias && bias->type == GGML_TYPE_F16 ? 1 : 0;
#define LAUNCH_DIRECT_QUANT_CONV_SYCL(weight_type, value_type) \
        launch_quantized_conv_1d_direct_sycl<weight_type, value_type>( \
            q, w->data, static_cast<const value_type*>(x->data), bias ? bias->data : nullptr, bias_type, \
            static_cast<value_type*>(dst->data), W, OW, C, K, kW, N, stride, padding, dilation, groups, \
            x->nb[0], x->nb[1], x->nb[2], dst->nb[0], dst->nb[1], dst->nb[2])
#define DISPATCH_DIRECT_QUANT_CONV_SYCL(value_type) \
        switch (w->type) { \
            case GGML_TYPE_Q4_0: LAUNCH_DIRECT_QUANT_CONV_SYCL(GGML_TYPE_Q4_0, value_type); break; \
            case GGML_TYPE_Q4_1: LAUNCH_DIRECT_QUANT_CONV_SYCL(GGML_TYPE_Q4_1, value_type); break; \
            case GGML_TYPE_Q5_0: LAUNCH_DIRECT_QUANT_CONV_SYCL(GGML_TYPE_Q5_0, value_type); break; \
            case GGML_TYPE_Q5_1: LAUNCH_DIRECT_QUANT_CONV_SYCL(GGML_TYPE_Q5_1, value_type); break; \
            case GGML_TYPE_Q8_0: LAUNCH_DIRECT_QUANT_CONV_SYCL(GGML_TYPE_Q8_0, value_type); break; \
            case GGML_TYPE_Q2_K: LAUNCH_DIRECT_QUANT_CONV_SYCL(GGML_TYPE_Q2_K, value_type); break; \
            case GGML_TYPE_Q3_K: LAUNCH_DIRECT_QUANT_CONV_SYCL(GGML_TYPE_Q3_K, value_type); break; \
            case GGML_TYPE_Q4_K: LAUNCH_DIRECT_QUANT_CONV_SYCL(GGML_TYPE_Q4_K, value_type); break; \
            case GGML_TYPE_Q5_K: LAUNCH_DIRECT_QUANT_CONV_SYCL(GGML_TYPE_Q5_K, value_type); break; \
            case GGML_TYPE_Q6_K: LAUNCH_DIRECT_QUANT_CONV_SYCL(GGML_TYPE_Q6_K, value_type); break; \
            case GGML_TYPE_IQ4_NL: LAUNCH_DIRECT_QUANT_CONV_SYCL(GGML_TYPE_IQ4_NL, value_type); break; \
            case GGML_TYPE_IQ4_XS: LAUNCH_DIRECT_QUANT_CONV_SYCL(GGML_TYPE_IQ4_XS, value_type); break; \
            case GGML_TYPE_MXFP4: LAUNCH_DIRECT_QUANT_CONV_SYCL(GGML_TYPE_MXFP4, value_type); break; \
            default: return false; \
        }
        if (x->type == GGML_TYPE_F16) {
            DISPATCH_DIRECT_QUANT_CONV_SYCL(::sycl::half);
        } else {
            DISPATCH_DIRECT_QUANT_CONV_SYCL(float);
        }
#undef DISPATCH_DIRECT_QUANT_CONV_SYCL
#undef LAUNCH_DIRECT_QUANT_CONV_SYCL
        return true;
    }

    const void* w_d_actual = nullptr;
    ops_sycl_pool_alloc<float> transposed_w_f32(backend);
    ops_sycl_pool_alloc<::sycl::half> transposed_w_f16(backend);
    ops_sycl_pool_alloc<float> converted_w_f32(backend);
    ops_sycl_pool_alloc<::sycl::half> converted_w_f16(backend);

    if (use_quant_gemm) {
        const bool use_tiled_dq = (kW > 1 && kW <= 32);
#define LAUNCH_DEQUANT_CONV1D_SYCL(weight_type, dst_t) \
        do { \
            if (use_tiled_dq) { \
                launch_dequantize_conv_weight_tiled_sycl<weight_type, dst_t>( \
                    q, w->data, dq_dst, C_in_group, kW, K); \
            } else { \
                launch_dequantize_conv_weight_coalesced_sycl<weight_type, dst_t>( \
                    q, w->data, dq_dst, C_in_group, kW, K); \
            } \
        } while (false)
#define DISPATCH_DEQUANT_CONV1D_SYCL(dst_t) \
        switch (w->type) { \
            case GGML_TYPE_Q4_0: LAUNCH_DEQUANT_CONV1D_SYCL(GGML_TYPE_Q4_0, dst_t); break; \
            case GGML_TYPE_Q4_1: LAUNCH_DEQUANT_CONV1D_SYCL(GGML_TYPE_Q4_1, dst_t); break; \
            case GGML_TYPE_Q5_0: LAUNCH_DEQUANT_CONV1D_SYCL(GGML_TYPE_Q5_0, dst_t); break; \
            case GGML_TYPE_Q5_1: LAUNCH_DEQUANT_CONV1D_SYCL(GGML_TYPE_Q5_1, dst_t); break; \
            case GGML_TYPE_Q8_0: LAUNCH_DEQUANT_CONV1D_SYCL(GGML_TYPE_Q8_0, dst_t); break; \
            case GGML_TYPE_Q2_K: LAUNCH_DEQUANT_CONV1D_SYCL(GGML_TYPE_Q2_K, dst_t); break; \
            case GGML_TYPE_Q3_K: LAUNCH_DEQUANT_CONV1D_SYCL(GGML_TYPE_Q3_K, dst_t); break; \
            case GGML_TYPE_Q4_K: LAUNCH_DEQUANT_CONV1D_SYCL(GGML_TYPE_Q4_K, dst_t); break; \
            case GGML_TYPE_Q5_K: LAUNCH_DEQUANT_CONV1D_SYCL(GGML_TYPE_Q5_K, dst_t); break; \
            case GGML_TYPE_Q6_K: LAUNCH_DEQUANT_CONV1D_SYCL(GGML_TYPE_Q6_K, dst_t); break; \
            case GGML_TYPE_IQ4_NL: LAUNCH_DEQUANT_CONV1D_SYCL(GGML_TYPE_IQ4_NL, dst_t); break; \
            case GGML_TYPE_IQ4_XS: LAUNCH_DEQUANT_CONV1D_SYCL(GGML_TYPE_IQ4_XS, dst_t); break; \
            case GGML_TYPE_MXFP4: LAUNCH_DEQUANT_CONV1D_SYCL(GGML_TYPE_MXFP4, dst_t); break; \
            default: return false; \
        }
        if (x->type == GGML_TYPE_F32) {
            if (!transposed_w_f32.alloc(w_len)) return false;
            float* dq_dst = transposed_w_f32.get();
            DISPATCH_DEQUANT_CONV1D_SYCL(float);
            w_d_actual = dq_dst;
        } else {
            if (!transposed_w_f16.alloc(w_len)) return false;
            ::sycl::half* dq_dst = transposed_w_f16.get();
            DISPATCH_DEQUANT_CONV1D_SYCL(::sycl::half);
            w_d_actual = dq_dst;
        }
#undef DISPATCH_DEQUANT_CONV1D_SYCL
#undef LAUNCH_DEQUANT_CONV1D_SYCL
    } else if (ggml_is_contiguous(w)) {
        if (w->type == x->type) {
            w_d_actual = w_d;
        } else if (x->type == GGML_TYPE_F32) {
            if (!converted_w_f32.alloc(w_len)) return false;
            if (w->type == GGML_TYPE_F16) {
                cast_tensor_sycl<::sycl::half, float>(q, w_d, converted_w_f32.get(), w_len);
            } else if (w->type == GGML_TYPE_BF16) {
                cast_bf16_to_tensor_sycl<float>(q, w_d, converted_w_f32.get(), w_len);
            } else {
                return false;
            }
            w_d_actual = converted_w_f32.get();
        } else {
            if (!converted_w_f16.alloc(w_len)) return false;
            if (w->type == GGML_TYPE_F32) {
                cast_tensor_sycl<float, ::sycl::half>(q, w_d, converted_w_f16.get(), w_len);
            } else if (w->type == GGML_TYPE_BF16) {
                cast_bf16_to_tensor_sycl<::sycl::half>(q, w_d, converted_w_f16.get(), w_len);
            } else {
                return false;
            }
            w_d_actual = converted_w_f16.get();
        }
    } else if (x->type == GGML_TYPE_F32) {
        if (!transposed_w_f32.alloc(w_len)) return false;
        if (w->type == GGML_TYPE_F16) {
            pack_weights_sycl<::sycl::half, float>(q, w_d, transposed_w_f32.get(), kW, C_in_group, K, w->nb[0], w->nb[1], w->nb[2]);
        } else if (w->type == GGML_TYPE_BF16) {
            pack_weights_sycl<uint16_t, float>(q, w_d, transposed_w_f32.get(), kW, C_in_group, K, w->nb[0], w->nb[1], w->nb[2]);
        } else {
            pack_weights_sycl<float, float>(q, w_d, transposed_w_f32.get(), kW, C_in_group, K, w->nb[0], w->nb[1], w->nb[2]);
        }
        w_d_actual = transposed_w_f32.get();
    } else {
        if (!transposed_w_f16.alloc(w_len)) return false;
        if (w->type == GGML_TYPE_F32) {
            pack_weights_sycl<float, ::sycl::half>(q, w_d, transposed_w_f16.get(), kW, C_in_group, K, w->nb[0], w->nb[1], w->nb[2]);
        } else if (w->type == GGML_TYPE_BF16) {
            pack_weights_sycl<uint16_t, ::sycl::half>(q, w_d, transposed_w_f16.get(), kW, C_in_group, K, w->nb[0], w->nb[1], w->nb[2]);
        } else {
            pack_weights_sycl<::sycl::half, ::sycl::half>(q, w_d, transposed_w_f16.get(), kW, C_in_group, K, w->nb[0], w->nb[1], w->nb[2]);
        }
        w_d_actual = transposed_w_f16.get();
    }

    const bool is_depthwise = (C_in_group == 1 && groups == C && C_out_group >= 1);
    const bool is_1x1 = (kW == 1 && stride == 1 && padding == 0 && dilation == 1 && groups == 1 &&
                         ggml_is_contiguous(x) && ggml_is_contiguous(dst));

    bool computed = false;
    if (is_depthwise) {
        if (x->type == GGML_TYPE_F16) {
            launch_depthwise_conv_1d_sycl<::sycl::half>(
                q, (const ::sycl::half*)x_d, (const ::sycl::half*)w_d_actual, (::sycl::half*)dst_d,
                C, K, W, OW, kW, stride, padding, dilation, N,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]
            );
        } else {
            launch_depthwise_conv_1d_sycl<float>(
                q, (const float*)x_d, (const float*)w_d_actual, (float*)dst_d,
                C, K, W, OW, kW, stride, padding, dilation, N,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]
            );
        }
        computed = true;
    } else if (is_1x1) {
        if (x->type == GGML_TYPE_F16) {
            computed = try_launch_conv1d_1x1_sycl<::sycl::half>(
                q, (const ::sycl::half*)x_d, (const ::sycl::half*)w_d_actual, (::sycl::half*)dst_d,
                OW, C, K, N
            );
        } else {
            computed = try_launch_conv1d_1x1_sycl<float>(
                q, (const float*)x_d, (const float*)w_d_actual, (float*)dst_d,
                OW, C, K, N
            );
        }
    }

    if (!computed) {
        const int64_t CHUNK_SIZE = 2048;
        if (groups == 1) {
            int64_t cur_chunk_size = std::min(CHUNK_SIZE, OW);
            size_t workspace_size = N * C_in_group * kW * cur_chunk_size;

            ops_sycl_pool_alloc<float> data_col_f32(backend);
            ops_sycl_pool_alloc<::sycl::half> data_col_f16(backend);
            void* data_col = nullptr;

            if (x->type == GGML_TYPE_F16) {
                if (!data_col_f16.alloc(workspace_size)) return false;
                data_col = data_col_f16.get();
            } else {
                if (!data_col_f32.alloc(workspace_size)) return false;
                data_col = data_col_f32.get();
            }

            size_t w_actual_elem_size = (x->type == GGML_TYPE_F16) ? sizeof(::sycl::half) : sizeof(float);
            size_t w_channel_stride_bytes = C_in_group * kW * w_actual_elem_size;

            for (int64_t ow_start = 0; ow_start < OW; ow_start += CHUNK_SIZE) {
                int64_t cur_chunk_size = std::min<int64_t>(CHUNK_SIZE, OW - ow_start);

                for (int g = 0; g < groups; ++g) {
                    const void* x_d_g = (const char*)x_d + g * C_in_group * x->nb[1];
                    const void* w_d_g = (const char*)w_d_actual + g * C_out_group * w_channel_stride_bytes;
                    void* dst_d_g = (char*)dst_d + g * C_out_group * dst->nb[1];

                    if (x->type == GGML_TYPE_F16) {
                        launch_im2col_1d_sycl<::sycl::half, ::sycl::half, Im2ColKernel<::sycl::half, ::sycl::half>>(
                            q, (const ::sycl::half*)x_d_g, (::sycl::half*)data_col,
                            C_in_group, W, OW, kW, stride, padding, dilation,
                            N, x->nb[0], x->nb[1], x->nb[2],
                            ow_start, cur_chunk_size
                        );
                    } else {
                        launch_im2col_1d_sycl<float, float, Im2ColKernel<float, float>>(
                            q, (const float*)x_d_g, (float*)data_col,
                            C_in_group, W, OW, kW, stride, padding, dilation,
                            N, x->nb[0], x->nb[1], x->nb[2],
                            ow_start, cur_chunk_size
                        );
                    }

                    for (int64_t n = 0; n < N; ++n) {
                        if (x->type == GGML_TYPE_F16) {
                            const ::sycl::half* cur_data_col = (const ::sycl::half*)data_col + n * (cur_chunk_size * C_in_group * kW);
                            launch_gemm_sycl<::sycl::half>(
                                q,
                                cur_chunk_size, C_out_group, C_in_group * kW,
                                cur_data_col,
                                (const ::sycl::half*)w_d_g,
                                (::sycl::half*)((char*)dst_d_g + n * dst->nb[2] + ow_start * dst->nb[0]), dst->nb[1] / dst_elem_size
                            );
                        } else {
                            const float* cur_data_col = (const float*)data_col + n * (cur_chunk_size * C_in_group * kW);
                            launch_gemm_sycl<float>(
                                q,
                                cur_chunk_size, C_out_group, C_in_group * kW,
                                cur_data_col,
                                (const float*)w_d_g,
                                (float*)((char*)dst_d_g + n * dst->nb[2] + ow_start * dst->nb[0]), dst->nb[1] / dst_elem_size
                            );
                        }
                    }
                }
            }
        } else {
            // Grouped path: one grouped im2col per chunk covers all groups and
            // one strided batched GEMM per batch covers all groups (no per-group loop).
            const int64_t K_dim = C_in_group * kW;
            const int64_t alloc_chunk = std::min(CHUNK_SIZE, OW);
            const size_t workspace_size = static_cast<size_t>(N) * static_cast<size_t>(groups) *
                                          static_cast<size_t>(K_dim) * static_cast<size_t>(alloc_chunk);

            ops_sycl_pool_alloc<float> data_col_f32(backend);
            ops_sycl_pool_alloc<::sycl::half> data_col_f16(backend);
            void* data_col = nullptr;
            if (x->type == GGML_TYPE_F16) {
                if (!data_col_f16.alloc(workspace_size)) return false;
                data_col = data_col_f16.get();
            } else {
                if (!data_col_f32.alloc(workspace_size)) return false;
                data_col = data_col_f32.get();
            }

            for (int64_t ow_start = 0; ow_start < OW; ow_start += CHUNK_SIZE) {
                const int64_t cur_chunk_size = std::min<int64_t>(CHUNK_SIZE, OW - ow_start);
                if (x->type == GGML_TYPE_F16) {
                    launch_grouped_im2col_1d_sycl<::sycl::half, ::sycl::half>(
                        q, (const ::sycl::half*)x_d, (::sycl::half*)data_col,
                        C, C_in_group, W, OW, kW, stride, padding, dilation,
                        N, groups, x->nb[0], x->nb[1], x->nb[2], ow_start, cur_chunk_size);
                } else {
                    launch_grouped_im2col_1d_sycl<float, float>(
                        q, (const float*)x_d, (float*)data_col,
                        C, C_in_group, W, OW, kW, stride, padding, dilation,
                        N, groups, x->nb[0], x->nb[1], x->nb[2], ow_start, cur_chunk_size);
                }

                const int64_t stride_a = cur_chunk_size * K_dim;
                const int64_t stride_b = C_out_group * K_dim;
                const int64_t ldc = dst->nb[1] / dst_elem_size;
                const int64_t stride_c = C_out_group * ldc;
                for (int64_t n = 0; n < N; ++n) {
                    if (x->type == GGML_TYPE_F16) {
                        const ::sycl::half* cur_data_col = (const ::sycl::half*)data_col + n * groups * stride_a;
                        launch_gemm_batched_sycl<::sycl::half>(
                            q, cur_chunk_size, C_out_group, K_dim,
                            cur_data_col, (const ::sycl::half*)w_d_actual,
                            (::sycl::half*)((char*)dst_d + n * dst->nb[2] + ow_start * dst->nb[0]),
                            ldc, groups, stride_a, stride_b, stride_c);
                    } else {
                        const float* cur_data_col = (const float*)data_col + n * groups * stride_a;
                        launch_gemm_batched_sycl<float>(
                            q, cur_chunk_size, C_out_group, K_dim,
                            cur_data_col, (const float*)w_d_actual,
                            (float*)((char*)dst_d + n * dst->nb[2] + ow_start * dst->nb[0]),
                            ldc, groups, stride_a, stride_b, stride_c);
                    }
                }
            }
        }
    }

    if (bias != nullptr) {
        int bias_type = (bias->type == GGML_TYPE_F32) ? 0 : 1;
        if (dst->type == GGML_TYPE_F32) {
            add_bias_sycl<float>(q, (float*)dst_d, bias->data, bias_type, dst->ne[0], dst->ne[1], dst->ne[2], dst->nb[0], dst->nb[1], dst->nb[2]);
        } else if (dst->type == GGML_TYPE_F16) {
            add_bias_sycl<::sycl::half>(q, (::sycl::half*)dst_d, bias->data, bias_type, dst->ne[0], dst->ne[1], dst->ne[2], dst->nb[0], dst->nb[1], dst->nb[2]);
        }
    }

    return true;
}

bool ggml_sycl_op_conv_1d_entry(ggml_backend_t backend, struct ggml_tensor* node) {
    ops_conv_1d_params params;
    if (!ops_extract_conv_1d_params(node, params)) {
        return false;
    }
    return ggml_sycl_op_conv_1d(backend, params.w, params.x, params.bias, node, params.stride, params.padding, params.dilation, params.groups);
}

} // namespace sycl
} // namespace ggml_ops_ext
