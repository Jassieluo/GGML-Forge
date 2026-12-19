#include "ops/ops.h"
#include "ops_sycl.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "common.hpp" // From ggml-sycl
#include "quantized_conv.h"
#include <oneapi/mkl/blas.hpp>
#include <iostream>
#include <algorithm>

namespace ggml_ops_ext {
namespace sycl {

template <typename T_w, typename T_x, typename T_dst>
class DirectConvTranspose1DSYCLKernel;

template <typename T_w, typename T_x, typename T_dst>
class GroupedDirectConvTranspose1DSYCLKernel;

template <typename T_w, typename T_x, typename T_dst>
class DepthwiseConvTranspose1DSYCLKernel;

template <typename SrcT, typename DstT>
class ConvTransposeCastKernel;

template <typename DstT>
class ConvTransposeBf16CastKernel;

template <typename T>
class ConvTransposeCol2ImKernel;

template <typename T>
class ConvTransposeGroupedCol2ImKernel;

template <typename SrcT, typename DstT>
static void cast_sycl(::sycl::queue* q, const SrcT* src, DstT* dst, int64_t count) {
    constexpr int64_t block_size = 256;
    const int64_t global_size = ((count + block_size - 1) / block_size) * block_size;
    q->submit([&](::sycl::handler& cgh) {
        cgh.parallel_for<ConvTransposeCastKernel<SrcT, DstT>>(
            ::sycl::nd_range<1>(global_size, block_size),
            [=](::sycl::nd_item<1> item) {
                const int64_t i = item.get_global_id(0);
                if (i < count) dst[i] = static_cast<DstT>(src[i]);
            }
        );
    });
}

template <typename DstT>
static void cast_bf16_sycl(::sycl::queue* q, const uint16_t* src, DstT* dst, int64_t count) {
    constexpr int64_t block_size = 256;
    const int64_t global_size = ((count + block_size - 1) / block_size) * block_size;
    q->submit([&](::sycl::handler& cgh) {
        cgh.parallel_for<ConvTransposeBf16CastKernel<DstT>>(
            ::sycl::nd_range<1>(global_size, block_size),
            [=](::sycl::nd_item<1> item) {
                const int64_t i = item.get_global_id(0);
                if (i < count) {
                    const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
                    dst[i] = static_cast<DstT>(::sycl::bit_cast<float>(bits));
                }
            }
        );
    });
}

template <typename T>
static void col2im_sycl(
    ::sycl::queue* q,
    const T* col,
    const void* bias,
    int bias_type,
    T* dst,
    int64_t C_out,
    int64_t L_in,
    int64_t L_out,
    int64_t kW,
    int stride,
    int padding,
    int dilation,
    size_t nb_dst0,
    size_t nb_dst1
) {
    const int64_t total = C_out * L_out;
    constexpr int64_t block_size = 256;
    const int64_t global_size = ((total + block_size - 1) / block_size) * block_size;
    q->submit([&](::sycl::handler& cgh) {
        cgh.parallel_for<ConvTransposeCol2ImKernel<T>>(
            ::sycl::nd_range<1>(global_size, block_size),
            [=](::sycl::nd_item<1> item) {
                const int64_t idx = item.get_global_id(0);
                if (idx >= total) return;

                const int64_t ow = idx % L_out;
                const int64_t c = idx / L_out;
                float sum = 0.0f;
                for (int64_t ik = 0; ik < kW; ++ik) {
                    const int64_t iw_stride = ow + padding - ik * dilation;
                    if (iw_stride >= 0 && iw_stride % stride == 0) {
                        const int64_t iw = iw_stride / stride;
                        if (iw < L_in) {
                            sum += static_cast<float>(col[iw * (C_out * kW) + c * kW + ik]);
                        }
                    }
                }

                if (bias) {
                    sum += bias_type == 0
                        ? static_cast<const float*>(bias)[c]
                        : static_cast<float>(static_cast<const ::sycl::half*>(bias)[c]);
                }
                T* out = reinterpret_cast<T*>(reinterpret_cast<char*>(dst) + c * nb_dst1 + ow * nb_dst0);
                *out = static_cast<T>(sum);
            }
        );
    });
}

template <typename T>
static void gemm_conv_transpose_sycl(
    ::sycl::queue* q,
    const T* w,
    const T* x,
    T* col,
    int64_t C_out,
    int64_t C_in,
    int64_t L_in,
    int64_t kW
) {
    const int64_t rows = C_out * kW;
    oneapi::mkl::blas::column_major::gemm(
        *q,
        oneapi::mkl::transpose::nontrans,
        oneapi::mkl::transpose::trans,
        rows, L_in, C_in,
        T(1), w, rows,
        x, L_in,
        T(0), col, rows
    );
}

// Strided batched GEMM over all groups for one batch n.
template <typename T>
static bool gemm_conv_transpose_batched_sycl(
    ::sycl::queue* q,
    const T* w,
    const T* x,
    T* col,
    int64_t C_out_group,
    int64_t C_in_group,
    int64_t L_in,
    int64_t kW,
    int64_t groups
) {
    const int64_t rows = C_out_group * kW;
    try {
        oneapi::mkl::blas::column_major::gemm_batch(
            *q,
            oneapi::mkl::transpose::nontrans,
            oneapi::mkl::transpose::trans,
            rows, L_in, C_in_group,
            T(1),
            w, rows, rows * C_in_group,
            x, L_in, C_in_group * L_in,
            T(0),
            col, rows, rows * L_in,
            groups
        );
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[ops-sycl] oneMKL ConvTranspose1D batched GEMM unavailable: " << e.what() << std::endl;
        return false;
    }
}

template <typename T_w, typename T_x, typename T_dst>
static void direct_conv_transpose_1d_sycl_template(
    ::sycl::queue* q,
    const void* w,
    const void* x,
    const void* bias,
    int bias_type,
    void* dst,
    int64_t C_in, int64_t L_in, int64_t L_out, int64_t kW, int64_t C_out, int64_t batch,
    int stride, int padding, int dilation,
    size_t nb_w0, size_t nb_w1, size_t nb_w2,
    size_t nb_x0, size_t nb_x1, size_t nb_x2,
    size_t nb_dst0, size_t nb_dst1, size_t nb_dst2
) {
    int64_t total = batch * C_out * L_out;
    q->submit([&](::sycl::handler &cgh) {
        cgh.parallel_for<DirectConvTranspose1DSYCLKernel<T_w, T_x, T_dst>>(::sycl::range<1>(total), [=](::sycl::id<1> id) {
            int64_t idx = id[0];
            int64_t ow = idx % L_out;
            int64_t tmp = idx / L_out;
            int64_t c = tmp % C_out;
            int64_t n = tmp / C_out;

            float sum = 0.0f;
            for (int64_t ik = 0; ik < kW; ++ik) {
                int64_t iw_stride = ow + padding - ik * dilation;
                if (iw_stride % stride == 0) {
                    int64_t iw = iw_stride / stride;
                    if (iw >= 0 && iw < L_in) {
                        for (int64_t ic = 0; ic < C_in; ++ic) {
                            T_w val_w_typed = *(const T_w*)((const char*)w + ik * nb_w0 + c * nb_w1 + ic * nb_w2);
                            T_x val_x_typed = *(const T_x*)((const char*)x + iw * nb_x0 + ic * nb_x1 + n * nb_x2);
                            sum += (float)val_w_typed * (float)val_x_typed;
                        }
                    }
                }
            }
            float b_val = 0.0f;
            if (bias) {
                if (bias_type == 0) {
                    b_val = ((const float*)bias)[c];
                } else {
                    b_val = (float)((const ::sycl::half*)bias)[c];
                }
            }
            T_dst* pdst = (T_dst*)((char*)dst + ow * nb_dst0 + c * nb_dst1 + n * nb_dst2);
            *pdst = (T_dst)(sum + b_val);
        });
    });
}

// Grouped direct transposed conv: one submission covers every group (used by
// the !use_gemm path for groups > 1). oc / g / local_oc decode the group.
template <typename T_w, typename T_x, typename T_dst>
static void grouped_direct_conv_transpose_1d_sycl_template(
    ::sycl::queue* q,
    const void* w,
    const void* x,
    const void* bias,
    int bias_type,
    void* dst,
    int64_t C_in, int64_t C_in_group, int64_t C_out_group, int64_t L_in, int64_t L_out, int64_t kW,
    int64_t batch, int64_t groups, int stride, int padding, int dilation,
    size_t nb_w0, size_t nb_w1, size_t nb_w2,
    size_t nb_x0, size_t nb_x1, size_t nb_x2,
    size_t nb_dst0, size_t nb_dst1, size_t nb_dst2
) {
    const int64_t C_out = C_out_group * groups;
    const int64_t total = batch * C_out * L_out;
    q->submit([&](::sycl::handler &cgh) {
        cgh.parallel_for<GroupedDirectConvTranspose1DSYCLKernel<T_w, T_x, T_dst>>(::sycl::range<1>(total), [=](::sycl::id<1> id) {
            int64_t idx = id[0];
            int64_t ow = idx % L_out;
            int64_t tmp = idx / L_out;
            int64_t oc = tmp % C_out;
            int64_t n = tmp / C_out;
            int64_t g = oc / C_out_group;
            int64_t local_oc = oc % C_out_group;

            float sum = 0.0f;
            for (int64_t ik = 0; ik < kW; ++ik) {
                int64_t iw_stride = ow + padding - ik * dilation;
                if (iw_stride % stride == 0) {
                    int64_t iw = iw_stride / stride;
                    if (iw >= 0 && iw < L_in) {
                        for (int64_t ic_local = 0; ic_local < C_in_group; ++ic_local) {
                            int64_t ic = g * C_in_group + ic_local;
                            T_w val_w_typed = *(const T_w*)((const char*)w + ik * nb_w0 + local_oc * nb_w1 + ic * nb_w2);
                            T_x val_x_typed = *(const T_x*)((const char*)x + iw * nb_x0 + ic * nb_x1 + n * nb_x2);
                            sum += (float)val_w_typed * (float)val_x_typed;
                        }
                    }
                }
            }
            float b_val = 0.0f;
            if (bias) {
                if (bias_type == 0) {
                    b_val = ((const float*)bias)[oc];
                } else {
                    b_val = (float)((const ::sycl::half*)bias)[oc];
                }
            }
            T_dst* pdst = (T_dst*)((char*)dst + ow * nb_dst0 + oc * nb_dst1 + n * nb_dst2);
            *pdst = (T_dst)(sum + b_val);
        });
    });
}

// Grouped col2im over [batch][group][C_out_group][L_out]; col layout is
// [batch][group][L_in][C_out_group * kW] (strided batched GEMM output).
template <typename T>
static void grouped_col2im_sycl(
    ::sycl::queue* q,
    const T* col,
    const void* bias,
    int bias_type,
    T* dst,
    int64_t C_out_group,
    int64_t L_in,
    int64_t L_out,
    int64_t kW,
    int stride,
    int padding,
    int dilation,
    int64_t batch,
    int64_t groups,
    size_t nb_dst0,
    size_t nb_dst1,
    size_t nb_dst2
) {
    const int64_t C_out = C_out_group * groups;
    const int64_t total = batch * C_out * L_out;
    constexpr int64_t block_size = 256;
    const int64_t global_size = ((total + block_size - 1) / block_size) * block_size;
    q->submit([&](::sycl::handler& cgh) {
        cgh.parallel_for<ConvTransposeGroupedCol2ImKernel<T>>(
            ::sycl::nd_range<1>(::sycl::range<1>(global_size), ::sycl::range<1>(block_size)),
            [=](::sycl::nd_item<1> item) {
                const int64_t idx = item.get_global_id(0);
                if (idx >= total) return;

                const int64_t ow = idx % L_out;
                int64_t tmp = idx / L_out;
                const int64_t oc = tmp % C_out;
                const int64_t n = tmp / C_out;
                const int64_t g = oc / C_out_group;
                const int64_t c = oc % C_out_group;
                const int64_t group_block = C_out_group * kW * L_in;

                float sum = 0.0f;
                for (int64_t ik = 0; ik < kW; ++ik) {
                    const int64_t iw_stride = ow + padding - ik * dilation;
                    if (iw_stride >= 0 && iw_stride % stride == 0) {
                        const int64_t iw = iw_stride / stride;
                        if (iw < L_in) {
                            sum += static_cast<float>(col[((n * groups + g) * group_block) +
                                                           iw * (C_out_group * kW) + c * kW + ik]);
                        }
                    }
                }
                if (bias) {
                    sum += bias_type == 0
                        ? static_cast<const float*>(bias)[oc]
                        : static_cast<float>(static_cast<const ::sycl::half*>(bias)[oc]);
                }
                T* out = reinterpret_cast<T*>(reinterpret_cast<char*>(dst) + n * nb_dst2 + oc * nb_dst1 + ow * nb_dst0);
                *out = static_cast<T>(sum);
            });
    });
}

// Non-quantized depthwise transposed conv: one work-item per output element,
// all groups in a single submission. Each group owns one input channel
// (g = oc / C_out_per_group) and C_out_per_group output channels, so both the
// multiplier-1 shape (K == C) and a depthwise multiplier (K == m * C) are
// covered. Bias is fused into the kernel.
template <typename T_w, typename T_x, typename T_dst>
static void depthwise_conv_transpose_1d_sycl_template(
    ::sycl::queue* q,
    const void* w,
    const void* x,
    const void* bias,
    int bias_type,
    void* dst,
    int64_t C_in, int64_t C_out_per_group, int64_t L_in, int64_t L_out, int64_t kW,
    int64_t batch, int stride, int padding, int dilation,
    size_t nb_w0, size_t nb_w1, size_t nb_w2,
    size_t nb_x0, size_t nb_x1, size_t nb_x2,
    size_t nb_dst0, size_t nb_dst1, size_t nb_dst2
) {
    const int64_t C_out = C_in * C_out_per_group;
    const int64_t total = batch * C_out * L_out;
    constexpr int64_t local_size = 256;
    const int64_t global_size = ((total + local_size - 1) / local_size) * local_size;
    q->submit([&](::sycl::handler& cgh) {
        cgh.parallel_for<DepthwiseConvTranspose1DSYCLKernel<T_w, T_x, T_dst>>(
            ::sycl::nd_range<1>(::sycl::range<1>(global_size), ::sycl::range<1>(local_size)),
            [=](::sycl::nd_item<1> item) {
                const int64_t idx = item.get_global_id(0);
                if (idx >= total) return;

                const int64_t ow = idx % L_out;
                int64_t tmp = idx / L_out;
                const int64_t oc = tmp % C_out;
                const int64_t n = tmp / C_out;
                const int64_t g = oc / C_out_per_group;
                const int64_t local_oc = oc % C_out_per_group;

                float sum = 0.0f;
                for (int64_t ik = 0; ik < kW; ++ik) {
                    const int64_t iw_stride = ow + padding - ik * dilation;
                    if (iw_stride >= 0 && iw_stride % stride == 0) {
                        const int64_t iw = iw_stride / stride;
                        if (iw < L_in) {
                            T_w val_w_typed = *(const T_w*)((const char*)w + ik * nb_w0 +
                                                             local_oc * nb_w1 + g * nb_w2);
                            T_x val_x_typed = *(const T_x*)((const char*)x + iw * nb_x0 +
                                                             g * nb_x1 + n * nb_x2);
                            sum += (float)val_w_typed * (float)val_x_typed;
                        }
                    }
                }
                if (bias) {
                    sum += bias_type == 0
                        ? static_cast<const float*>(bias)[oc]
                        : static_cast<float>(static_cast<const ::sycl::half*>(bias)[oc]);
                }
                T_dst* pdst = (T_dst*)((char*)dst + ow * nb_dst0 + oc * nb_dst1 + n * nb_dst2);
                *pdst = (T_dst)sum;
            });
    });
}

bool ggml_sycl_op_conv_transpose_1d(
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

    int64_t L_in = x->ne[0];
    int64_t C_in = x->ne[1];
    int64_t batch = (x->ne[2] > 0) ? x->ne[2] : 1;

    ops_conv_weight_desc weight_desc = {};
    if (!ops_describe_conv_weight(GGML_OP_OPS_VIRT_CONV_TRANSPOSE_1D, w, x, groups, weight_desc)) return false;
    int64_t kW = weight_desc.kernel;
    int64_t C_out = weight_desc.output_channels_per_group;
    int64_t L_out = dst->ne[0];

    const void* bias_data = bias ? bias->data : nullptr;
    int bias_type = bias ? ((bias->type == GGML_TYPE_F32) ? 0 : 1) : 0;

    int64_t C_in_group = C_in / groups;
    int64_t C_out_group = C_out;
    const size_t x_element_size = ggml_type_size(x->type);
    const bool dense_x = x->nb[0] == x_element_size &&
                         x->nb[1] == static_cast<size_t>(L_in) * x_element_size;
    const int64_t w_len = ggml_nelements(w);
    const bool quantized_weight = ggml_is_quantized(w->type);
    const bool len_ok = (L_in >= 16 || (L_in >= 4 && C_in_group >= 32 && C_out_group >= 32));
    const bool use_quant_gemm =
        quantized_weight && dense_x && len_ok &&
        C_in_group >= 16 && C_out_group * kW >= 16 &&
        w_len <= 64LL * 1024LL * 1024LL;

    if (quantized_weight && !use_quant_gemm) {
#define LAUNCH_DIRECT_QUANT_CONVT_SYCL(weight_type, value_type) \
        launch_quantized_conv_transpose_1d_direct_sycl<weight_type, value_type>( \
            q, w->data, static_cast<const value_type*>(x->data), bias_data, bias_type, \
            static_cast<value_type*>(dst->data), L_in, L_out, C_in, C_out, kW, batch, \
            stride, padding, dilation, groups, x->nb[0], x->nb[1], x->nb[2], \
            dst->nb[0], dst->nb[1], dst->nb[2])
#define DISPATCH_DIRECT_QUANT_CONVT_SYCL(value_type) \
        switch (w->type) { \
            case GGML_TYPE_Q4_0: LAUNCH_DIRECT_QUANT_CONVT_SYCL(GGML_TYPE_Q4_0, value_type); break; \
            case GGML_TYPE_Q4_1: LAUNCH_DIRECT_QUANT_CONVT_SYCL(GGML_TYPE_Q4_1, value_type); break; \
            case GGML_TYPE_Q5_0: LAUNCH_DIRECT_QUANT_CONVT_SYCL(GGML_TYPE_Q5_0, value_type); break; \
            case GGML_TYPE_Q5_1: LAUNCH_DIRECT_QUANT_CONVT_SYCL(GGML_TYPE_Q5_1, value_type); break; \
            case GGML_TYPE_Q8_0: LAUNCH_DIRECT_QUANT_CONVT_SYCL(GGML_TYPE_Q8_0, value_type); break; \
            case GGML_TYPE_Q2_K: LAUNCH_DIRECT_QUANT_CONVT_SYCL(GGML_TYPE_Q2_K, value_type); break; \
            case GGML_TYPE_Q3_K: LAUNCH_DIRECT_QUANT_CONVT_SYCL(GGML_TYPE_Q3_K, value_type); break; \
            case GGML_TYPE_Q4_K: LAUNCH_DIRECT_QUANT_CONVT_SYCL(GGML_TYPE_Q4_K, value_type); break; \
            case GGML_TYPE_Q5_K: LAUNCH_DIRECT_QUANT_CONVT_SYCL(GGML_TYPE_Q5_K, value_type); break; \
            case GGML_TYPE_Q6_K: LAUNCH_DIRECT_QUANT_CONVT_SYCL(GGML_TYPE_Q6_K, value_type); break; \
            case GGML_TYPE_IQ4_NL: LAUNCH_DIRECT_QUANT_CONVT_SYCL(GGML_TYPE_IQ4_NL, value_type); break; \
            case GGML_TYPE_IQ4_XS: LAUNCH_DIRECT_QUANT_CONVT_SYCL(GGML_TYPE_IQ4_XS, value_type); break; \
            case GGML_TYPE_MXFP4: LAUNCH_DIRECT_QUANT_CONVT_SYCL(GGML_TYPE_MXFP4, value_type); break; \
            default: return false; \
        }
        if (x->type == GGML_TYPE_F16) {
            DISPATCH_DIRECT_QUANT_CONVT_SYCL(::sycl::half);
        } else {
            DISPATCH_DIRECT_QUANT_CONVT_SYCL(float);
        }
#undef DISPATCH_DIRECT_QUANT_CONVT_SYCL
#undef LAUNCH_DIRECT_QUANT_CONVT_SYCL
        return true;
    }

    size_t bias_elem_size = bias ? ((bias->type == GGML_TYPE_F32) ? sizeof(float) : sizeof(::sycl::half)) : sizeof(float);

    ggml_type w_storage_type = w->type;
    const void* prepared_w = w->data;
    size_t prepared_nb0 = w->nb[0];
    size_t prepared_nb1 = w->nb[1];
    size_t prepared_nb2 = w->nb[2];

    ops_sycl_pool_alloc<float> w_bf16_f32(backend);
    if (!quantized_weight && w_storage_type == GGML_TYPE_BF16) {
        if (!ggml_is_contiguous(w)) {
            return false;
        }
        const int64_t w_count = ggml_nelements(w);
        if (!w_bf16_f32.alloc(w_count)) return false;
        cast_bf16_sycl(q, static_cast<const uint16_t*>(w->data), w_bf16_f32.get(), w_count);
        w_storage_type = GGML_TYPE_F32;
        prepared_w = w_bf16_f32.get();
        prepared_nb0 = sizeof(float);
        prepared_nb1 = static_cast<size_t>(kW) * sizeof(float);
        prepared_nb2 = static_cast<size_t>(kW * C_out) * sizeof(float);
    }

    // Non-quantized depthwise transposed conv (input_channels_per_group == 1
    // and groups == input channels), covering K == C and a depthwise
    // multiplier K == m * C. One kernel handles every group and the bias,
    // replacing the per-group direct / GEMM submissions.
    const bool is_depthwise = !quantized_weight && C_in_group == 1 && groups == C_in;
    if (is_depthwise) {
        if (w_storage_type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32) {
            depthwise_conv_transpose_1d_sycl_template<float, float, float>(
                q, prepared_w, x->data, bias_data, bias_type, dst->data,
                C_in, C_out_group, L_in, L_out, kW, batch, stride, padding, dilation,
                prepared_nb0, prepared_nb1, prepared_nb2,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]);
        } else if (w_storage_type == GGML_TYPE_F16 && x->type == GGML_TYPE_F32 &&
                   dst->type == GGML_TYPE_F32) {
            depthwise_conv_transpose_1d_sycl_template<::sycl::half, float, float>(
                q, prepared_w, x->data, bias_data, bias_type, dst->data,
                C_in, C_out_group, L_in, L_out, kW, batch, stride, padding, dilation,
                prepared_nb0, prepared_nb1, prepared_nb2,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]);
        } else if (w_storage_type == GGML_TYPE_F16 && x->type == GGML_TYPE_F16 &&
                   dst->type == GGML_TYPE_F16) {
            depthwise_conv_transpose_1d_sycl_template<::sycl::half, ::sycl::half, ::sycl::half>(
                q, prepared_w, x->data, bias_data, bias_type, dst->data,
                C_in, C_out_group, L_in, L_out, kW, batch, stride, padding, dilation,
                prepared_nb0, prepared_nb1, prepared_nb2,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]);
        } else if (w_storage_type == GGML_TYPE_F32 && x->type == GGML_TYPE_F16 &&
                   dst->type == GGML_TYPE_F16) {
            depthwise_conv_transpose_1d_sycl_template<float, ::sycl::half, ::sycl::half>(
                q, prepared_w, x->data, bias_data, bias_type, dst->data,
                C_in, C_out_group, L_in, L_out, kW, batch, stride, padding, dilation,
                prepared_nb0, prepared_nb1, prepared_nb2,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]);
        } else {
            std::cerr << "[ops-sycl] Depthwise Conv Transpose 1D error: unsupported type combination"
                      << std::endl;
            return false;
        }
        return true;
    }

    const size_t w_element_size = quantized_weight ? 0 : ggml_type_size(w_storage_type);
    const bool dense_inputs = dense_x && (use_quant_gemm ||
                              (prepared_nb0 == w_element_size &&
                               prepared_nb1 == static_cast<size_t>(kW) * w_element_size &&
                               prepared_nb2 == static_cast<size_t>(kW * C_out) * w_element_size));
    const bool use_gemm = dense_inputs && C_in_group >= 16 && C_out_group * kW >= 16 && len_ok;
    // The GEMM path reads the weight through the activation's type, so a
    // mismatched weight must be converted in BOTH directions — leaving an F32
    // weight in place for an F16 activation would reinterpret it as half.
    ops_sycl_pool_alloc<float> w_f32(backend);
    ops_sycl_pool_alloc<::sycl::half> w_f16(backend);
    const void* gemm_w = prepared_w;
    if (use_quant_gemm) {
        const bool use_tiled_dq = (kW > 1 && kW <= 32);
#define LAUNCH_DEQUANT_CONVT1D_SYCL(weight_type, dst_t) \
        do { \
            if (use_tiled_dq) { \
                launch_dequantize_conv_weight_tiled_sycl<weight_type, dst_t>( \
                    q, w->data, dq_dst, C_out_group, kW, C_in); \
            } else { \
                launch_dequantize_conv_weight_coalesced_sycl<weight_type, dst_t>( \
                    q, w->data, dq_dst, C_out_group, kW, C_in); \
            } \
        } while (false)
#define DISPATCH_DEQUANT_CONVT1D_SYCL(dst_t) \
        switch (w->type) { \
            case GGML_TYPE_Q4_0: LAUNCH_DEQUANT_CONVT1D_SYCL(GGML_TYPE_Q4_0, dst_t); break; \
            case GGML_TYPE_Q4_1: LAUNCH_DEQUANT_CONVT1D_SYCL(GGML_TYPE_Q4_1, dst_t); break; \
            case GGML_TYPE_Q5_0: LAUNCH_DEQUANT_CONVT1D_SYCL(GGML_TYPE_Q5_0, dst_t); break; \
            case GGML_TYPE_Q5_1: LAUNCH_DEQUANT_CONVT1D_SYCL(GGML_TYPE_Q5_1, dst_t); break; \
            case GGML_TYPE_Q8_0: LAUNCH_DEQUANT_CONVT1D_SYCL(GGML_TYPE_Q8_0, dst_t); break; \
            case GGML_TYPE_Q2_K: LAUNCH_DEQUANT_CONVT1D_SYCL(GGML_TYPE_Q2_K, dst_t); break; \
            case GGML_TYPE_Q3_K: LAUNCH_DEQUANT_CONVT1D_SYCL(GGML_TYPE_Q3_K, dst_t); break; \
            case GGML_TYPE_Q4_K: LAUNCH_DEQUANT_CONVT1D_SYCL(GGML_TYPE_Q4_K, dst_t); break; \
            case GGML_TYPE_Q5_K: LAUNCH_DEQUANT_CONVT1D_SYCL(GGML_TYPE_Q5_K, dst_t); break; \
            case GGML_TYPE_Q6_K: LAUNCH_DEQUANT_CONVT1D_SYCL(GGML_TYPE_Q6_K, dst_t); break; \
            case GGML_TYPE_IQ4_NL: LAUNCH_DEQUANT_CONVT1D_SYCL(GGML_TYPE_IQ4_NL, dst_t); break; \
            case GGML_TYPE_IQ4_XS: LAUNCH_DEQUANT_CONVT1D_SYCL(GGML_TYPE_IQ4_XS, dst_t); break; \
            case GGML_TYPE_MXFP4: LAUNCH_DEQUANT_CONVT1D_SYCL(GGML_TYPE_MXFP4, dst_t); break; \
            default: return false; \
        }
        if (x->type == GGML_TYPE_F32) {
            if (!w_f32.alloc(w_len)) return false;
            float* dq_dst = w_f32.get();
            DISPATCH_DEQUANT_CONVT1D_SYCL(float);
            gemm_w = dq_dst;
        } else {
            if (!w_f16.alloc(w_len)) return false;
            ::sycl::half* dq_dst = w_f16.get();
            DISPATCH_DEQUANT_CONVT1D_SYCL(::sycl::half);
            gemm_w = dq_dst;
        }
#undef DISPATCH_DEQUANT_CONVT1D_SYCL
#undef LAUNCH_DEQUANT_CONVT1D_SYCL
    } else if (use_gemm && w_storage_type != x->type) {
        if (w_storage_type == GGML_TYPE_F16 && x->type == GGML_TYPE_F32) {
            if (!w_f32.alloc(ggml_nelements(w))) return false;
            cast_sycl(q, static_cast<const ::sycl::half*>(prepared_w), w_f32.get(), ggml_nelements(w));
            gemm_w = w_f32.get();
        } else if (w_storage_type == GGML_TYPE_F32 && x->type == GGML_TYPE_F16) {
            if (!w_f16.alloc(ggml_nelements(w))) return false;
            cast_sycl(q, static_cast<const float*>(prepared_w), w_f16.get(), ggml_nelements(w));
            gemm_w = w_f16.get();
        } else {
            return false;
        }
    }

    ops_sycl_pool_alloc<float> col_f32(backend);
    ops_sycl_pool_alloc<::sycl::half> col_f16(backend);
    if (use_gemm) {
        const size_t col_elements = C_out_group * kW * L_in *
            (groups > 1 ? static_cast<size_t>(batch) * static_cast<size_t>(groups) : 1);
        if (x->type == GGML_TYPE_F32) {
            if (!col_f32.alloc(col_elements)) return false;
        } else {
            if (!col_f16.alloc(col_elements)) return false;
        }
    }

    if (groups > 1) {
        if (use_gemm) {
            // one strided batched GEMM per batch n covers all groups; one
            // grouped col2im kernel then covers all groups and batches.
            const size_t group_col_elements = static_cast<size_t>(C_out_group) * kW * L_in;
            bool gemm_ok = true;
            if (x->type == GGML_TYPE_F32) {
                for (int64_t n = 0; n < batch && gemm_ok; ++n) {
                    const float* x_n = (const float*)((const char*)x->data + n * x->nb[2]);
                    float* col_n = col_f32.get() + n * groups * group_col_elements;
                    gemm_ok = gemm_conv_transpose_batched_sycl<float>(
                        q, static_cast<const float*>(gemm_w), x_n, col_n,
                        C_out_group, C_in_group, L_in, kW, groups);
                }
                if (gemm_ok) {
                    grouped_col2im_sycl<float>(
                        q, col_f32.get(), bias_data, bias_type, static_cast<float*>(dst->data),
                        C_out_group, L_in, L_out, kW, stride, padding, dilation,
                        batch, groups, dst->nb[0], dst->nb[1], dst->nb[2]);
                    return true;
                }
            } else {
                for (int64_t n = 0; n < batch && gemm_ok; ++n) {
                    const ::sycl::half* x_n = (const ::sycl::half*)((const char*)x->data + n * x->nb[2]);
                    ::sycl::half* col_n = col_f16.get() + n * groups * group_col_elements;
                    gemm_ok = gemm_conv_transpose_batched_sycl<::sycl::half>(
                        q, static_cast<const ::sycl::half*>(gemm_w), x_n, col_n,
                        C_out_group, C_in_group, L_in, kW, groups);
                }
                if (gemm_ok) {
                    grouped_col2im_sycl<::sycl::half>(
                        q, col_f16.get(), bias_data, bias_type, static_cast<::sycl::half*>(dst->data),
                        C_out_group, L_in, L_out, kW, stride, padding, dilation,
                        batch, groups, dst->nb[0], dst->nb[1], dst->nb[2]);
                    return true;
                }
            }
            // oneMKL batched GEMM failed: fall through to the grouped direct kernel.
        }

        if (w_storage_type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
            grouped_direct_conv_transpose_1d_sycl_template<float, float, float>(
                q, prepared_w, x->data, bias_data, bias_type, dst->data,
                C_in, C_in_group, C_out_group, L_in, L_out, kW, batch, groups,
                stride, padding, dilation,
                prepared_nb0, prepared_nb1, prepared_nb2,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]);
        } else if (w_storage_type == GGML_TYPE_F16 && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
            grouped_direct_conv_transpose_1d_sycl_template<::sycl::half, float, float>(
                q, prepared_w, x->data, bias_data, bias_type, dst->data,
                C_in, C_in_group, C_out_group, L_in, L_out, kW, batch, groups,
                stride, padding, dilation,
                prepared_nb0, prepared_nb1, prepared_nb2,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]);
        } else if (w_storage_type == GGML_TYPE_F16 && x->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16) {
            grouped_direct_conv_transpose_1d_sycl_template<::sycl::half, ::sycl::half, ::sycl::half>(
                q, prepared_w, x->data, bias_data, bias_type, dst->data,
                C_in, C_in_group, C_out_group, L_in, L_out, kW, batch, groups,
                stride, padding, dilation,
                prepared_nb0, prepared_nb1, prepared_nb2,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]);
        } else if (w_storage_type == GGML_TYPE_F32 && x->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16) {
            grouped_direct_conv_transpose_1d_sycl_template<float, ::sycl::half, ::sycl::half>(
                q, prepared_w, x->data, bias_data, bias_type, dst->data,
                C_in, C_in_group, C_out_group, L_in, L_out, kW, batch, groups,
                stride, padding, dilation,
                prepared_nb0, prepared_nb1, prepared_nb2,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]);
        } else {
            std::cerr << "[ops-sycl] Conv Transpose 1D error: unsupported type combination" << std::endl;
            return false;
        }
        return true;
    }

    for (int g = 0; g < groups; ++g) {
        const void* w_g = (const char*)prepared_w + g * C_in_group * prepared_nb2;
        const void* x_g = (const char*)x->data + g * C_in_group * x->nb[1];
        void* dst_g = (char*)dst->data + g * C_out_group * dst->nb[1];
        const void* bias_g = bias_data ? (const char*)bias_data + g * C_out_group * bias_elem_size : nullptr;

        if (use_gemm) {
            const size_t w_group_offset = g * C_in_group * C_out_group * kW;
            const void* gemm_w_g = x->type == GGML_TYPE_F32
                ? static_cast<const void*>(static_cast<const float*>(gemm_w) + w_group_offset)
                : static_cast<const void*>(static_cast<const ::sycl::half*>(gemm_w) + w_group_offset);

            for (int64_t n = 0; n < batch; ++n) {
                const void* x_n = static_cast<const char*>(x_g) + n * x->nb[2];
                void* dst_n = static_cast<char*>(dst_g) + n * dst->nb[2];
                if (x->type == GGML_TYPE_F32) {
                    gemm_conv_transpose_sycl(
                        q, static_cast<const float*>(gemm_w_g), static_cast<const float*>(x_n), col_f32.get(),
                        C_out_group, C_in_group, L_in, kW
                    );
                    col2im_sycl(
                        q, col_f32.get(), bias_g, bias_type, static_cast<float*>(dst_n),
                        C_out_group, L_in, L_out, kW, stride, padding, dilation, dst->nb[0], dst->nb[1]
                    );
                } else {
                    gemm_conv_transpose_sycl(
                        q, static_cast<const ::sycl::half*>(gemm_w_g), static_cast<const ::sycl::half*>(x_n), col_f16.get(),
                        C_out_group, C_in_group, L_in, kW
                    );
                    col2im_sycl(
                        q, col_f16.get(), bias_g, bias_type, static_cast<::sycl::half*>(dst_n),
                        C_out_group, L_in, L_out, kW, stride, padding, dilation, dst->nb[0], dst->nb[1]
                    );
                }
            }
            continue;
        }

        if (w_storage_type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
            direct_conv_transpose_1d_sycl_template<float, float, float>(
                q, w_g, x_g, bias_g, bias_type, dst_g,
                C_in_group, L_in, L_out, kW, C_out_group, batch,
                stride, padding, dilation,
                prepared_nb0, prepared_nb1, prepared_nb2,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]
            );
        } else if (w_storage_type == GGML_TYPE_F16 && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
            direct_conv_transpose_1d_sycl_template<::sycl::half, float, float>(
                q, w_g, x_g, bias_g, bias_type, dst_g,
                C_in_group, L_in, L_out, kW, C_out_group, batch,
                stride, padding, dilation,
                prepared_nb0, prepared_nb1, prepared_nb2,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]
            );
        } else if (w_storage_type == GGML_TYPE_F16 && x->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16) {
            direct_conv_transpose_1d_sycl_template<::sycl::half, ::sycl::half, ::sycl::half>(
                q, w_g, x_g, bias_g, bias_type, dst_g,
                C_in_group, L_in, L_out, kW, C_out_group, batch,
                stride, padding, dilation,
                prepared_nb0, prepared_nb1, prepared_nb2,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]
            );
        } else if (w_storage_type == GGML_TYPE_F32 && x->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16) {
            direct_conv_transpose_1d_sycl_template<float, ::sycl::half, ::sycl::half>(
                q, w_g, x_g, bias_g, bias_type, dst_g,
                C_in_group, L_in, L_out, kW, C_out_group, batch,
                stride, padding, dilation,
                prepared_nb0, prepared_nb1, prepared_nb2,
                x->nb[0], x->nb[1], x->nb[2],
                dst->nb[0], dst->nb[1], dst->nb[2]
            );
        } else {
            std::cerr << "[ops-sycl] Conv Transpose 1D error: unsupported type combination" << std::endl;
            return false;
        }
    }
    return true;
}

bool ggml_sycl_op_conv_transpose_1d_entry(ggml_backend_t backend, struct ggml_tensor* node) {
    ops_conv_transpose_1d_params params;
    if (!ops_extract_conv_transpose_1d_params(node, params)) {
        return false;
    }
    return ggml_sycl_op_conv_transpose_1d(backend, params.w, params.x, params.bias, node, params.stride, params.padding, params.dilation, params.groups);
}

} // namespace sycl
} // namespace ggml_ops_ext
