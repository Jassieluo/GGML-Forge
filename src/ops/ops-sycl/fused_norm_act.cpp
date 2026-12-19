#include "common.hpp"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "ops/ops.h"
#include "ops_sycl.h"

#include <cstdio>
#include <cstring>

namespace ggml_ops_ext {
namespace sycl {

template <typename T, int32_t Activation, bool HasResidual, bool CacheInReg>
class FusedNormActSYCLKernel;

// Activation ids match ggml_ops_gate_activation (0 = silu, 1 = gelu tanh
// approximation, 2 = relu, everything else = identity). Float-only math: the
// target iGPU has no fp64 support, so every literal stays a float.
template <int32_t Activation>
static inline float fused_norm_act_apply(float value) {
    if constexpr (Activation == 0) { // silu
        return value / (1.0f + ::sycl::exp(-value));
    } else if constexpr (Activation == 1) { // gelu (tanh approximation, matching ggml)
        return 0.5f * value *
               (1.0f + ::sycl::tanh(0.7978845608028654f *
                                    (value + 0.044715f * value * value * value)));
    } else if constexpr (Activation == 2) { // relu
        return value > 0.0f ? value : 0.0f;
    } else { // identity
        return value;
    }
}

// One sub-group per row, single-pass sum + sum_sq statistics. When
// width <= 512 (CacheInReg), each lane caches its up-to-16 x[+residual] values
// in registers so global memory is read only once instead of 3x.
template <typename T, int32_t Activation, bool HasResidual, bool CacheInReg>
static void launch_fused_norm_act_impl(::sycl::queue* queue, const T* x, const T* gamma,
                                       const T* beta, const T* residual, T* dst,
                                       int64_t width, int64_t rows, float eps) {
    constexpr size_t subgroup_size = 32;
    constexpr size_t workgroup_size = 256;
    constexpr size_t rows_per_workgroup = workgroup_size / subgroup_size;
    const size_t workgroups =
        (static_cast<size_t>(rows) + rows_per_workgroup - 1) / rows_per_workgroup;

    queue->submit([&](::sycl::handler& handler) {
        handler.parallel_for<FusedNormActSYCLKernel<T, Activation, HasResidual, CacheInReg>>(
            ::sycl::nd_range<1>(workgroups * workgroup_size, workgroup_size),
            [=](::sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_size)]] {
                const auto subgroup = item.get_sub_group();
                const int64_t row =
                    static_cast<int64_t>(item.get_group_linear_id()) * rows_per_workgroup +
                    static_cast<int64_t>(subgroup.get_group_linear_id());
                if (row >= rows) {
                    return;
                }
                const int64_t lane = subgroup.get_local_linear_id();
                const T* x_row = x + row * width;
                const T* residual_row = HasResidual ? (residual + row * width) : nullptr;
                T* dst_row = dst + row * width;

                float local_sum = 0.0f;
                float local_sum_sq = 0.0f;
                if constexpr (CacheInReg) {
                    float cached[16];
                    int count = 0;
                    for (int64_t column = lane; column < width; column += subgroup_size) {
                        float value = static_cast<float>(x_row[column]);
                        if constexpr (HasResidual) {
                            value += static_cast<float>(residual_row[column]);
                        }
                        cached[count++] = value;
                        local_sum += value;
                        local_sum_sq += value * value;
                    }
                    const float sum =
                        ::sycl::reduce_over_group(subgroup, local_sum, ::sycl::plus<float>());
                    const float sum_sq =
                        ::sycl::reduce_over_group(subgroup, local_sum_sq, ::sycl::plus<float>());
                    const float mean = sum / static_cast<float>(width);
                    const float variance =
                        ::sycl::fmax(sum_sq / static_cast<float>(width) - mean * mean, 0.0f);
                    const float inv_std = ::sycl::rsqrt(variance + eps);

                    count = 0;
                    for (int64_t column = lane; column < width; column += subgroup_size) {
                        const float normed = (cached[count++] - mean) * inv_std *
                                                 static_cast<float>(gamma[column]) +
                                             static_cast<float>(beta[column]);
                        dst_row[column] = static_cast<T>(fused_norm_act_apply<Activation>(normed));
                    }
                } else {
                    for (int64_t column = lane; column < width; column += subgroup_size) {
                        float value = static_cast<float>(x_row[column]);
                        if constexpr (HasResidual) {
                            value += static_cast<float>(residual_row[column]);
                        }
                        local_sum += value;
                        local_sum_sq += value * value;
                    }
                    const float sum =
                        ::sycl::reduce_over_group(subgroup, local_sum, ::sycl::plus<float>());
                    const float sum_sq =
                        ::sycl::reduce_over_group(subgroup, local_sum_sq, ::sycl::plus<float>());
                    const float mean = sum / static_cast<float>(width);
                    const float variance =
                        ::sycl::fmax(sum_sq / static_cast<float>(width) - mean * mean, 0.0f);
                    const float inv_std = ::sycl::rsqrt(variance + eps);

                    for (int64_t column = lane; column < width; column += subgroup_size) {
                        float value = static_cast<float>(x_row[column]);
                        if constexpr (HasResidual) {
                            value += static_cast<float>(residual_row[column]);
                        }
                        const float normed = (value - mean) * inv_std *
                                                 static_cast<float>(gamma[column]) +
                                             static_cast<float>(beta[column]);
                        dst_row[column] = static_cast<T>(fused_norm_act_apply<Activation>(normed));
                    }
                }
            });
    });
}

template <typename T, int32_t Activation>
static void launch_fused_norm_act_res(::sycl::queue* queue, const T* x, const T* gamma,
                                      const T* beta, const T* residual, T* dst,
                                      int64_t width, int64_t rows, float eps) {
    const bool cache_in_reg = width <= 512;
    if (residual != nullptr) {
        if (cache_in_reg) {
            launch_fused_norm_act_impl<T, Activation, true, true>(
                queue, x, gamma, beta, residual, dst, width, rows, eps);
        } else {
            launch_fused_norm_act_impl<T, Activation, true, false>(
                queue, x, gamma, beta, residual, dst, width, rows, eps);
        }
    } else {
        if (cache_in_reg) {
            launch_fused_norm_act_impl<T, Activation, false, true>(
                queue, x, gamma, beta, nullptr, dst, width, rows, eps);
        } else {
            launch_fused_norm_act_impl<T, Activation, false, false>(
                queue, x, gamma, beta, nullptr, dst, width, rows, eps);
        }
    }
}

template <typename T>
static void launch_fused_norm_act(::sycl::queue* queue, const T* x, const T* gamma, const T* beta,
                                  const T* residual, T* dst, int64_t width, int64_t rows,
                                  float eps, int32_t activation) {
    switch (activation) {
        case 0:
            launch_fused_norm_act_res<T, 0>(queue, x, gamma, beta, residual, dst, width, rows, eps);
            break;
        case 1:
            launch_fused_norm_act_res<T, 1>(queue, x, gamma, beta, residual, dst, width, rows, eps);
            break;
        case 2:
            launch_fused_norm_act_res<T, 2>(queue, x, gamma, beta, residual, dst, width, rows, eps);
            break;
        default:
            launch_fused_norm_act_res<T, 3>(queue, x, gamma, beta, residual, dst, width, rows, eps);
            break;
    }
}

bool ggml_sycl_op_fused_norm_act_entry(ggml_backend_t backend, struct ggml_tensor* node) {
    try {
        if (!node || !node->src[0] || !node->src[1] || !node->src[2]) {
            return false;
        }
        ggml_tensor* x = node->src[0];
        ggml_tensor* gamma = node->src[1];
        ggml_tensor* beta = node->src[2];
        ggml_tensor* residual = node->src[3]; // optional, may be null

        ops_fused_norm_act_params params;
        std::memcpy(&params, node->op_params, sizeof(params));

        ::sycl::queue* queue =
            static_cast<::sycl::queue*>(ggml_ops_ext_bridge_sycl_get_queue(backend));
        if (!queue) {
            return false;
        }

        const int64_t width = x->ne[0];
        const int64_t rows = ggml_nelements(x) / width;

        if (x->type == GGML_TYPE_F32) {
            launch_fused_norm_act(queue, static_cast<const float*>(x->data),
                                  static_cast<const float*>(gamma->data),
                                  static_cast<const float*>(beta->data),
                                  residual ? static_cast<const float*>(residual->data) : nullptr,
                                  static_cast<float*>(node->data), width, rows, params.eps,
                                  params.activation);
            return true;
        }
        if (x->type == GGML_TYPE_F16) {
            launch_fused_norm_act(
                queue, static_cast<const ::sycl::half*>(x->data),
                static_cast<const ::sycl::half*>(gamma->data),
                static_cast<const ::sycl::half*>(beta->data),
                residual ? static_cast<const ::sycl::half*>(residual->data) : nullptr,
                static_cast<::sycl::half*>(node->data), width, rows, params.eps,
                params.activation);
            return true;
        }
        return false;
    } catch (const ::sycl::exception& e) {
        std::fprintf(stderr, "SYCL FusedNormAct Exception: %s\n", e.what());
        return false;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "SYCL FusedNormAct Exception: %s\n", e.what());
        return false;
    }
}

} // namespace sycl
} // namespace ggml_ops_ext
