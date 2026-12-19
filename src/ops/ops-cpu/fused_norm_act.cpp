#include "ops/cpu.h"
#include "ops/ops.h"
#include "f16_convert.h"
#include "ops_cpu_common.h"

#include <cmath>
#include <cstring>
#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#endif
#include <type_traits>
#include <vector>

namespace ggml_ops_ext::cpu {
namespace {

template <int32_t Activation>
inline float apply_activation(float value) {
    if constexpr (Activation == 0) { // silu
        return value / (1.0f + std::exp(-value));
    } else if constexpr (Activation == 1) { // gelu (tanh approximation, matching ggml)
        return 0.5f * value *
               (1.0f + std::tanh(0.7978845608028654f * (value + 0.044715f * value * value * value)));
    } else if constexpr (Activation == 2) { // relu
        return value > 0.0f ? value : 0.0f;
    } else { // identity
        return value;
    }
}

#if defined(__AVX2__) || defined(_M_AVX2)
inline float horizontal_sum_avx2(__m256 values) {
    const __m128 low = _mm256_castps256_ps128(values);
    const __m128 high = _mm256_extractf128_ps(values, 1);
    __m128 sum = _mm_add_ps(low, high);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

inline __m256 load_f32_or_f16_x8(const float* src) {
    return _mm256_loadu_ps(src);
}

inline __m256 load_f32_or_f16_x8(const ggml_fp16_t* src) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
}

inline void store_f32_or_f16_x8(float* dst, __m256 value) {
    _mm256_storeu_ps(dst, value);
}

inline void store_f32_or_f16_x8(ggml_fp16_t* dst, __m256 value) {
    const __m128i packed = _mm256_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), packed);
}

inline __m256 fast_exp_avx2(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.33654475f);
    const __m256 hi = _mm256_set1_ps(88.0f);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, log2e),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_sub_ps(_mm256_sub_ps(x, _mm256_mul_ps(k, ln2_hi)),
                                   _mm256_mul_ps(k, ln2_lo));
    // Degree-4 minimax polynomial on the reduced interval: ~7e-6 relative
    // error, one FMA shorter than the Taylor series above (still well inside
    // the op's 3e-5 absolute tolerance).
    const __m256 c4 = _mm256_set1_ps(0.0418947f);
    const __m256 c3 = _mm256_set1_ps(0.16778198f);
    const __m256 c2 = _mm256_set1_ps(0.49999086f);
    const __m256 c1 = _mm256_set1_ps(0.99997126f);
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 p = _mm256_fmadd_ps(c4, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, one);
    __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127));
    ki = _mm256_min_epi32(_mm256_max_epi32(ki, _mm256_set1_epi32(1)), _mm256_set1_epi32(254));
    const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    return _mm256_mul_ps(p, pow2k);
}

template <int32_t Activation>
inline __m256 apply_activation_avx2(__m256 value) {
    if constexpr (Activation == 0) { // silu
        const __m256 neg_zero = _mm256_set1_ps(-0.0f);
        const __m256 one = _mm256_set1_ps(1.0f);
        // Padé [5/4] tanh(z) with z = x/2.  Within |x| <= 3 this is accurate
        // to ~3e-6 and replaces the exp polynomial + division with a handful
        // of FMAs and one division.  Larger magnitudes use the exp path.
        const __m256 abs_value = _mm256_andnot_ps(neg_zero, value);
        if (_mm256_movemask_ps(_mm256_cmp_ps(abs_value, _mm256_set1_ps(3.0f), _CMP_GT_OQ)) == 0) {
            const __m256 z = _mm256_mul_ps(value, _mm256_set1_ps(0.5f));
            const __m256 z2 = _mm256_mul_ps(z, z);
            const __m256 z4 = _mm256_mul_ps(z2, z2);
            __m256 num = _mm256_fmadd_ps(z4, one, _mm256_set1_ps(945.0f));
            num = _mm256_fmadd_ps(z2, _mm256_set1_ps(105.0f), num);
            __m256 den = _mm256_fmadd_ps(z4, _mm256_set1_ps(15.0f), _mm256_set1_ps(945.0f));
            den = _mm256_fmadd_ps(z2, _mm256_set1_ps(420.0f), den);
            const __m256 t = _mm256_div_ps(_mm256_mul_ps(z, num), den);
            return _mm256_mul_ps(_mm256_mul_ps(value, _mm256_set1_ps(0.5f)),
                                 _mm256_add_ps(one, t));
        }
        const __m256 e = fast_exp_avx2(_mm256_xor_ps(value, neg_zero));
        return _mm256_div_ps(value, _mm256_add_ps(one, e));
    } else if constexpr (Activation == 1) { // gelu (tanh approximation, matching ggml)
        const __m256 neg_zero = _mm256_set1_ps(-0.0f);
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 half = _mm256_set1_ps(0.5f);
        const __m256 k0 = _mm256_set1_ps(0.7978845608028654f);
        const __m256 k1 = _mm256_set1_ps(0.044715f);
        const __m256 v2 = _mm256_mul_ps(value, value);
        const __m256 inner = _mm256_fmadd_ps(_mm256_mul_ps(k1, v2), value, value);
        const __m256 u = _mm256_mul_ps(k0, inner);
        const __m256 abs_u = _mm256_andnot_ps(neg_zero, u);
        const __m256 e = fast_exp_avx2(_mm256_mul_ps(_mm256_set1_ps(-2.0f), abs_u));
        const __m256 t_mag = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
        const __m256 t = _mm256_xor_ps(t_mag, _mm256_and_ps(u, neg_zero));
        return _mm256_mul_ps(_mm256_mul_ps(half, value), _mm256_add_ps(one, t));
    } else if constexpr (Activation == 2) { // relu
        return _mm256_max_ps(value, _mm256_setzero_ps());
    } else { // identity
        return value;
    }
}
#endif

// Float32 fast path: keep the residual sum in registers only.  The sum and
// sum-of-squares are accumulated in one pass (variance = E[x^2] - mean^2),
// then one final pass normalises, applies the affine transform and activation.
// This removes the per-thread std::vector scratch and two extra memory sweeps
// from the general path below.
template <int32_t Activation, bool HasResidual>
void compute_f32_rows(const float* x, const float* gamma, const float* beta,
                      const float* residual, float* dst, int64_t width, int64_t rows,
                      float eps, int threads) {
#if defined(__AVX2__) || defined(_M_AVX2)
    const int64_t vector_width = width & ~int64_t(7);
#endif
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t index = 0; index < rows; ++index) {
        const float* x_row = x + index * width;
        const float* residual_row = HasResidual ? (residual + index * width) : nullptr;
        float* dst_row = dst + index * width;

        float sum = 0.0f;
        float sum_sq = 0.0f;
#if defined(__AVX2__) || defined(_M_AVX2)
        __m256 sum_vec = _mm256_setzero_ps();
        __m256 sum_sq_vec = _mm256_setzero_ps();
        int64_t i = 0;
        for (; i < vector_width; i += 8) {
            __m256 value = _mm256_loadu_ps(x_row + i);
            if constexpr (HasResidual) {
                value = _mm256_add_ps(value, _mm256_loadu_ps(residual_row + i));
            }
            sum_vec = _mm256_add_ps(sum_vec, value);
            sum_sq_vec = _mm256_fmadd_ps(value, value, sum_sq_vec);
        }
        sum = horizontal_sum_avx2(sum_vec);
        sum_sq = horizontal_sum_avx2(sum_sq_vec);
        for (; i < width; ++i) {
            float value = x_row[i];
            if constexpr (HasResidual) {
                value += residual_row[i];
            }
            sum += value;
            sum_sq += value * value;
        }
#else
        for (int64_t i = 0; i < width; ++i) {
            float value = x_row[i];
            if constexpr (HasResidual) {
                value += residual_row[i];
            }
            sum += value;
            sum_sq += value * value;
        }
#endif
        const float mean = sum / static_cast<float>(width);
        float variance = sum_sq / static_cast<float>(width) - mean * mean;
        if (variance < 0.0f) {
            variance = 0.0f;
        }
        const float inv_std = 1.0f / std::sqrt(variance + eps);

#if defined(__AVX2__) || defined(_M_AVX2)
        const __m256 mean_vec = _mm256_set1_ps(mean);
        const __m256 inv_std_vec = _mm256_set1_ps(inv_std);
        int64_t k = 0;
        for (; k < vector_width; k += 8) {
            __m256 value = _mm256_loadu_ps(x_row + k);
            if constexpr (HasResidual) {
                value = _mm256_add_ps(value, _mm256_loadu_ps(residual_row + k));
            }
            const __m256 normalized = _mm256_mul_ps(_mm256_sub_ps(value, mean_vec), inv_std_vec);
            const __m256 affine = _mm256_fmadd_ps(normalized, _mm256_loadu_ps(gamma + k),
                                                  _mm256_loadu_ps(beta + k));
            _mm256_storeu_ps(dst_row + k, apply_activation_avx2<Activation>(affine));
        }
        for (; k < width; ++k) {
            float value = x_row[k];
            if constexpr (HasResidual) {
                value += residual_row[k];
            }
            const float normed = (value - mean) * inv_std * gamma[k] + beta[k];
            dst_row[k] = apply_activation<Activation>(normed);
        }
#else
        for (int64_t i = 0; i < width; ++i) {
            float value = x_row[i];
            if constexpr (HasResidual) {
                value += residual_row[i];
            }
            const float normed = (value - mean) * inv_std * gamma[i] + beta[i];
            dst_row[i] = apply_activation<Activation>(normed);
        }
#endif
    }
}

template <typename T, int32_t Activation, bool HasResidual>
void compute_rows(const T* x, const T* gamma, const T* beta, const T* residual, T* dst,
                  int64_t width, int64_t rows, float eps, int threads) {
    constexpr bool direct_f32 = std::is_same_v<T, float> && !HasResidual;
#if defined(__AVX2__) || defined(_M_AVX2)
    const int64_t vector_width = width & ~int64_t(7);
#endif
#pragma omp parallel num_threads(threads)
    {
        std::vector<float> row;
        if constexpr (!direct_f32) {
            row.resize(static_cast<size_t>(width));
        }
#pragma omp for schedule(static)
        for (int64_t index = 0; index < rows; ++index) {
            const T* x_row = x + index * width;
            const T* residual_row = HasResidual ? (residual + index * width) : nullptr;
            T* dst_row = dst + index * width;

            float sum = 0.0f;
#if defined(__AVX2__) || defined(_M_AVX2)
            __m256 sum_vec = _mm256_setzero_ps();
            int64_t i = 0;
            for (; i < vector_width; i += 8) {
                __m256 val = load_f32_or_f16_x8(x_row + i);
                if constexpr (HasResidual) {
                    val = _mm256_add_ps(val, load_f32_or_f16_x8(residual_row + i));
                }
                if constexpr (!direct_f32) {
                    _mm256_storeu_ps(row.data() + i, val);
                }
                sum_vec = _mm256_add_ps(sum_vec, val);
            }
            sum = horizontal_sum_avx2(sum_vec);
            for (; i < width; ++i) {
                float value = read_val(x_row + i);
                if constexpr (HasResidual) {
                    value += read_val(residual_row + i);
                }
                if constexpr (!direct_f32) {
                    row[static_cast<size_t>(i)] = value;
                }
                sum += value;
            }
#else
            for (int64_t i = 0; i < width; ++i) {
                float value = read_val(x_row + i);
                if constexpr (HasResidual) {
                    value += read_val(residual_row + i);
                }
                if constexpr (!direct_f32) {
                    row[static_cast<size_t>(i)] = value;
                }
                sum += value;
            }
#endif
            const float mean = sum / static_cast<float>(width);
            const float* src_f32 = direct_f32 ? reinterpret_cast<const float*>(x_row) : row.data();

            float variance_sum = 0.0f;
#if defined(__AVX2__) || defined(_M_AVX2)
            const __m256 mean_vec = _mm256_set1_ps(mean);
            __m256 var_vec = _mm256_setzero_ps();
            i = 0;
            for (; i < vector_width; i += 8) {
                const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(src_f32 + i), mean_vec);
                var_vec = _mm256_fmadd_ps(diff, diff, var_vec);
            }
            variance_sum = horizontal_sum_avx2(var_vec);
            for (; i < width; ++i) {
                const float diff = src_f32[i] - mean;
                variance_sum += diff * diff;
            }
#else
            for (int64_t i = 0; i < width; ++i) {
                const float diff = src_f32[i] - mean;
                variance_sum += diff * diff;
            }
#endif
            const float inv_std = 1.0f / std::sqrt(variance_sum / static_cast<float>(width) + eps);

#if defined(__AVX2__) || defined(_M_AVX2)
            const __m256 inv_std_vec = _mm256_set1_ps(inv_std);
            i = 0;
            for (; i < vector_width; i += 8) {
                const __m256 normalized =
                    _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(src_f32 + i), mean_vec), inv_std_vec);
                const __m256 affine = _mm256_fmadd_ps(normalized, load_f32_or_f16_x8(gamma + i),
                                                      load_f32_or_f16_x8(beta + i));
                store_f32_or_f16_x8(dst_row + i, apply_activation_avx2<Activation>(affine));
            }
            for (; i < width; ++i) {
                const float normed =
                    (src_f32[i] - mean) * inv_std * read_val(gamma + i) + read_val(beta + i);
                write_val(dst_row + i, apply_activation<Activation>(normed));
            }
#else
            for (int64_t i = 0; i < width; ++i) {
                const float normed =
                    (src_f32[i] - mean) * inv_std * read_val(gamma + i) + read_val(beta + i);
                write_val(dst_row + i, apply_activation<Activation>(normed));
            }
#endif
        }
    }
}

template <typename T, bool HasResidual>
void dispatch_activation(const T* x, const T* gamma, const T* beta, const T* residual, T* dst,
                         int64_t width, int64_t rows, float eps, int32_t activation, int threads) {
#define OPS_CPU_FUSED_NORM_ACT_F32_CASE(ACT)                                                \
    case ACT:                                                                               \
        compute_f32_rows<ACT, HasResidual>(x, gamma, beta, residual, dst, width, rows, eps, \
                                            threads);                                       \
        break;
    if constexpr (std::is_same_v<T, float>) {
        switch (activation) {
            OPS_CPU_FUSED_NORM_ACT_F32_CASE(0)
            OPS_CPU_FUSED_NORM_ACT_F32_CASE(1)
            OPS_CPU_FUSED_NORM_ACT_F32_CASE(2)
            OPS_CPU_FUSED_NORM_ACT_F32_CASE(3)
        }
        return;
    }
#undef OPS_CPU_FUSED_NORM_ACT_F32_CASE
    switch (activation) {
        case 0:
            compute_rows<T, 0, HasResidual>(x, gamma, beta, residual, dst, width, rows, eps, threads);
            break;
        case 1:
            compute_rows<T, 1, HasResidual>(x, gamma, beta, residual, dst, width, rows, eps, threads);
            break;
        case 2:
            compute_rows<T, 2, HasResidual>(x, gamma, beta, residual, dst, width, rows, eps, threads);
            break;
        default:
            compute_rows<T, 3, HasResidual>(x, gamma, beta, residual, dst, width, rows, eps, threads);
            break;
    }
}

template <typename T>
void dispatch_fused_norm_act(const T* x, const T* gamma, const T* beta, const T* residual, T* dst,
                             int64_t width, int64_t rows, float eps, int32_t activation, int threads) {
    if (residual != nullptr) {
        dispatch_activation<T, true>(x, gamma, beta, residual, dst, width, rows, eps, activation, threads);
    } else {
        dispatch_activation<T, false>(x, gamma, beta, nullptr, dst, width, rows, eps, activation, threads);
    }
}

} // namespace

bool ops_cpu_op_fused_norm_act(ggml_backend_t backend, ggml_tensor* node) {
    ggml_tensor* x = node->src[0];
    ggml_tensor* gamma = node->src[1];
    ggml_tensor* beta = node->src[2];
    ggml_tensor* residual = node->src[3];
    ops_fused_norm_act_params params;
    std::memcpy(&params, node->op_params, sizeof(params));

    const int64_t width = x->ne[0];
    const int64_t rows = ggml_nelements(x) / width;
    const int threads = backend_thread_count(backend);

    if (x->type == GGML_TYPE_F32) {
        dispatch_fused_norm_act(static_cast<const float*>(x->data),
                                static_cast<const float*>(gamma->data),
                                static_cast<const float*>(beta->data),
                                residual ? static_cast<const float*>(residual->data) : nullptr,
                                static_cast<float*>(node->data), width, rows, params.eps,
                                params.activation, threads);
        return true;
    }
    if (x->type == GGML_TYPE_F16) {
        dispatch_fused_norm_act(static_cast<const ggml_fp16_t*>(x->data),
                                static_cast<const ggml_fp16_t*>(gamma->data),
                                static_cast<const ggml_fp16_t*>(beta->data),
                                residual ? static_cast<const ggml_fp16_t*>(residual->data) : nullptr,
                                static_cast<ggml_fp16_t*>(node->data), width, rows, params.eps,
                                params.activation, threads);
        return true;
    }
    return false;
}

} // namespace ggml_ops_ext::cpu
