#include "ops/cpu.h"
#include "ops/ops.h"
#include "ops_cpu_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#endif
#include <vector>

namespace ggml_ops_ext::cpu {
namespace {

constexpr int64_t kFilterSize = 12;
constexpr int64_t kHalfPad = 5;

float load_float(const ggml_tensor *tensor, int64_t byte_offset) {
  const char *address = static_cast<const char *>(tensor->data) + byte_offset;
  return tensor->type == GGML_TYPE_F32
             ? *reinterpret_cast<const float *>(address)
             : ops_cpu_f16_to_f32(
                   *reinterpret_cast<const ggml_fp16_t *>(address));
}

#if defined(__AVX2__) || defined(_M_AVX2)
constexpr float kPiOver2A = 1.5707962512969971f;
constexpr float kPiOver2B = 7.549789948768648e-8f;
constexpr float kPiOver2C = 5.390302529957765e-15f;
constexpr float kTwoOverPi = 0.63661977236758134f;
constexpr float kReductionLimit = 1.0e5f;

inline __m256 sin_avx2(__m256 x) {
  const __m256 quadrant_f = _mm256_round_ps(
      _mm256_mul_ps(x, _mm256_set1_ps(kTwoOverPi)),
      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256i quadrant = _mm256_cvtps_epi32(quadrant_f);

  __m256 r = _mm256_fnmadd_ps(quadrant_f, _mm256_set1_ps(kPiOver2A), x);
  r = _mm256_fnmadd_ps(quadrant_f, _mm256_set1_ps(kPiOver2B), r);
  r = _mm256_fnmadd_ps(quadrant_f, _mm256_set1_ps(kPiOver2C), r);

  const __m256 z = _mm256_mul_ps(r, r);
  __m256 sin_poly = _mm256_set1_ps(-1.9515295891e-4f);
  sin_poly = _mm256_fmadd_ps(sin_poly, z, _mm256_set1_ps(8.3321608736e-3f));
  sin_poly = _mm256_fmadd_ps(sin_poly, z, _mm256_set1_ps(-1.6666654611e-1f));
  sin_poly = _mm256_fmadd_ps(_mm256_mul_ps(sin_poly, z), r, r);

  __m256 cos_poly = _mm256_set1_ps(2.443315711809948e-5f);
  cos_poly = _mm256_fmadd_ps(cos_poly, z, _mm256_set1_ps(-1.388731625493765e-3f));
  cos_poly = _mm256_fmadd_ps(cos_poly, z, _mm256_set1_ps(4.166664568298827e-2f));
  cos_poly = _mm256_mul_ps(_mm256_mul_ps(cos_poly, z), z);
  cos_poly = _mm256_add_ps(
      cos_poly, _mm256_fnmadd_ps(_mm256_set1_ps(0.5f), z, _mm256_set1_ps(1.0f)));

  const __m256i one = _mm256_set1_epi32(1);
  const __m256i two = _mm256_set1_epi32(2);
  const __m256i swap_mask = _mm256_cmpeq_epi32(_mm256_and_si256(quadrant, one), one);
  const __m256 result =
      _mm256_blendv_ps(sin_poly, cos_poly, _mm256_castsi256_ps(swap_mask));
  const __m256i negate_mask =
      _mm256_cmpeq_epi32(_mm256_and_si256(quadrant, two), two);
  const __m256 sign_bit =
      _mm256_and_ps(_mm256_castsi256_ps(negate_mask), _mm256_set1_ps(-0.0f));
  return _mm256_xor_ps(result, sign_bit);
}

inline bool reduction_safe(__m256 values) {
  const __m256 magnitude =
      _mm256_and_ps(values, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));
  const __m256 over =
      _mm256_cmp_ps(magnitude, _mm256_set1_ps(kReductionLimit), _CMP_GT_OQ);
  return _mm256_movemask_ps(over) == 0;
}

inline __m256 apply_snake_avx2(__m256 v, __m256 va, __m256 vinv_b) {
  const __m256 s = sin_avx2(_mm256_mul_ps(v, va));
  return _mm256_fmadd_ps(_mm256_mul_ps(s, s), vinv_b, v);
}

inline void store_interleaved_x8(float *dst, __m256 even, __m256 odd) {
  const __m256 lo = _mm256_unpacklo_ps(even, odd);
  const __m256 hi = _mm256_unpackhi_ps(even, odd);
  _mm256_storeu_ps(dst, _mm256_permute2f128_ps(lo, hi, 0x20));
  _mm256_storeu_ps(dst + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
}
#endif

template <typename T>
void execute(const ggml_tensor *x, const ggml_tensor *up,
             const ggml_tensor *down, const ggml_tensor *alpha,
             const ggml_tensor *beta, ggml_tensor *output, int threads) {
  const int64_t length = x->ne[0];
  const int64_t channels = x->ne[1];
  const int64_t batch2 = x->ne[2];
  const int64_t batch = batch2 * x->ne[3];
  const int64_t rows = batch * channels;
  const bool contiguous_out = output->nb[0] == static_cast<size_t>(sizeof(T));

#pragma omp parallel num_threads(threads)
  {
    std::vector<float> xpad(static_cast<size_t>(length + 6));
    std::vector<float> upsampled(static_cast<size_t>(2 * length + 2 * kHalfPad));
    float *up_body = upsampled.data() + kHalfPad;

#pragma omp for schedule(static)
    for (int64_t row = 0; row < rows; ++row) {
      const int64_t channel = row % channels;
      const int64_t batch_index = row / channels;
      const int64_t i2 = batch_index % batch2;
      const int64_t i3 = batch_index / batch2;
      const float a = load_float(alpha, channel * alpha->nb[0]);
      const float b = load_float(beta, channel * beta->nb[0]);
      const float inv_b = 1.0f / (b + 1e-9f);
      std::array<float, kFilterSize> up_values{};
      std::array<float, kFilterSize> down_values{};
      for (int64_t kernel = 0; kernel < kFilterSize; ++kernel) {
        up_values[static_cast<size_t>(kernel)] =
            load_float(up, channel * up->nb[2] + kernel * up->nb[0]);
        down_values[static_cast<size_t>(kernel)] =
            load_float(down, channel * down->nb[2] + kernel * down->nb[0]);
      }

      const int64_t xbase = i3 * x->nb[3] + i2 * x->nb[2] + channel * x->nb[1];
      for (int64_t i = 0; i < length + 6; ++i) {
        const int64_t index = std::clamp<int64_t>(i - 3, 0, length - 1);
        xpad[static_cast<size_t>(i)] = load_float(x, xbase + index * x->nb[0]);
      }
      float even_weights[6];
      float odd_weights[6];
      for (int j = 0; j < 6; ++j) {
        even_weights[j] = 2.0f * up_values[static_cast<size_t>(11 - 2 * j)];
        odd_weights[j] = 2.0f * up_values[static_cast<size_t>(10 - 2 * j)];
      }
      const bool identity = std::fabs(b) < 1e-9f;

      int64_t m = 0;
#if defined(__AVX2__) || defined(_M_AVX2)
      const __m256 va = _mm256_set1_ps(a);
      const __m256 vinv_b = _mm256_set1_ps(inv_b);
      for (; m + 8 <= length; m += 8) {
        __m256 even = _mm256_setzero_ps();
        __m256 odd = _mm256_setzero_ps();
        for (int j = 0; j < 6; ++j) {
          even = _mm256_fmadd_ps(_mm256_set1_ps(even_weights[j]),
                                 _mm256_loadu_ps(xpad.data() + m + j), even);
          odd = _mm256_fmadd_ps(_mm256_set1_ps(odd_weights[j]),
                                _mm256_loadu_ps(xpad.data() + m + 1 + j), odd);
        }
        if (identity) {
          store_interleaved_x8(up_body + 2 * m, even, odd);
        } else if (reduction_safe(_mm256_mul_ps(even, va)) &&
                   reduction_safe(_mm256_mul_ps(odd, va))) {
          even = apply_snake_avx2(even, va, vinv_b);
          odd = apply_snake_avx2(odd, va, vinv_b);
          store_interleaved_x8(up_body + 2 * m, even, odd);
        } else {
          break;
        }
      }
#endif
      for (; m < length; ++m) {
        float even = 0.0f;
        float odd = 0.0f;
        for (int j = 0; j < 6; ++j) {
          even += even_weights[j] * xpad[static_cast<size_t>(m + j)];
          odd += odd_weights[j] * xpad[static_cast<size_t>(m + 1 + j)];
        }
        if (identity) {
          up_body[2 * m] = even;
          up_body[2 * m + 1] = odd;
        } else {
          const float even_sine = std::sin(even * a);
          const float odd_sine = std::sin(odd * a);
          up_body[2 * m] = even + even_sine * even_sine * inv_b;
          up_body[2 * m + 1] = odd + odd_sine * odd_sine * inv_b;
        }
      }

      // Edge-replicate padding once so the 12-tap downsample FIR has zero
      // clamping branches or tile copies.
      const float first = up_body[0];
      const float last = up_body[2 * length - 1];
      for (int64_t p = 0; p < kHalfPad; ++p) {
        upsampled[static_cast<size_t>(p)] = first;
        up_body[2 * length + p] = last;
      }

      const int64_t out_row_offset =
          i3 * output->nb[3] + i2 * output->nb[2] + channel * output->nb[1];
      T *out_row =
          reinterpret_cast<T *>(static_cast<char *>(output->data) + out_row_offset);

      int64_t out_i = 0;
#if defined(__AVX2__) || defined(_M_AVX2)
      if (contiguous_out) {
        for (; out_i + 8 <= length; out_i += 8) {
          const float *base = upsampled.data() + 2 * out_i;
          __m256 acc = _mm256_setzero_ps();
          for (int pair = 0; pair < 6; ++pair) {
            const int k0 = 2 * pair;
            const __m256 u0 = _mm256_loadu_ps(base + k0);
            const __m256 u1 = _mm256_loadu_ps(base + k0 + 8);
            const __m256 even_u = _mm256_castsi256_ps(_mm256_permute4x64_epi64(
                _mm256_castps_si256(_mm256_shuffle_ps(u0, u1, _MM_SHUFFLE(2, 0, 2, 0))),
                _MM_SHUFFLE(3, 1, 2, 0)));
            const __m256 odd_u = _mm256_castsi256_ps(_mm256_permute4x64_epi64(
                _mm256_castps_si256(_mm256_shuffle_ps(u0, u1, _MM_SHUFFLE(3, 1, 3, 1))),
                _MM_SHUFFLE(3, 1, 2, 0)));
            acc = _mm256_fmadd_ps(even_u,
                                  _mm256_set1_ps(down_values[static_cast<size_t>(k0)]), acc);
            acc = _mm256_fmadd_ps(odd_u,
                                  _mm256_set1_ps(down_values[static_cast<size_t>(k0 + 1)]), acc);
          }
          if constexpr (std::is_same_v<T, float>) {
            _mm256_storeu_ps(out_row + out_i, acc);
          } else {
            const __m128i packed =
                _mm256_cvtps_ph(acc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out_row + out_i), packed);
          }
        }
      }
#endif
      for (; out_i < length; ++out_i) {
        const float *base = upsampled.data() + 2 * out_i;
        float value = 0.0f;
        for (int64_t kernel = 0; kernel < kFilterSize; ++kernel) {
          value += base[kernel] * down_values[static_cast<size_t>(kernel)];
        }
        write_val(reinterpret_cast<T *>(static_cast<char *>(output->data) +
                                        out_row_offset + out_i * output->nb[0]),
                  value);
      }
    }
  }
}

} // namespace

bool ops_cpu_op_alias_free_activation(ggml_backend_t backend,
                                      ggml_tensor *node) {
  if (!node) {
    return false;
  }
  ops_request request{ggml_backend_get_device(backend),
                      GGML_OP_OPS_VIRT_ALIAS_FREE_ACTIVATION,
                      node->src,
                      5,
                      nullptr,
                      0,
                      node};
  if (!ops_validate_alias_free_activation(request)) {
    return false;
  }
  const int threads = backend_thread_count(backend);
  if (node->type == GGML_TYPE_F32) {
    execute<float>(node->src[0], node->src[1], node->src[2], node->src[3],
                   node->src[4], node, threads);
    return true;
  }
  if (node->type == GGML_TYPE_F16) {
    execute<ggml_fp16_t>(node->src[0], node->src[1], node->src[2], node->src[3],
                         node->src[4], node, threads);
    return true;
  }
  return false;
}

} // namespace ggml_ops_ext::cpu
