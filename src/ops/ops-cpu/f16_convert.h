#pragma once
// Hardware fp16/bf16 conversion helpers for the CPU ops.
//
// ggml_fp16_to_fp32() / ggml_bf16_to_fp32() are software bit-twiddling
// routines (and are DLL-exported so they cannot inline). On AVX2/F16C builds
// the conversion can use the F16C instruction instead, which is ~3x faster in
// the per-element gather loops of the convolution kernels (measured on
// conv_nd f16 fill/weight decode).
#include "ggml.h"
#include <cstdint>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#define OPS_CPU_HAS_AVX2 1
#endif

#if defined(OPS_CPU_HAS_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
#define OPS_CPU_HAS_F16C 1
#endif

inline float ops_cpu_f16_to_f32(ggml_fp16_t h) {
#if defined(OPS_CPU_HAS_F16C)
    return _cvtsh_ss(static_cast<unsigned short>(h));
#else
    return ggml_fp16_to_fp32(h);
#endif
}

inline ggml_fp16_t ops_cpu_f32_to_f16(float f) {
#if defined(OPS_CPU_HAS_F16C)
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    return ggml_fp32_to_fp16(f);
#endif
}

inline void ops_cpu_f16_to_f32_row(const ggml_fp16_t* src, float* dst, int64_t n) {
#if defined(OPS_CPU_HAS_F16C)
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
    for (; i < n; ++i) dst[i] = _cvtsh_ss(static_cast<unsigned short>(src[i]));
#else
    ggml_fp16_to_fp32_row(src, dst, n);
#endif
}

inline float ops_cpu_bf16_to_f32(ggml_bf16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h.bits) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Bit-identical to ggml_compute_fp32_to_bf16 (round to nearest even, quiet NaN).
inline ggml_bf16_t ops_cpu_f32_to_bf16(float s) {
    ggml_bf16_t h;
    uint32_t bits;
    std::memcpy(&bits, &s, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        h.bits = static_cast<uint16_t>((bits >> 16) | 64u);
        return h;
    }
    h.bits = static_cast<uint16_t>((bits + (0x7fffu + ((bits >> 16) & 1u))) >> 16);
    return h;
}

inline void ops_cpu_bf16_to_f32_row(const ggml_bf16_t* src, float* dst, int64_t n) {
#if defined(OPS_CPU_HAS_AVX2)
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256i w = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(w));
    }
    for (; i < n; ++i) dst[i] = ops_cpu_bf16_to_f32(src[i]);
#else
    ggml_bf16_to_fp32_row(src, dst, n);
#endif
}
