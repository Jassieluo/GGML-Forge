#pragma once
// Hardware fp16 conversion helpers for the CPU ops.
//
// ggml_fp16_to_fp32() is a software bit-twiddling routine. On AVX2/F16C builds
// the conversion can use the F16C instruction instead, which is ~3x faster in
// the per-element gather loops of the convolution kernels (measured on
// conv_nd f16 fill/weight decode).
#include "ggml.h"
#include <cstdint>

#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
#include <immintrin.h>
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
