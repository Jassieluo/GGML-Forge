#pragma once

#include "ggml-backend.h"
#include <bit>
#include <cstdint>

// Lightweight BF16 value type for the SYCL ND kernels: 16-bit storage with
// round-to-nearest-even float<->bf16 conversion and implicit float conversion
// and construction so it can be used as a kernel value type like ::sycl::half.
struct ops_sycl_bf16 {
    uint16_t bits = 0;

    ops_sycl_bf16() = default;
    ops_sycl_bf16(float value) : bits(ops_sycl_bf16_from_float(value)) {}
    operator float() const { return ops_sycl_bf16_to_float(bits); }

    static inline uint16_t ops_sycl_bf16_from_float(float value) {
        const uint32_t raw = std::bit_cast<uint32_t>(value);
        if ((raw & 0x7FFFFFFFu) > 0x7F800000u) { // NaN -> quiet
            return static_cast<uint16_t>((raw >> 16) | 64u);
        }
        return static_cast<uint16_t>((raw + 0x7FFFu + ((raw >> 16) & 1u)) >> 16);
    }
    static inline float ops_sycl_bf16_to_float(uint16_t bits) {
        return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
    }
};

// Runtime bridge symbols resolved from ggml-sycl.dll.

typedef void* (*pfn_bridge_sycl_get_queue_t)(ggml_backend_t);
typedef bool (*pfn_bridge_sycl_dequantize_t)(ggml_backend_t, const struct ggml_tensor *, void *, enum ggml_type);
typedef void* (*pfn_bridge_sycl_pool_alloc_t)(ggml_backend_t, size_t, size_t*);
typedef void (*pfn_bridge_sycl_pool_free_t)(ggml_backend_t, void*, size_t);

extern pfn_bridge_sycl_get_queue_t g_bridge_sycl_get_queue;
extern pfn_bridge_sycl_dequantize_t g_bridge_sycl_dequantize;
extern pfn_bridge_sycl_pool_alloc_t g_bridge_sycl_pool_alloc;
extern pfn_bridge_sycl_pool_free_t g_bridge_sycl_pool_free;

inline void * ggml_ops_ext_bridge_sycl_get_queue(ggml_backend_t backend) {
    return g_bridge_sycl_get_queue ? g_bridge_sycl_get_queue(backend) : nullptr;
}

inline bool ggml_ops_ext_bridge_sycl_dequantize(
    ggml_backend_t backend, const struct ggml_tensor * src, void * dst, enum ggml_type dst_type
) {
    return g_bridge_sycl_dequantize && g_bridge_sycl_dequantize(backend, src, dst, dst_type);
}

template <typename T>
class ops_sycl_pool_alloc {
public:
    explicit ops_sycl_pool_alloc(ggml_backend_t backend) : backend_(backend) {}
    ~ops_sycl_pool_alloc() { reset(); }

    ops_sycl_pool_alloc(const ops_sycl_pool_alloc&) = delete;
    ops_sycl_pool_alloc& operator=(const ops_sycl_pool_alloc&) = delete;

    bool alloc(size_t count) {
        reset();
        ptr_ = g_bridge_sycl_pool_alloc
            ? static_cast<T*>(g_bridge_sycl_pool_alloc(backend_, count * sizeof(T), &actual_size_))
            : nullptr;
        return ptr_ != nullptr;
    }

    void reset() {
        if (ptr_ && g_bridge_sycl_pool_free) {
            g_bridge_sycl_pool_free(backend_, ptr_, actual_size_);
        }
        ptr_ = nullptr;
        actual_size_ = 0;
    }

    T* get() const { return ptr_; }

private:
    ggml_backend_t backend_ = nullptr;
    T* ptr_ = nullptr;
    size_t actual_size_ = 0;
};

namespace ggml_ops_ext {
namespace sycl {

// SAMPLE_DIST keeps (logit, index) pairs in shared local memory for a
// single-work-group bitonic sort: pow2-padded pairs * 8 bytes = 32 KiB at this
// cap, within the 64 KiB SLM of the target iGPU. Shared between the kernel
// (sample_dist.cpp) and the supports_ probe (ops_sycl.cpp).
inline constexpr int64_t ops_sycl_sample_dist_max_vocab = 4096;

// FFT / STFT / ISTFT up to this n_fft keep two float[n_fft] arrays in shared
// local memory per work-group for the radix-2 transform: 2 * 4096 * 4 B =
// 32 KiB at this threshold, within the 64 KiB SLM of the target iGPU. Larger
// powers of two use the pool-allocated global-memory radix-2 fallback in
// stft.cpp.
inline constexpr int64_t ops_sycl_spectral_max_n_fft = 4096;

// Up to this many frames the prefix sum ((frames + 1) int32) fits the
// work-group local memory; larger inputs use the pool-allocated global prefix
// fallback in length_regulate.cpp.
inline constexpr int64_t ops_sycl_length_regulate_max_frames = 4096;

// GRU / LSTM recurrence runs in a single work-group keeping h (+ c for LSTM)
// and the per-step gate scratch in shared local memory up to this threshold:
// LSTM worst case (1 + 1 + 4) * hidden floats = 24 KiB at 1024, within the
// 64 KiB SLM of the target iGPU. Larger hidden sizes spill state to a
// pool-allocated global-memory buffer in recurrent.cpp.
inline constexpr int64_t ops_sycl_recurrent_max_hidden = 1024;

void register_backend();

} // namespace sycl
} // namespace ggml_ops_ext
