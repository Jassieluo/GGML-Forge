#pragma once

#include "ops/ops.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

// ────────────────────────────────────────────────────────────
// Bridge function pointer types (resolved at runtime from
// ggml-cuda.dll via GetProcAddress, since ggml-cuda is a
// MODULE_LIBRARY with no import library).
// ────────────────────────────────────────────────────────────

typedef int (*pfn_bridge_cuda_get_device_t)(ggml_backend_t);
typedef void* (*pfn_bridge_cuda_get_stream_t)(ggml_backend_t);
typedef void* (*pfn_bridge_cuda_get_cublas_t)(ggml_backend_t);
typedef bool (*pfn_bridge_cuda_dequantize_t)(ggml_backend_t, const struct ggml_tensor *, void *, enum ggml_type);

// Initialized in ops_cuda.cu :: register_backend()
extern pfn_bridge_cuda_get_device_t g_bridge_cuda_get_device;
extern pfn_bridge_cuda_get_stream_t g_bridge_cuda_get_stream;
extern pfn_bridge_cuda_get_cublas_t g_bridge_cuda_get_cublas;
extern pfn_bridge_cuda_dequantize_t g_bridge_cuda_dequantize;

// Inline wrappers — call through the function pointers.
// Safer to use than the raw pointers directly in kernel code.
inline int ggml_ops_ext_bridge_cuda_get_device(ggml_backend_t backend) {
    return g_bridge_cuda_get_device ? g_bridge_cuda_get_device(backend) : 0;
}

inline cudaStream_t ggml_ops_ext_bridge_cuda_get_stream(ggml_backend_t backend) {
    return g_bridge_cuda_get_stream
        ? (cudaStream_t)g_bridge_cuda_get_stream(backend)
        : nullptr;
}

inline cublasHandle_t ggml_ops_ext_bridge_cuda_get_cublas(ggml_backend_t backend) {
    return g_bridge_cuda_get_cublas
        ? (cublasHandle_t)g_bridge_cuda_get_cublas(backend)
        : nullptr;
}

inline bool ggml_ops_ext_bridge_cuda_dequantize(
    ggml_backend_t backend, const struct ggml_tensor * src, void * dst, enum ggml_type dst_type
) {
    return g_bridge_cuda_dequantize && g_bridge_cuda_dequantize(backend, src, dst, dst_type);
}
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/convert.cuh"
#undef CUDA_CHECK
#define CUDA_CHECK(err)                                                        \
    do {                                                                       \
        cudaError_t e = (err);                                                 \
        if (e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA Error: %s at %s:%d\n",                       \
                    cudaGetErrorString(e), __FILE__, __LINE__);                \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#undef CUBLAS_CHECK
#define CUBLAS_CHECK(err)                                                      \
    do {                                                                       \
        cublasStatus_t e = (err);                                              \
        if (e != CUBLAS_STATUS_SUCCESS) {                                      \
            fprintf(stderr, "cuBLAS Error: %d at %s:%d\n",                     \
                    (int)e, __FILE__, __LINE__);                               \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

namespace ggml_ops_ext {
namespace cuda {

// Custom kernels for weight conversion on the fly
static __global__ void convert_f16_to_f32_kernel(const half* src, float* dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __half2float(src[idx]);
    }
}

static __global__ void convert_bf16_to_f32_kernel(const unsigned short* src, float* dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned int val = ((unsigned int)src[idx]) << 16;
        dst[idx] = *reinterpret_cast<float*>(&val);
    }
}

struct OpsCudaStreamArena {
    int device = 0;
    cudaStream_t stream = nullptr;
    uint8_t* base = nullptr;
    size_t capacity = 0;
    size_t offset = 0;
    size_t active_allocs = 0;
    std::vector<uint8_t*> retired_blocks;
};

struct OpsCudaScratchRegistry {
    std::mutex mutex;
    std::unordered_map<uint64_t, OpsCudaStreamArena*> arenas;

    OpsCudaStreamArena* get_or_create(int device, cudaStream_t stream) {
        static thread_local int cached_device = -1;
        static thread_local cudaStream_t cached_stream = reinterpret_cast<cudaStream_t>(uintptr_t(-1));
        static thread_local OpsCudaStreamArena* cached_arena = nullptr;
        if (cached_arena && cached_device == device && cached_stream == stream) {
            return cached_arena;
        }
        const uint64_t key =
            (static_cast<uint64_t>(static_cast<uint32_t>(device)) * 11400714819323198485ULL) ^
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stream));
        std::lock_guard<std::mutex> lock(mutex);
        auto it = arenas.find(key);
        if (it == arenas.end() || it->second->device != device || it->second->stream != stream) {
            // Handle rare hash collisions deterministically with linear probing if needed.
            uint64_t probe = key;
            while (true) {
                auto found = arenas.find(probe);
                if (found == arenas.end()) {
                    auto* arena = new OpsCudaStreamArena{};
                    arena->device = device;
                    arena->stream = stream;
                    arenas.emplace(probe, arena);
                    it = arenas.find(probe);
                    break;
                }
                if (found->second->device == device && found->second->stream == stream) {
                    it = found;
                    break;
                }
                ++probe;
            }
        }
        cached_device = device;
        cached_stream = stream;
        cached_arena = it->second;
        return cached_arena;
    }
};

inline OpsCudaScratchRegistry& get_ops_cuda_scratch_registry() {
    static OpsCudaScratchRegistry registry;
    return registry;
}

// Persistent per-(device, stream) bump scratch arena with stream-ordered async
// fallback during CUDA Graph capture when capacity unexpectedly grows.
template <typename T>
class ops_cuda_alloc {
    T* ptr = nullptr;
    cudaStream_t stream;
    OpsCudaStreamArena* arena = nullptr;
    uint8_t* allocated_base = nullptr;
    size_t prev_offset = 0;
    bool active = false;
    bool fallback_async = false;

    void release() {
        if (!active) return;
        if (fallback_async) {
            if (ptr) {
                cudaFreeAsync(ptr, stream);
            }
        } else if (arena) {
            if (arena->active_allocs > 0) {
                --arena->active_allocs;
            }
            if (arena->active_allocs == 0) {
                arena->offset = 0;
            } else if (arena->base == allocated_base) {
                arena->offset = prev_offset;
            }
        }
        ptr = nullptr;
        allocated_base = nullptr;
        prev_offset = 0;
        active = false;
        fallback_async = false;
    }

public:
    ops_cuda_alloc(cudaStream_t stream) : stream(stream) {}
    ops_cuda_alloc(const ops_cuda_alloc&) = delete;
    ops_cuda_alloc& operator=(const ops_cuda_alloc&) = delete;

    ~ops_cuda_alloc() {
        release();
    }

    bool alloc(size_t n) {
        release();
        if (n == 0) {
            return true;
        }
        const size_t bytes = n * sizeof(T);
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) {
            device = 0;
        }
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool is_capturing =
            (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
            (cap_status != cudaStreamCaptureStatusNone);

        arena = get_ops_cuda_scratch_registry().get_or_create(device, stream);
        if (!is_capturing && arena->active_allocs == 0 && !arena->retired_blocks.empty()) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (uint8_t* old_ptr : arena->retired_blocks) {
                cudaFree(old_ptr);
            }
            arena->retired_blocks.clear();
        }

        const size_t saved_offset = arena->offset;
        const size_t aligned_offset = (saved_offset + 255u) & ~size_t(255);
        if (arena->base != nullptr && aligned_offset + bytes <= arena->capacity) {
            ptr = reinterpret_cast<T*>(arena->base + aligned_offset);
            allocated_base = arena->base;
            prev_offset = saved_offset;
            arena->offset = aligned_offset + bytes;
            ++arena->active_allocs;
            active = true;
            fallback_async = false;
            return true;
        }

        if (is_capturing) {
            const cudaError_t err = cudaMallocAsync(&ptr, bytes, stream);
            if (err != cudaSuccess) {
                fprintf(stderr, "CUDA Error: %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__);
                ptr = nullptr;
                return false;
            }
            active = true;
            fallback_async = true;
            return true;
        }

        const size_t min_cap = std::max(bytes, std::max<size_t>(size_t(4) << 20, arena->capacity * 2));
        const size_t align_mb = size_t(1) << 20;
        const size_t new_cap = (min_cap + align_mb - 1) & ~(align_mb - 1);

        if (arena->base != nullptr) {
            if (arena->active_allocs == 0) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaFree(arena->base);
                arena->base = nullptr;
                for (uint8_t* old_ptr : arena->retired_blocks) {
                    cudaFree(old_ptr);
                }
                arena->retired_blocks.clear();
            } else {
                arena->retired_blocks.push_back(arena->base);
                arena->base = nullptr;
            }
        }

        uint8_t* new_base = nullptr;
        const cudaError_t err = cudaMalloc(&new_base, new_cap);
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA Error: %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__);
            arena->capacity = 0;
            arena->offset = 0;
            ptr = nullptr;
            return false;
        }

        arena->base = new_base;
        arena->capacity = new_cap;
        arena->offset = bytes;
        ptr = reinterpret_cast<T*>(new_base);
        allocated_base = new_base;
        prev_offset = saved_offset;
        ++arena->active_allocs;
        active = true;
        fallback_async = false;
        return true;
    }

    T* get() const { return ptr; }
};

} // namespace cuda
} // namespace ggml_ops_ext
