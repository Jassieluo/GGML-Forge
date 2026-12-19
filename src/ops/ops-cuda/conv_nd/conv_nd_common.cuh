#pragma once

#include "../ops_cuda_common.cuh"
#include "../quantized_conv.cuh"

#include <cuda_bf16.h>
#include <atomic>

namespace ggml_ops_ext::cuda {

inline bool conv_nd_tensor_cores_available(int device) {
    static std::atomic<int> cached[64]{};
    if (device < 0 || device >= 64) return false;
    int value = cached[device].load(std::memory_order_acquire);
    if (value == 0) {
        int major = 0;
        const bool available = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major >= 7;
        value = available ? 2 : 1;
        cached[device].store(value, std::memory_order_release);
    }
    return value == 2;
}

template <typename T>
__device__ float conv_nd_to_float(T value) { return static_cast<float>(value); }
template <>
__device__ float conv_nd_to_float<half>(half value) { return __half2float(value); }
template <>
__device__ float conv_nd_to_float<__nv_bfloat16>(__nv_bfloat16 value) { return __bfloat162float(value); }

template <typename T>
__device__ T conv_nd_from_float(float value) { return static_cast<T>(value); }
template <>
__device__ half conv_nd_from_float<half>(float value) { return __float2half(value); }
template <>
__device__ __nv_bfloat16 conv_nd_from_float<__nv_bfloat16>(float value) { return __float2bfloat16(value); }

template <int QuantType, typename WeightT>
__device__ float conv_nd_weight(
    const void* weight, int64_t kernel, int64_t outer, int64_t inner,
    int64_t row_elements, int64_t kernel_volume, ops_weight_layout layout,
    size_t nb0, size_t nb1, size_t nb2
) {
    if constexpr (QuantType >= 0) {
        const int64_t row = layout == ops_weight_layout::flattened_rows ? outer : outer * kernel_volume + kernel;
        const int64_t column = layout == ops_weight_layout::flattened_rows ? inner * kernel_volume + kernel : inner;
        return load_quantized_row_value<static_cast<ggml_type>(QuantType)>(
            weight, row, column, row_elements);
    } else {
        const char* address = layout == ops_weight_layout::flattened_rows
            ? static_cast<const char*>(weight) + outer * nb1 + (inner * kernel_volume + kernel) * nb0
            : static_cast<const char*>(weight) + outer * nb2 + kernel * nb1 + inner * nb0;
        return conv_nd_to_float(*reinterpret_cast<const WeightT*>(address));
    }
}

} // namespace ggml_ops_ext::cuda
