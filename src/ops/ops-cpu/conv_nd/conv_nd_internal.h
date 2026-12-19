#pragma once

#include "ops/ops.h"
#include "ops/cpu.h"
#include "../f16_convert.h"

#include <cstddef>
#include <cstdint>

#if defined(_MSC_VER)
#define FORGE_CONV_ND_ALWAYS_INLINE
#else
#define FORGE_CONV_ND_ALWAYS_INLINE __attribute__((always_inline))
#endif

namespace ggml_ops_ext::cpu::conv_nd_detail {

inline float load_float(const ggml_tensor* tensor, size_t offset) {
    const char* data = static_cast<const char*>(tensor->data) + offset;
    switch (tensor->type) {
        case GGML_TYPE_F32: return *reinterpret_cast<const float*>(data);
        case GGML_TYPE_F16: return ops_cpu_f16_to_f32(*reinterpret_cast<const ggml_fp16_t*>(data));
        case GGML_TYPE_BF16: return ops_cpu_bf16_to_f32(*reinterpret_cast<const ggml_bf16_t*>(data));
        default: return 0.0f;
    }
}

template <ggml_type Type>
inline float load_activation(const ggml_tensor* tensor, size_t offset) {
    const char* data = static_cast<const char*>(tensor->data) + offset;
    if constexpr (Type == GGML_TYPE_F32) {
        return *reinterpret_cast<const float*>(data);
    } else if constexpr (Type == GGML_TYPE_F16) {
        return ops_cpu_f16_to_f32(*reinterpret_cast<const ggml_fp16_t*>(data));
    } else {
        return ops_cpu_bf16_to_f32(*reinterpret_cast<const ggml_bf16_t*>(data));
    }
}

template <ggml_type Type>
inline void store_activation(ggml_tensor* tensor, size_t offset, float value) {
    char* data = static_cast<char*>(tensor->data) + offset;
    if constexpr (Type == GGML_TYPE_F32) {
        *reinterpret_cast<float*>(data) = value;
    } else if constexpr (Type == GGML_TYPE_F16) {
        *reinterpret_cast<ggml_fp16_t*>(data) = ops_cpu_f32_to_f16(value);
    } else {
        *reinterpret_cast<ggml_bf16_t*>(data) = ops_cpu_f32_to_bf16(value);
    }
}

inline size_t activation_offset(
    const ggml_tensor* tensor, int dims, int64_t x, int64_t y, int64_t z,
    int64_t channel, int64_t batch, const ops_conv_nd_desc& desc
) {
    if (dims == 2) {
        return batch * tensor->nb[3] + channel * tensor->nb[2] + y * tensor->nb[1] + x * tensor->nb[0];
    }
    const int64_t flat = x + desc.input_size[0] * (y + desc.input_size[1] * z);
    return batch * tensor->nb[2] + channel * tensor->nb[1] + flat * tensor->nb[0];
}

inline size_t output_offset(
    const ggml_tensor* tensor, int dims, int64_t x, int64_t y, int64_t z,
    int64_t channel, int64_t batch, const ops_conv_nd_desc& desc
) {
    if (dims == 2) {
        return batch * tensor->nb[3] + channel * tensor->nb[2] + y * tensor->nb[1] + x * tensor->nb[0];
    }
    const int64_t flat = x + desc.output_size[0] * (y + desc.output_size[1] * z);
    return batch * tensor->nb[2] + channel * tensor->nb[1] + flat * tensor->nb[0];
}

inline bool decode_weight_row(
    const ggml_tensor* weight, int64_t kernel_index, int64_t outer,
    int64_t row_elements, float* output
) {
    const char* row = static_cast<const char*>(weight->data) +
        kernel_index * weight->nb[1] + outer * weight->nb[2];
    if (ggml_is_quantized(weight->type)) {
        const ggml_type_traits* traits = ggml_get_type_traits(weight->type);
        if (!traits || !traits->to_float || row_elements % traits->blck_size != 0) return false;
        traits->to_float(row, output, row_elements);
        return true;
    }
    if (weight->type == GGML_TYPE_F16 && weight->nb[0] == sizeof(ggml_fp16_t)) {
        ops_cpu_f16_to_f32_row(reinterpret_cast<const ggml_fp16_t*>(row), output, row_elements);
        return true;
    }
    for (int64_t i = 0; i < row_elements; ++i) {
        output[i] = load_float(weight, static_cast<size_t>(row - static_cast<const char*>(weight->data)) + i * weight->nb[0]);
    }
    return true;
}

inline bool decode_flattened_row(
    const ggml_tensor* weight, int64_t row_index, int64_t row_elements, float* output
) {
    const char* row = static_cast<const char*>(weight->data) + row_index * weight->nb[1];
    if (ggml_is_quantized(weight->type)) {
        const ggml_type_traits* traits = ggml_get_type_traits(weight->type);
        if (!traits || !traits->to_float || row_elements % traits->blck_size != 0) return false;
        traits->to_float(row, output, row_elements);
        return true;
    }
    if (weight->type == GGML_TYPE_F16 && weight->nb[0] == sizeof(ggml_fp16_t)) {
        ops_cpu_f16_to_f32_row(reinterpret_cast<const ggml_fp16_t*>(row), output, row_elements);
        return true;
    }
    for (int64_t i = 0; i < row_elements; ++i) {
        output[i] = load_float(weight, row_index * weight->nb[1] + i * weight->nb[0]);
    }
    return true;
}

bool execute_pointwise_f32(
    ggml_backend_t backend, ggml_tensor* node, const ops_conv_nd_node_params& params,
    const ops_conv_nd_desc& desc
);

bool execute_pointwise_transposed_f32(
    ggml_backend_t backend, ggml_tensor* node, const ops_conv_nd_node_params& params,
    const ops_conv_nd_desc& desc
);

bool execute_pointwise_quantized_f32(
    ggml_backend_t backend, ggml_tensor* node, const ops_conv_nd_node_params& params,
    const ops_conv_nd_desc& desc
);

bool execute_pointwise_transposed_quantized_f32(
    ggml_backend_t backend, ggml_tensor* node, const ops_conv_nd_node_params& params,
    const ops_conv_nd_desc& desc
);

template <ggml_type InputType>
bool execute_forward_tiled_gemm(
    ggml_backend_t backend, ggml_tensor* node, const ops_conv_nd_node_params& params,
    const ops_conv_nd_desc& desc
);

template <ggml_type InputType>
bool execute_transposed_tiled_gemm(
    ggml_backend_t backend, ggml_tensor* node, const ops_conv_nd_node_params& params,
    const ops_conv_nd_desc& desc
);

} // namespace ggml_ops_ext::cpu::conv_nd_detail
