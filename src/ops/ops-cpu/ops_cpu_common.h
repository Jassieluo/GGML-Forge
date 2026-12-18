#pragma once
#include "ggml.h"
#include "f16_convert.h"
#include <type_traits>

template <typename T>
inline float read_val(const T* ptr) {
    if constexpr (std::is_same_v<T, ggml_fp16_t>) {
        return ops_cpu_f16_to_f32(*ptr);
    } else {
        return (float)(*ptr);
    }
}

template <typename T>
inline void write_val(T* ptr, float val) {
    if constexpr (std::is_same_v<T, ggml_fp16_t>) {
        *ptr = ops_cpu_f32_to_f16(val);
    } else {
        *ptr = (T)val;
    }
}
