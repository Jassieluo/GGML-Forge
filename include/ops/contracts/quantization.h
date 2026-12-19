#pragma once

#include "ops/types.h"

#include <array>
#include <cctype>
#include <cstddef>
#include <string_view>

namespace ggml_ops_ext {

// Describes how a persistent tensor is consumed. This is an execution
// contract, not an export preference: listed types are read directly by the
// operator on every supported project backend.
enum class ops_parameter_usage : uint8_t {
    generic,
    opaque_storage,
    linear_weight,
    embedding_weight,
    conv1d_weight,
    conv2d_weight,
    conv_transpose1d_weight,
    conv_transpose2d_weight,
    conv3d_weight,
    conv_transpose3d_weight,
    bias,
    norm_affine,
    scalar,
    relative_position,
    lookup_table,
};

struct ops_storage_capability {
    std::array<ggml_type, 16> direct_types = {};
    size_t direct_type_count = 0;
    ops_weight_layout quantized_layout = ops_weight_layout::native;

    constexpr bool supports(ggml_type type) const noexcept {
        for (size_t i = 0; i < direct_type_count; ++i) {
            if (direct_types[i] == type) return true;
        }
        return false;
    }
};

constexpr bool ops_is_supported_quant_weight(ggml_type type) noexcept {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

constexpr const char* ops_storage_type_name(ggml_type type) noexcept {
    switch (type) {
        case GGML_TYPE_Q2_K: return "Q2_K";
        case GGML_TYPE_Q3_K: return "Q3_K";
        case GGML_TYPE_Q4_K: return "Q4_K";
        case GGML_TYPE_Q5_K: return "Q5_K";
        case GGML_TYPE_Q6_K: return "Q6_K";
        case GGML_TYPE_Q4_0: return "Q4_0";
        case GGML_TYPE_Q4_1: return "Q4_1";
        case GGML_TYPE_Q5_0: return "Q5_0";
        case GGML_TYPE_Q5_1: return "Q5_1";
        case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_IQ4_NL: return "IQ4_NL";
        case GGML_TYPE_IQ4_XS: return "IQ4_XS";
        case GGML_TYPE_MXFP4: return "MXFP4";
        case GGML_TYPE_BF16: return "BF16";
        case GGML_TYPE_F16: return "F16";
        case GGML_TYPE_F32: return "F32";
        default: return "UNKNOWN";
    }
}

namespace detail {

constexpr bool eq_ascii_upper(std::string_view input, std::string_view upper_literal) noexcept {
    if (input.size() != upper_literal.size()) {
        return false;
    }
    for (size_t i = 0; i < input.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(input[i]);
        if (c >= 'a' && c <= 'z') {
            c = static_cast<unsigned char>(c - ('a' - 'A'));
        }
        if (static_cast<char>(c) != upper_literal[i]) {
            return false;
        }
    }
    return true;
}

inline constexpr std::array<ggml_type, 16> kAllDirectStorageTypes = {
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0,
    GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_BF16, GGML_TYPE_F16,
    GGML_TYPE_F32, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4,
};

} // namespace detail

constexpr ggml_type ops_parse_storage_type(std::string_view name) noexcept {
    for (ggml_type t : detail::kAllDirectStorageTypes) {
        if (detail::eq_ascii_upper(name, ops_storage_type_name(t))) {
            return t;
        }
    }
    return GGML_TYPE_COUNT;
}

constexpr ops_storage_capability ops_direct_storage_capability(
    ops_parameter_usage usage
) noexcept {
    using U = ops_parameter_usage;
    switch (usage) {
        case U::linear_weight:
        case U::opaque_storage:
            return {detail::kAllDirectStorageTypes, 16, ops_weight_layout::native};
        case U::embedding_weight:
            // IQ4_NL and MXFP4 remain excluded because CUDA GET_ROWS requires
            // ne[0] % QK_K == 0 for those 32-value block types.
            return {{{GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
                      GGML_TYPE_Q6_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0,
                      GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS,
                      GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32}},
                    14, ops_weight_layout::native};
        case U::conv1d_weight:
        case U::conv_transpose1d_weight:
            return {detail::kAllDirectStorageTypes, 16, ops_weight_layout::channel_rows};
        case U::conv2d_weight:
            return {detail::kAllDirectStorageTypes, 16, ops_weight_layout::flexible_rows};
        case U::conv_transpose2d_weight:
        case U::conv3d_weight:
        case U::conv_transpose3d_weight:
            return {detail::kAllDirectStorageTypes, 16, ops_weight_layout::flattened_rows};
        case U::generic:
        case U::relative_position:
            return {{{GGML_TYPE_F16, GGML_TYPE_F32}}, 2, ops_weight_layout::native};
        case U::bias:
        case U::norm_affine:
        case U::scalar:
        case U::lookup_table:
            return {{{GGML_TYPE_F32}}, 1, ops_weight_layout::native};
    }
    return {};
}

} // namespace ggml_ops_ext
