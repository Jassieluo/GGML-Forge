#pragma once

#include "ggml.h"
#include "ops/contracts/quantization.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

namespace quantize {

struct SchemaEntry {
    std::string path;
    bool required = true;
    std::string usage;
    std::string sensitivity = "normal";
    std::vector<ggml_type> allowed_types;
    std::string quantized_layout = "native";
    std::vector<int64_t> logical_shape;
};

struct PolicyRule {
    bool has_roles = false;
    std::vector<std::string> roles;
    bool has_sensitivities = false;
    std::vector<std::string> sensitivities;
    bool has_name_regex = false;
    std::regex name_regex;
    std::vector<ggml_type> types;
};

struct QuantPolicy {
    std::string target_name;
    std::string name;
    std::vector<PolicyRule> rules;
};

struct TensorPlan {
    std::string name;
    ggml_type in_type = GGML_TYPE_F32;
    ggml_type out_type = GGML_TYPE_F32;
    int in_n_dims = 1;
    int out_n_dims = 1;
    int64_t in_ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    int64_t out_ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    uint64_t in_offset = 0;
    size_t in_nbytes = 0;
    bool channel_rows = false;
    bool flattened_rows = false;
    std::vector<int64_t> orig_logical_shape;
};

inline std::string to_upper_ascii(std::string_view input) {
    std::string out(input);
    for (char& ch : out) {
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    return out;
}

inline std::string to_lower_ascii(std::string_view input) {
    std::string out(input);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

inline bool is_supported_target(const std::string& upper) {
    if (upper == "Q4_K_M" || upper == "Q5_K_M") {
        return true;
    }
    return ggml_ops_ext::ops_parse_storage_type(upper) != GGML_TYPE_COUNT;
}

inline bool is_audio_conv_usage(std::string_view usage) {
    return usage == "conv1d_weight" || usage == "conv_transpose1d_weight";
}

inline void append_unique(std::vector<ggml_type>& out, ggml_type t) {
    if (t != GGML_TYPE_COUNT && std::find(out.begin(), out.end(), t) == out.end()) {
        out.push_back(t);
    }
}

} // namespace quantize
