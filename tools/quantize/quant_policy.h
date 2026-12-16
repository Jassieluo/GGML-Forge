#pragma once

#include "quant_types.h"

#include <filesystem>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace quantize {

std::unordered_map<std::string, SchemaEntry> load_schema_file(const std::filesystem::path& path);
QuantPolicy load_policy_file(const std::filesystem::path& path, const std::string& target_upper);
std::unordered_map<std::string, std::vector<float>> load_imatrix_file(const std::filesystem::path& path);

std::vector<ggml_type> infer_allowed_types_without_schema(std::string_view name, int n_dims);

ggml_type select_tensor_type(
    const TensorPlan& plan,
    std::string_view usage,
    std::string_view sensitivity,
    std::string_view q_layout,
    const std::vector<ggml_type>& allowed,
    int row_ndim,
    int64_t row_ne0,
    const std::string& target_upper,
    const QuantPolicy& policy,
    const std::unordered_map<std::string, std::vector<float>>* imatrix_map,
    const std::map<std::string, std::vector<int64_t>>& logical_shapes
);

} // namespace quantize
