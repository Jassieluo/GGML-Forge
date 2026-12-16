#pragma once

#include "quant_types.h"

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace quantize {

void quantize_file(
    const std::filesystem::path& input_path,
    const std::filesystem::path& output_path,
    const std::string& target_upper,
    const std::unordered_map<std::string, SchemaEntry>* schema_map,
    const QuantPolicy& policy,
    const std::unordered_map<std::string, std::vector<float>>* imatrix_map,
    int num_threads
);

} // namespace quantize
