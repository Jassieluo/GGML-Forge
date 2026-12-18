#include "io/model_schema.h"

#include "ops/contracts/quantization.h"

#include <sstream>

namespace io {

bool ParameterSchema::supports_direct_storage(ggml_type type) const noexcept {
    for (ggml_type candidate : direct_storage_types) {
        if (candidate == type) return true;
    }
    return false;
}

const ParameterSchema* ModelSchema::find(std::string_view path) const noexcept {
    for (const ParameterSchema& parameter : parameters_) {
        if (parameter.path == path) return &parameter;
    }
    return nullptr;
}

std::string ModelSchema::to_json() const {
    std::ostringstream output;
    output << "{\"parameters\":[";
    for (size_t index = 0; index < parameters_.size(); ++index) {
        const ParameterSchema& parameter = parameters_[index];
        if (index != 0) output << ',';
        output << "{\"path\":\"" << parameter.path
               << "\",\"required\":" << (parameter.required() ? "true" : "false")
               << ",\"usage\":\"" << parameter_usage_name(parameter.usage)
               << "\",\"sensitivity\":\"" << parameter_sensitivity_name(parameter.sensitivity)
               << "\",\"direct_storage_types\":[";
        for (size_t type_index = 0; type_index < parameter.direct_storage_types.size(); ++type_index) {
            if (type_index != 0) output << ',';
            output << '\"' << ggml_ops_ext::ops_storage_type_name(parameter.direct_storage_types[type_index]) << '\"';
        }
        output << "],\"quantized_layout\":\"" << weight_layout_name(parameter.quantized_layout) << '\"';
        if (parameter.logical_shape) {
            output << ",\"logical_shape\":[";
            for (size_t dim = 0; dim < parameter.logical_shape->size(); ++dim) {
                if (dim != 0) output << ',';
                output << (*parameter.logical_shape)[dim];
            }
            output << ']';
        }
        output << '}';
    }
    output << "]}";
    return output.str();
}

const char* parameter_usage_name(ggml_ops_ext::ops_parameter_usage usage) noexcept {
    using U = ggml_ops_ext::ops_parameter_usage;
    switch (usage) {
        case U::generic: return "generic";
        case U::opaque_storage: return "opaque_storage";
        case U::linear_weight: return "linear_weight";
        case U::embedding_weight: return "embedding_weight";
        case U::conv1d_weight: return "conv1d_weight";
        case U::conv2d_weight: return "conv2d_weight";
        case U::conv_transpose1d_weight: return "conv_transpose1d_weight";
        case U::conv_transpose2d_weight: return "conv_transpose2d_weight";
        case U::conv3d_weight: return "conv3d_weight";
        case U::conv_transpose3d_weight: return "conv_transpose3d_weight";
        case U::bias: return "bias";
        case U::norm_affine: return "norm_affine";
        case U::scalar: return "scalar";
        case U::relative_position: return "relative_position";
        case U::lookup_table: return "lookup_table";
    }
    return "unknown";
}

const char* parameter_sensitivity_name(ParameterSensitivity sensitivity) noexcept {
    switch (sensitivity) {
        case ParameterSensitivity::low: return "low";
        case ParameterSensitivity::normal: return "normal";
        case ParameterSensitivity::high: return "high";
    }
    return "unknown";
}

const char* weight_layout_name(ggml_ops_ext::ops_weight_layout layout) noexcept {
    using L = ggml_ops_ext::ops_weight_layout;
    switch (layout) {
        case L::native: return "native";
        case L::channel_rows: return "channel_rows";
        case L::flattened_rows: return "flattened_rows";
        case L::flexible_rows: return "flexible_rows";
        case L::backend_prepared: return "backend_prepared";
    }
    return "unknown";
}

} // namespace io
