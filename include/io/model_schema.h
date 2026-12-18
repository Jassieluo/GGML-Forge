#pragma once

#include "ggml.h"
#include "ops/contracts/quantization.h"
#include "tensor/types.h"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace io {

enum class ParameterPresence {
    required,
    optional,
};

enum class ParameterSensitivity {
    low,
    normal,
    high,
};

struct ParameterSchema {
    std::string path;
    std::optional<tensor::Shape> logical_shape;
    ParameterPresence presence = ParameterPresence::required;
    ggml_ops_ext::ops_parameter_usage usage = ggml_ops_ext::ops_parameter_usage::generic;
    ParameterSensitivity sensitivity = ParameterSensitivity::normal;
    std::vector<ggml_type> direct_storage_types;
    ggml_ops_ext::ops_weight_layout quantized_layout = ggml_ops_ext::ops_weight_layout::native;

    bool required() const noexcept { return presence == ParameterPresence::required; }
    bool supports_direct_storage(ggml_type type) const noexcept;
};

class ModelSchema {
public:
    template <typename Mod>
    static ModelSchema from(const Mod& module) {
        ModelSchema result;
        module.for_each_parameter([&](std::string_view path, const auto& parameter) {
            const ggml_ops_ext::ops_storage_capability capability = parameter.storage_capability();
            ParameterSchema item;
            item.path = path;
            item.logical_shape = parameter.spec().logical_shape;
            item.presence = parameter.spec().presence;
            item.usage = parameter.spec().usage;
            item.sensitivity = parameter.sensitivity();
            item.quantized_layout = capability.quantized_layout;
            item.direct_storage_types.reserve(capability.direct_type_count);
            for (size_t i = 0; i < capability.direct_type_count; ++i) {
                item.direct_storage_types.push_back(capability.direct_types[i]);
            }
            result.add_parameter(std::move(item));
        });
        return result;
    }

    void add_parameter(ParameterSchema item) { parameters_.push_back(std::move(item)); }
    const std::vector<ParameterSchema>& parameters() const noexcept { return parameters_; }
    const ParameterSchema* find(std::string_view path) const noexcept;
    std::string to_json() const;

private:
    std::vector<ParameterSchema> parameters_;
};

const char* parameter_usage_name(ggml_ops_ext::ops_parameter_usage usage) noexcept;
const char* parameter_sensitivity_name(ParameterSensitivity sensitivity) noexcept;
const char* weight_layout_name(ggml_ops_ext::ops_weight_layout layout) noexcept;

} // namespace io
