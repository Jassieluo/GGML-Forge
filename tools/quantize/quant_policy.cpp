#include "quant_policy.h"

#include "gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace quantize {
namespace {

namespace fs = std::filesystem;
using ggml_ops_ext::ops_direct_storage_capability;
using ggml_ops_ext::ops_parameter_usage;
using ggml_ops_ext::ops_parse_storage_type;

bool role_matches(const PolicyRule& rule, std::string_view usage) {
    if (!rule.has_roles) {
        return true;
    }
    for (const auto& r : rule.roles) {
        if (r == usage) return true;
        if (r == "embedding" && usage == "embedding_weight") return true;
        if (r == "weight" && usage == "linear_weight") return true;
        if (r == "conv" && (usage == "conv1d_weight" || usage == "conv2d_weight" ||
                            usage == "conv_transpose1d_weight" || usage == "conv_transpose2d_weight" ||
                            usage == "conv3d_weight" || usage == "conv_transpose3d_weight")) {
            return true;
        }
    }
    return false;
}

bool sensitivity_matches(const PolicyRule& rule, std::string_view sensitivity) {
    if (!rule.has_sensitivities) {
        return true;
    }
    for (const auto& s : rule.sensitivities) {
        if (s == sensitivity) return true;
    }
    return false;
}

bool is_sensitive_projection(std::string_view name) {
    return name.find("attn_v") != std::string_view::npos ||
           name.find("ffn_down") != std::string_view::npos ||
           name.find("out_proj") != std::string_view::npos ||
           name.find("proj_out") != std::string_view::npos ||
           name.find("conv_post") != std::string_view::npos ||
           name.find("resblocks.") != std::string_view::npos ||
           name.find("lm_head") != std::string_view::npos ||
           name == "output.weight";
}

bool type_in_list(ggml_type t, const std::vector<ggml_type>& list) {
    return std::find(list.begin(), list.end(), t) != list.end();
}

bool row_compatible(ggml_type type, int row_ndim, int64_t row_ne0) {
    if (row_ndim < 2) {
        return type == GGML_TYPE_F16 || type == GGML_TYPE_F32 || type == GGML_TYPE_BF16;
    }
    if (!ggml_is_quantized(type)) {
        return true;
    }
    const int64_t blck = ggml_blck_size(type);
    return blck > 0 && row_ne0 % blck == 0;
}

} // namespace

std::unordered_map<std::string, SchemaEntry> load_schema_file(const fs::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open schema JSON: " + path.string());
    }
    nlohmann::json doc;
    in >> doc;
    if (!doc.is_object() || !doc.contains("parameters") || !doc["parameters"].is_array()) {
        throw std::runtime_error("Invalid schema JSON: missing 'parameters' array");
    }

    std::unordered_map<std::string, SchemaEntry> schema;
    for (const auto& item : doc["parameters"]) {
        SchemaEntry entry;
        entry.path = item.at("path").get<std::string>();
        entry.required = item.at("required").get<bool>();
        entry.usage = item.at("usage").get<std::string>();
        if (item.contains("sensitivity") && item["sensitivity"].is_string()) {
            entry.sensitivity = item["sensitivity"].get<std::string>();
        } else if (entry.usage == "embedding_weight" || entry.usage == "norm_affine") {
            entry.sensitivity = "high";
        }
        entry.quantized_layout = item.at("quantized_layout").get<std::string>();
        for (const auto& t : item.at("direct_storage_types")) {
            const std::string tname = t.get<std::string>();
            const ggml_type parsed = ops_parse_storage_type(tname);
            if (parsed == GGML_TYPE_COUNT) {
                throw std::runtime_error("Unsupported storage type in schema: " + tname);
            }
            entry.allowed_types.push_back(parsed);
        }
        if (item.contains("logical_shape") && item["logical_shape"].is_array()) {
            for (const auto& dim : item["logical_shape"]) {
                entry.logical_shape.push_back(dim.get<int64_t>());
            }
        }
        schema.emplace(entry.path, std::move(entry));
    }
    return schema;
}

QuantPolicy load_policy_file(const fs::path& path, const std::string& target_upper) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open policy JSON: " + path.string());
    }
    nlohmann::json doc;
    in >> doc;
    if (!doc.is_object()) {
        throw std::runtime_error("Quantization policy must be a JSON object");
    }

    QuantPolicy policy;
    policy.target_name = target_upper;
    if (doc.contains("name") && doc["name"].is_string()) {
        policy.name = doc["name"].get<std::string>();
    }
    if (doc.contains("rules")) {
        if (!doc["rules"].is_array()) {
            throw std::runtime_error("Quantization policy 'rules' must be an array");
        }
        for (const auto& r : doc["rules"]) {
            if (!r.is_object() || !r.contains("types") || !r["types"].is_array()) {
                throw std::runtime_error("Quantization policy rule must contain a 'types' array");
            }
            PolicyRule rule;
            if (r.contains("role")) {
                rule.has_roles = true;
                for (const auto& v : r["role"]) {
                    rule.roles.push_back(v.get<std::string>());
                }
            }
            if (r.contains("sensitivity")) {
                rule.has_sensitivities = true;
                for (const auto& v : r["sensitivity"]) {
                    rule.sensitivities.push_back(v.get<std::string>());
                }
            }
            if (r.contains("name")) {
                rule.has_name_regex = true;
                rule.name_regex = std::regex(r["name"].get<std::string>());
            }
            for (const auto& t : r["types"]) {
                const std::string tname = to_upper_ascii(t.get<std::string>());
                const ggml_type parsed = ops_parse_storage_type(tname);
                if (parsed == GGML_TYPE_COUNT) {
                    throw std::runtime_error("Unsupported storage type in policy rule: " + tname);
                }
                rule.types.push_back(parsed);
            }
            policy.rules.push_back(std::move(rule));
        }
    }
    return policy;
}

std::unordered_map<std::string, std::vector<float>> load_imatrix_file(const fs::path& path) {
    std::unordered_map<std::string, std::vector<float>> result;
    const std::string ext = to_lower_ascii(path.extension().string());
    if (ext == ".json") {
        std::ifstream in(path);
        if (!in) {
            throw std::runtime_error("Failed to open imatrix JSON: " + path.string());
        }
        nlohmann::json doc;
        in >> doc;
        if (!doc.is_object()) {
            throw std::runtime_error("Imatrix JSON must map tensor names to float arrays");
        }
        for (auto it = doc.begin(); it != doc.end(); ++it) {
            result.emplace(it.key(), it.value().get<std::vector<float>>());
        }
        return result;
    }

    ggml_context* im_ctx = nullptr;
    gguf_init_params params{false, &im_ctx};
    gguf_context* ctx = gguf_init_from_file(path.string().c_str(), params);
    if (!ctx) {
        throw std::runtime_error("Failed to open imatrix GGUF file: " + path.string());
    }
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    for (int64_t i = 0; i < n_tensors; ++i) {
        std::string tname = gguf_get_tensor_name(ctx, i);
        ggml_tensor* t = ggml_get_tensor(im_ctx, tname.c_str());
        if (!t || t->type != GGML_TYPE_F32) {
            continue;
        }
        constexpr std::string_view suffix = ".in_sum2";
        if (tname.size() > suffix.size() &&
            tname.compare(tname.size() - suffix.size(), suffix.size(), suffix) == 0) {
            tname.erase(tname.size() - suffix.size());
        }
        const int64_t ne = ggml_nelements(t);
        std::vector<float> vals(static_cast<size_t>(ne));
        std::memcpy(vals.data(), t->data, static_cast<size_t>(ne) * sizeof(float));
        result.emplace(std::move(tname), std::move(vals));
    }
    gguf_free(ctx);
    ggml_free(im_ctx);
    return result;
}

std::vector<ggml_type> infer_allowed_types_without_schema(std::string_view name, int n_dims) {
    if (n_dims <= 1) {
        return {GGML_TYPE_F32};
    }
    const std::string lower = to_lower_ascii(name);
    if (lower.find("emb") != std::string::npos && lower.find("weight") != std::string::npos) {
        const auto cap = ops_direct_storage_capability(ops_parameter_usage::embedding_weight);
        return std::vector<ggml_type>(cap.direct_types.begin(), cap.direct_types.begin() + cap.direct_type_count);
    }
    const auto cap = ops_direct_storage_capability(ops_parameter_usage::linear_weight);
    return std::vector<ggml_type>(cap.direct_types.begin(), cap.direct_types.begin() + cap.direct_type_count);
}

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
) {
    std::vector<ggml_type> preferred;
    if (allowed.size() == 1 && allowed[0] == GGML_TYPE_F32) {
        preferred.push_back(GGML_TYPE_F32);
    } else {
        bool matched_rule = false;
        for (const auto& rule : policy.rules) {
            if (role_matches(rule, usage) && sensitivity_matches(rule, sensitivity) &&
                (!rule.has_name_regex || std::regex_search(plan.name, rule.name_regex))) {
                preferred = rule.types;
                matched_rule = true;
                break;
            }
        }
        if (!matched_rule) {
            if (target_upper == "F16") {
                preferred = {GGML_TYPE_F16, GGML_TYPE_F32};
            } else if (target_upper == "F32") {
                preferred = {GGML_TYPE_F32, GGML_TYPE_F16};
            } else if (target_upper == "BF16") {
                preferred = {GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32};
            } else if (target_upper == "Q8_0") {
                preferred = {GGML_TYPE_Q8_0, GGML_TYPE_F16};
            } else if (target_upper == "Q4_K_M") {
                if (sensitivity == "high") {
                    preferred = {GGML_TYPE_Q8_0, GGML_TYPE_F16};
                } else if (sensitivity == "low") {
                    preferred = {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_F16};
                } else if (is_audio_conv_usage(usage)) {
                    // Protect waveform 1D conv/conv-transpose weights from harsh 4-bit quantization.
                    preferred = {GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16};
                } else if (is_sensitive_projection(plan.name)) {
                    preferred = {GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_F16};
                } else {
                    preferred = {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_F16};
                }
            } else if (target_upper == "Q5_K_M") {
                if (sensitivity == "high") {
                    preferred = {GGML_TYPE_Q8_0, GGML_TYPE_F16};
                } else if (sensitivity == "low") {
                    preferred = {GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_F16};
                } else if (is_audio_conv_usage(usage) || is_sensitive_projection(plan.name)) {
                    preferred = {GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16};
                } else {
                    preferred = {GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_F16};
                }
            } else {
                const ggml_type parsed = ops_parse_storage_type(target_upper);
                if (sensitivity == "high") {
                    preferred = {GGML_TYPE_Q8_0, GGML_TYPE_F16};
                } else {
                    append_unique(preferred, parsed);
                    append_unique(preferred, GGML_TYPE_Q8_0);
                    append_unique(preferred, GGML_TYPE_F16);
                }
            }
        }
    }

    const bool have_imatrix_for_row = imatrix_map && imatrix_map->count(plan.name) &&
        static_cast<int64_t>(imatrix_map->at(plan.name).size()) == row_ne0;

    for (ggml_type cand : preferred) {
        if (!type_in_list(cand, allowed)) continue;
        if (!row_compatible(cand, row_ndim, row_ne0)) continue;
        // Trailing-singleton 3D convs (e.g. mono waveform output convs) rely on nn.logical_shape;
        // channel_rows 3-axis storage_layout conflicts with logical_shape in GGUFSource.
        if (q_layout == "channel_rows" && ggml_is_quantized(cand) &&
            (plan.in_n_dims < 3 || logical_shapes.count(plan.name))) {
            continue;
        }
        if (ggml_is_quantized(cand) && ggml_quantize_requires_imatrix(cand) && !have_imatrix_for_row) {
            continue;
        }
        return cand;
    }

    throw std::runtime_error(
        "Tensor '" + plan.name + "' has no compatible storage type for target '" + target_upper + "'");
}

} // namespace quantize
