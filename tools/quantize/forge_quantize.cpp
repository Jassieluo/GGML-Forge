#include "ggml.h"
#include "gguf.h"
#include "ops/contracts/quantization.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

namespace fs = std::filesystem;
using ggml_ops_ext::ops_direct_storage_capability;
using ggml_ops_ext::ops_is_supported_quant_weight;
using ggml_ops_ext::ops_parameter_usage;
using ggml_ops_ext::ops_parse_storage_type;
using ggml_ops_ext::ops_storage_type_name;

struct FileCloser {
    void operator()(std::FILE* fp) const noexcept {
        if (fp) {
            std::fclose(fp);
        }
    }
};

using FileHandle = std::unique_ptr<std::FILE, FileCloser>;

FileHandle open_binary_file(const fs::path& path, const char* mode) {
#ifdef _WIN32
    std::wstring wmode;
    for (const char* p = mode; *p; ++p) {
        wmode.push_back(static_cast<wchar_t>(*p));
    }
    return FileHandle(_wfopen(path.c_str(), wmode.c_str()));
#else
    return FileHandle(std::fopen(path.c_str(), mode));
#endif
}

int seek_file(std::FILE* fp, uint64_t offset) {
#ifdef _WIN32
    return _fseeki64(fp, static_cast<__int64>(offset), SEEK_SET);
#else
    return fseeko(fp, static_cast<off_t>(offset), SEEK_SET);
#endif
}

struct SchemaEntry {
    std::string path;
    bool required = true;
    std::string usage;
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

std::string to_upper_ascii(std::string_view input) {
    std::string out(input);
    for (char& ch : out) {
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string to_lower_ascii(std::string_view input) {
    std::string out(input);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

bool is_supported_target(const std::string& upper) {
    if (upper == "Q4_K_M" || upper == "Q5_K_M") {
        return true;
    }
    return ops_parse_storage_type(upper) != GGML_TYPE_COUNT;
}

std::unordered_map<std::string, SchemaEntry> load_schema_file(const fs::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open schema JSON: " + path.string());
    }
    nlohmann::json doc;
    in >> doc;
    if (!doc.is_object() || !doc.contains("parameters") || !doc["parameters"].is_array()) {
        throw std::runtime_error("Model schema JSON must contain a 'parameters' array");
    }

    std::unordered_map<std::string, SchemaEntry> schema;
    for (const auto& item : doc["parameters"]) {
        SchemaEntry entry;
        entry.path = item.at("path").get<std::string>();
        entry.required = item.at("required").get<bool>();
        entry.usage = item.at("usage").get<std::string>();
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
        for (size_t i = 0; i < doc["rules"].size(); ++i) {
            const auto& r = doc["rules"][i];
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

bool read_integer_array(const gguf_context* ctx, int64_t key_id, std::vector<int64_t>& out) {
    if (gguf_get_kv_type(ctx, key_id) != GGUF_TYPE_ARRAY) {
        return false;
    }
    const size_t n = gguf_get_arr_n(ctx, key_id);
    const void* data = gguf_get_arr_data(ctx, key_id);
    out.resize(n);
    if (n == 0) {
        return true;
    }
    switch (gguf_get_arr_type(ctx, key_id)) {
        case GGUF_TYPE_UINT32:
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<const uint32_t*>(data)[i];
            return true;
        case GGUF_TYPE_INT32:
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<const int32_t*>(data)[i];
            return true;
        case GGUF_TYPE_UINT64:
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(static_cast<const uint64_t*>(data)[i]);
            return true;
        case GGUF_TYPE_INT64:
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<const int64_t*>(data)[i];
            return true;
        default:
            return false;
    }
}

void read_existing_nn_metadata(
    const gguf_context* ctx,
    std::map<std::string, std::vector<int32_t>>& layouts,
    std::map<std::string, std::vector<int64_t>>& logical_shapes
) {
    const int64_t l_names = gguf_find_key(ctx, "nn.storage_layout.names");
    const int64_t l_offsets = gguf_find_key(ctx, "nn.storage_layout.offsets");
    const int64_t l_axes = gguf_find_key(ctx, "nn.storage_layout.axes");
    if (l_names >= 0 && l_offsets >= 0 && l_axes >= 0 &&
        gguf_get_kv_type(ctx, l_names) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(ctx, l_names) == GGUF_TYPE_STRING) {
        std::vector<int64_t> offsets, axes;
        if (read_integer_array(ctx, l_offsets, offsets) && read_integer_array(ctx, l_axes, axes)) {
            const size_t count = gguf_get_arr_n(ctx, l_names);
            if (offsets.size() == count + 1) {
                for (size_t i = 0; i < count; ++i) {
                    const char* name = gguf_get_arr_str(ctx, l_names, i);
                    std::vector<int32_t> perm;
                    for (int64_t j = offsets[i]; j < offsets[i + 1]; ++j) {
                        perm.push_back(static_cast<int32_t>(axes[static_cast<size_t>(j)]));
                    }
                    layouts.emplace(name, std::move(perm));
                }
            }
        }
    }

    const int64_t s_names = gguf_find_key(ctx, "nn.logical_shape.names");
    const int64_t s_offsets = gguf_find_key(ctx, "nn.logical_shape.offsets");
    const int64_t s_dims = gguf_find_key(ctx, "nn.logical_shape.dimensions");
    if (s_names >= 0 && s_offsets >= 0 && s_dims >= 0 &&
        gguf_get_kv_type(ctx, s_names) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(ctx, s_names) == GGUF_TYPE_STRING) {
        std::vector<int64_t> offsets, dims;
        if (read_integer_array(ctx, s_offsets, offsets) && read_integer_array(ctx, s_dims, dims)) {
            const size_t count = gguf_get_arr_n(ctx, s_names);
            if (offsets.size() == count + 1) {
                for (size_t i = 0; i < count; ++i) {
                    const char* name = gguf_get_arr_str(ctx, s_names, i);
                    std::vector<int64_t> shape;
                    for (int64_t j = offsets[i]; j < offsets[i + 1]; ++j) {
                        shape.push_back(dims[static_cast<size_t>(j)]);
                    }
                    logical_shapes.emplace(name, std::move(shape));
                }
            }
        }
    }
}

void write_nn_metadata(
    gguf_context* ctx,
    const std::map<std::string, std::vector<int32_t>>& layouts,
    const std::map<std::string, std::vector<int64_t>>& logical_shapes
) {
    gguf_remove_key(ctx, "nn.storage_layout.names");
    gguf_remove_key(ctx, "nn.storage_layout.offsets");
    gguf_remove_key(ctx, "nn.storage_layout.axes");
    if (!layouts.empty()) {
        std::vector<const char*> names;
        std::vector<int32_t> offsets{0};
        std::vector<int32_t> axes;
        for (const auto& [name, perm] : layouts) {
            names.push_back(name.c_str());
            axes.insert(axes.end(), perm.begin(), perm.end());
            offsets.push_back(static_cast<int32_t>(axes.size()));
        }
        gguf_set_arr_str(ctx, "nn.storage_layout.names", names.data(), names.size());
        gguf_set_arr_data(ctx, "nn.storage_layout.offsets", GGUF_TYPE_INT32, offsets.data(), offsets.size());
        gguf_set_arr_data(ctx, "nn.storage_layout.axes", GGUF_TYPE_INT32, axes.data(), axes.size());
    }

    gguf_remove_key(ctx, "nn.logical_shape.names");
    gguf_remove_key(ctx, "nn.logical_shape.offsets");
    gguf_remove_key(ctx, "nn.logical_shape.dimensions");
    if (!logical_shapes.empty()) {
        std::vector<const char*> names;
        std::vector<int32_t> offsets{0};
        std::vector<int64_t> dims;
        for (const auto& [name, shape] : logical_shapes) {
            names.push_back(name.c_str());
            dims.insert(dims.end(), shape.begin(), shape.end());
            offsets.push_back(static_cast<int32_t>(dims.size()));
        }
        gguf_set_arr_str(ctx, "nn.logical_shape.names", names.data(), names.size());
        gguf_set_arr_data(ctx, "nn.logical_shape.offsets", GGUF_TYPE_INT32, offsets.data(), offsets.size());
        gguf_set_arr_data(ctx, "nn.logical_shape.dimensions", GGUF_TYPE_INT64, dims.data(), dims.size());
    }
}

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

void append_unique(std::vector<ggml_type>& out, ggml_type t) {
    if (t != GGML_TYPE_COUNT && std::find(out.begin(), out.end(), t) == out.end()) {
        out.push_back(t);
    }
}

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

int runtime_n_dims(const ggml_tensor* t) {
    int n_dims = GGML_MAX_DIMS;
    while (n_dims > 1 && t->ne[n_dims - 1] == 1) {
        --n_dims;
    }
    return n_dims;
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

void permute_axes_0_1_f32(
    const float* src,
    float* dst,
    int64_t ne0,
    int64_t ne1,
    int64_t ne2,
    int64_t ne3
) {
    const int64_t slice01 = ne0 * ne1;
    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            const float* src_plane = src + (i3 * ne2 + i2) * slice01;
            float* dst_plane = dst + (i3 * ne2 + i2) * slice01;
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    dst_plane[i1 + i0 * ne1] = src_plane[i0 + i1 * ne0];
                }
            }
        }
    }
}

void quantize_file(
    const fs::path& input_path,
    const fs::path& output_path,
    const std::string& target_upper,
    const std::unordered_map<std::string, SchemaEntry>* schema_map,
    const QuantPolicy& policy,
    const std::unordered_map<std::string, std::vector<float>>* imatrix_map,
    int num_threads
) {
    if (fs::weakly_canonical(input_path) == fs::weakly_canonical(output_path)) {
        throw std::runtime_error("Input and output GGUF paths must be different");
    }

    ggml_context* in_meta_ctx = nullptr;
    gguf_init_params init_params{true, &in_meta_ctx};
    gguf_context* ctx_in = gguf_init_from_file(input_path.string().c_str(), init_params);
    if (!ctx_in || !in_meta_ctx) {
        if (ctx_in) gguf_free(ctx_in);
        if (in_meta_ctx) ggml_free(in_meta_ctx);
        throw std::runtime_error("Failed to open input GGUF: " + input_path.string());
    }

    struct CtxGuard {
        gguf_context* g_in = nullptr;
        ggml_context* m_in = nullptr;
        gguf_context* g_out = nullptr;
        ggml_context* m_out = nullptr;
        ~CtxGuard() {
            if (g_out) gguf_free(g_out);
            if (m_out) ggml_free(m_out);
            if (g_in) gguf_free(g_in);
            if (m_in) ggml_free(m_in);
        }
    } guard;
    guard.g_in = ctx_in;
    guard.m_in = in_meta_ctx;

    const int64_t n_tensors = gguf_get_n_tensors(ctx_in);
    const size_t in_data_offset = gguf_get_data_offset(ctx_in);

    std::map<std::string, std::vector<int32_t>> layouts;
    std::map<std::string, std::vector<int64_t>> logical_shapes;
    read_existing_nn_metadata(ctx_in, layouts, logical_shapes);

    if (schema_map) {
        std::unordered_set<std::string> present;
        present.reserve(static_cast<size_t>(n_tensors));
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char* name = gguf_get_tensor_name(ctx_in, i);
            if (!schema_map->count(name)) {
                throw std::runtime_error(std::string("Tensor is not declared in model schema: ") + name);
            }
            present.insert(name);
        }
        for (const auto& [path, entry] : *schema_map) {
            if (entry.required && !present.count(path)) {
                throw std::runtime_error("Required schema parameter is missing from GGUF: " + path);
            }
        }
    }

    std::vector<TensorPlan> plans;
    plans.reserve(static_cast<size_t>(n_tensors));
    std::unordered_map<int, int> type_counts;

    for (int64_t i = 0; i < n_tensors; ++i) {
        TensorPlan plan;
        plan.name = gguf_get_tensor_name(ctx_in, i);
        ggml_tensor* t = ggml_get_tensor(in_meta_ctx, plan.name.c_str());
        if (!t) {
            throw std::runtime_error("Missing tensor metadata in input GGUF: " + plan.name);
        }
        plan.in_type = t->type;
        plan.in_n_dims = runtime_n_dims(t);
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            plan.in_ne[d] = t->ne[d];
            plan.out_ne[d] = t->ne[d];
        }
        plan.in_nbytes = ggml_nbytes(t);
        plan.in_offset = in_data_offset + gguf_get_tensor_offset(ctx_in, i);

        // Preserve any logical shape recorded in KV (e.g. if input already had trailing-1 or 5D shape).
        std::vector<int64_t> logical_dims;
        auto ls_it = logical_shapes.find(plan.name);
        if (ls_it != logical_shapes.end()) {
            logical_dims = ls_it->second;
        } else if (schema_map) {
            const auto& s = schema_map->at(plan.name);
            if (!s.logical_shape.empty()) {
                logical_dims = s.logical_shape;
            }
        }
        if (logical_dims.empty()) {
            for (int d = 0; d < plan.in_n_dims; ++d) {
                logical_dims.push_back(plan.in_ne[d]);
            }
        }
        plan.orig_logical_shape = logical_dims;

        std::string usage = "linear_weight";
        std::string sensitivity = "normal";
        std::string q_layout = "native";
        std::vector<ggml_type> allowed;
        if (schema_map) {
            const SchemaEntry& s = schema_map->at(plan.name);
            usage = s.usage;
            if (usage == "embedding_weight" || usage == "norm_affine") {
                sensitivity = "high";
            }
            q_layout = s.quantized_layout;
            allowed = s.allowed_types;
        } else {
            allowed = infer_allowed_types_without_schema(plan.name, static_cast<int>(logical_dims.size()));
            const std::string lower = to_lower_ascii(plan.name);
            if (lower.find("emb") != std::string::npos && lower.find("weight") != std::string::npos) {
                usage = "embedding_weight";
                sensitivity = "high";
            } else if (logical_dims.size() <= 1) {
                usage = "bias";
            }
        }

        // Compute row shape & ndim used by policy compatibility check.
        int row_ndim = static_cast<int>(logical_dims.size());
        int64_t row_ne0 = logical_dims[0];
        if (q_layout == "channel_rows" && logical_dims.size() >= 2 && !layouts.count(plan.name)) {
            row_ne0 = logical_dims[1];
        } else if ((q_layout == "flattened_rows" || q_layout == "flexible_rows") && logical_dims.size() >= 2) {
            int64_t prod = 1;
            for (size_t d = 0; d + 1 < logical_dims.size(); ++d) {
                prod *= logical_dims[d];
            }
            row_ne0 = prod;
            row_ndim = 2;
        }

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
                    } else if (is_sensitive_projection(plan.name)) {
                        preferred = {GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_F16};
                    } else {
                        preferred = {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_F16};
                    }
                } else if (target_upper == "Q5_K_M") {
                    if (sensitivity == "high") {
                        preferred = {GGML_TYPE_Q8_0, GGML_TYPE_F16};
                    } else if (is_sensitive_projection(plan.name)) {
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

        ggml_type chosen = GGML_TYPE_COUNT;
        for (ggml_type cand : preferred) {
            if (!type_in_list(cand, allowed)) continue;
            if (!row_compatible(cand, row_ndim, row_ne0)) continue;
            if (ggml_is_quantized(cand) && ggml_quantize_requires_imatrix(cand) && !have_imatrix_for_row) {
                continue;
            }
            chosen = cand;
            break;
        }
        if (chosen == GGML_TYPE_COUNT) {
            throw std::runtime_error(
                "Tensor '" + plan.name + "' has no compatible storage type for target '" + target_upper + "'");
        }

        plan.out_type = chosen;
        const bool is_quant = ggml_is_quantized(chosen);
        if (q_layout == "channel_rows" && is_quant && !layouts.count(plan.name)) {
            plan.channel_rows = true;
            plan.out_n_dims = plan.in_n_dims;
            std::swap(plan.out_ne[0], plan.out_ne[1]);
            layouts.emplace(plan.name, std::vector<int32_t>{1, 0, 2});
        } else if ((q_layout == "flattened_rows" || q_layout == "flexible_rows") &&
                   is_quant && plan.in_n_dims >= 3) {
            plan.flattened_rows = true;
            plan.out_n_dims = 2;
            int64_t prod = 1;
            for (size_t d = 0; d + 1 < logical_dims.size(); ++d) {
                prod *= logical_dims[d];
            }
            plan.out_ne[0] = prod;
            plan.out_ne[1] = logical_dims.back();
            plan.out_ne[2] = 1;
            plan.out_ne[3] = 1;
            logical_shapes.emplace(plan.name, logical_dims);
        } else {
            plan.out_n_dims = plan.in_n_dims;
        }

        // Preserve GGUF schema rank metadata if trailing dimensions are 1.
        if (!plan.flattened_rows && schema_map && logical_dims.size() > static_cast<size_t>(plan.in_n_dims)) {
            logical_shapes.emplace(plan.name, logical_dims);
        }

        type_counts[static_cast<int>(chosen)] += 1;
        plans.push_back(std::move(plan));
    }

    if (policy.rules.empty() && (target_upper == "Q4_K" || target_upper == "Q4_K_M") &&
        type_counts[static_cast<int>(GGML_TYPE_Q4_K)] == 0) {
        throw std::runtime_error("Target '" + target_upper + "' produced zero Q4_K tensors");
    }

    gguf_context* ctx_out = gguf_init_empty();
    guard.g_out = ctx_out;
    gguf_set_kv(ctx_out, ctx_in);
    write_nn_metadata(ctx_out, layouts, logical_shapes);

    const size_t ctx_size = ggml_tensor_overhead() * (static_cast<size_t>(n_tensors) + 4) + 1024;
    ggml_context* out_meta_ctx = ggml_init({ctx_size, nullptr, true});
    if (!out_meta_ctx) {
        throw std::runtime_error("Failed to initialize output tensor metadata context");
    }
    guard.m_out = out_meta_ctx;

    for (const auto& plan : plans) {
        ggml_tensor* out_t = ggml_new_tensor(out_meta_ctx, plan.out_type, plan.out_n_dims, plan.out_ne);
        ggml_set_name(out_t, plan.name.c_str());
        gguf_add_tensor(ctx_out, out_t);
    }

    const fs::path abs_out = fs::absolute(output_path);
    if (!abs_out.parent_path().empty()) {
        fs::create_directories(abs_out.parent_path());
    }
    const fs::path tmp_path = abs_out.parent_path() / (abs_out.filename().string() + ".tmp");

    FileHandle in_fp = open_binary_file(input_path, "rb");
    if (!in_fp) {
        throw std::runtime_error("Failed to open input GGUF for reading: " + input_path.string());
    }

    struct TempRemover {
        fs::path path;
        bool active = true;
        ~TempRemover() {
            if (active && fs::exists(path)) {
                std::error_code ec;
                fs::remove(path, ec);
            }
        }
    } temp_guard{tmp_path, true};

    {
        FileHandle out_fp = open_binary_file(tmp_path, "wb");
        if (!out_fp) {
            throw std::runtime_error("Failed to open temporary output GGUF: " + tmp_path.string());
        }
        if (!gguf_write_to_file_ptr(ctx_out, out_fp.get(), /*only_meta=*/true)) {
            throw std::runtime_error("Failed to write GGUF header and metadata");
        }

        const size_t alignment = gguf_get_alignment(ctx_out);
        const std::vector<uint8_t> zeros(alignment, 0);

        for (size_t idx = 0; idx < plans.size(); ++idx) {
            const TensorPlan& plan = plans[idx];
            if (seek_file(in_fp.get(), plan.in_offset) != 0) {
                throw std::runtime_error("Failed to seek to tensor data: " + plan.name);
            }
            std::vector<uint8_t> raw_in(plan.in_nbytes);
            if (plan.in_nbytes > 0 && std::fread(raw_in.data(), 1, plan.in_nbytes, in_fp.get()) != plan.in_nbytes) {
                throw std::runtime_error("Failed to read tensor bytes: " + plan.name);
            }

            size_t written_bytes = 0;
            if (!plan.channel_rows && !plan.flattened_rows && plan.in_type == plan.out_type) {
                if (!raw_in.empty() && std::fwrite(raw_in.data(), 1, raw_in.size(), out_fp.get()) != raw_in.size()) {
                    throw std::runtime_error("Failed to write passthrough tensor: " + plan.name);
                }
                written_bytes = raw_in.size();
            } else {
                const int64_t nelems = plan.in_ne[0] * plan.in_ne[1] * plan.in_ne[2] * plan.in_ne[3];
                std::vector<float> f32_buf(static_cast<size_t>(nelems));
                if (plan.in_type == GGML_TYPE_F32) {
                    std::memcpy(f32_buf.data(), raw_in.data(), static_cast<size_t>(nelems) * sizeof(float));
                } else {
                    const ggml_type_traits* traits = ggml_get_type_traits(plan.in_type);
                    if (!traits || !traits->to_float) {
                        throw std::runtime_error(
                            std::string("Input tensor type cannot be decoded to float: ") + ggml_type_name(plan.in_type));
                    }
                    traits->to_float(raw_in.data(), f32_buf.data(), nelems);
                }

                std::vector<float> perm_buf;
                const float* src_f32 = f32_buf.data();
                if (plan.channel_rows) {
                    perm_buf.resize(static_cast<size_t>(nelems));
                    permute_axes_0_1_f32(
                        f32_buf.data(), perm_buf.data(),
                        plan.in_ne[0], plan.in_ne[1], plan.in_ne[2], plan.in_ne[3]);
                    src_f32 = perm_buf.data();
                }

                if (plan.out_type == GGML_TYPE_F32) {
                    const size_t bytes = static_cast<size_t>(nelems) * sizeof(float);
                    if (std::fwrite(src_f32, 1, bytes, out_fp.get()) != bytes) {
                        throw std::runtime_error("Failed to write F32 tensor: " + plan.name);
                    }
                    written_bytes = bytes;
                } else if (plan.out_type == GGML_TYPE_F16) {
                    std::vector<ggml_fp16_t> f16_buf(static_cast<size_t>(nelems));
                    ggml_fp32_to_fp16_row(src_f32, f16_buf.data(), nelems);
                    const size_t bytes = f16_buf.size() * sizeof(ggml_fp16_t);
                    if (std::fwrite(f16_buf.data(), 1, bytes, out_fp.get()) != bytes) {
                        throw std::runtime_error("Failed to write F16 tensor: " + plan.name);
                    }
                    written_bytes = bytes;
                } else if (plan.out_type == GGML_TYPE_BF16) {
                    std::vector<ggml_bf16_t> bf16_buf(static_cast<size_t>(nelems));
                    ggml_fp32_to_bf16_row(src_f32, bf16_buf.data(), nelems);
                    const size_t bytes = bf16_buf.size() * sizeof(ggml_bf16_t);
                    if (std::fwrite(bf16_buf.data(), 1, bytes, out_fp.get()) != bytes) {
                        throw std::runtime_error("Failed to write BF16 tensor: " + plan.name);
                    }
                    written_bytes = bytes;
                } else {
                    const int64_t n_per_row = plan.out_ne[0];
                    const int64_t nrows = nelems / n_per_row;
                    const size_t row_bytes = ggml_row_size(plan.out_type, n_per_row);
                    std::vector<uint8_t> out_q(static_cast<size_t>(nrows) * row_bytes);

                    const float* im_ptr = nullptr;
                    if (imatrix_map) {
                        auto im_it = imatrix_map->find(plan.name);
                        if (im_it != imatrix_map->end() &&
                            static_cast<int64_t>(im_it->second.size()) == n_per_row) {
                            im_ptr = im_it->second.data();
                        }
                    }

                    // Pre-initialize tables on main thread before parallel worker dispatch.
                    ggml_quantize_init(plan.out_type);
                    const int workers = (num_threads > 1 && nrows > 1 && nelems >= 16384)
                                            ? static_cast<int>(std::min<int64_t>(num_threads, nrows))
                                            : 1;
                    if (workers <= 1) {
                        ggml_quantize_chunk(plan.out_type, src_f32, out_q.data(), 0, nrows, n_per_row, im_ptr);
                    } else {
                        std::vector<std::thread> pool;
                        pool.reserve(static_cast<size_t>(workers));
                        for (int w = 0; w < workers; ++w) {
                            const int64_t r0 = (nrows * w) / workers;
                            const int64_t r1 = (nrows * (w + 1)) / workers;
                            pool.emplace_back([&, r0, r1]() {
                                if (r1 > r0) {
                                    ggml_quantize_chunk(
                                        plan.out_type,
                                        src_f32,
                                        out_q.data(),
                                        r0 * n_per_row,
                                        r1 - r0,
                                        n_per_row,
                                        im_ptr);
                                }
                            });
                        }
                        for (auto& th : pool) {
                            th.join();
                        }
                    }

                    if (!out_q.empty() && std::fwrite(out_q.data(), 1, out_q.size(), out_fp.get()) != out_q.size()) {
                        throw std::runtime_error("Failed to write quantized tensor: " + plan.name);
                    }
                    written_bytes = out_q.size();
                }
            }

            const size_t pad = (alignment - (written_bytes % alignment)) % alignment;
            if (pad > 0 && std::fwrite(zeros.data(), 1, pad, out_fp.get()) != pad) {
                throw std::runtime_error("Failed to write tensor alignment padding");
            }
        }

        if (std::fflush(out_fp.get()) != 0) {
            throw std::runtime_error("Failed to flush output GGUF file");
        }
    }

    fs::rename(tmp_path, abs_out);
    temp_guard.active = false;

    const double in_mb = static_cast<double>(fs::file_size(input_path)) / (1024.0 * 1024.0);
    const double out_mb = static_cast<double>(fs::file_size(abs_out)) / (1024.0 * 1024.0);
    std::cout << "Quantized " << n_tensors << " tensors -> " << abs_out.string()
              << " (" << std::fixed << std::setprecision(2) << in_mb << " MB -> " << out_mb << " MB)\n";
    std::map<std::string, int> sorted_counts;
    for (const auto& [type_id, count] : type_counts) {
        sorted_counts[ops_storage_type_name(static_cast<ggml_type>(type_id))] = count;
    }
    for (const auto& [tname, count] : sorted_counts) {
        std::cout << "  " << std::left << std::setw(8) << tname << ": " << count << "\n";
    }
}

void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " --input <in.gguf> --output <out.gguf> --type <TARGET> [options]\n"
              << "Options:\n"
              << "  --schema <schema.json>   Model schema emitted by nn-model-schema\n"
              << "  --policy <policy.json>   Quantization policy JSON rules\n"
              << "  --imatrix <imatrix>      Optional importance matrix (.gguf or .json)\n"
              << "  --threads <n>            Worker threads for chunk quantization\n"
              << "  -h, --help               Show this help\n"
              << "Supported types: Q4_K_M, Q5_K_M, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, "
              << "Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, IQ4_XS, MXFP4, BF16, F16, F32\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string input_path;
    std::string output_path;
    std::string target_type;
    std::string schema_path;
    std::string policy_path;
    std::string imatrix_path;
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("Missing value for ") + flag);
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--input" || arg == "-i") {
            input_path = need_val("--input");
        } else if (arg == "--output" || arg == "-o") {
            output_path = need_val("--output");
        } else if (arg == "--type" || arg == "-t") {
            target_type = need_val("--type");
        } else if (arg == "--schema") {
            schema_path = need_val("--schema");
        } else if (arg == "--policy") {
            policy_path = need_val("--policy");
        } else if (arg == "--imatrix") {
            imatrix_path = need_val("--imatrix");
        } else if (arg == "--threads") {
            threads = std::max(1, std::stoi(need_val("--threads")));
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (input_path.empty() || output_path.empty() || target_type.empty()) {
        std::cerr << "Error: --input, --output, and --type are required.\n";
        print_usage(argv[0]);
        return 1;
    }

    const std::string target_upper = to_upper_ascii(target_type);
    if (!is_supported_target(target_upper)) {
        std::cerr << "Error: unsupported quantization target: " << target_type << "\n";
        return 1;
    }

    try {
        std::unordered_map<std::string, SchemaEntry> schema_map;
        const std::unordered_map<std::string, SchemaEntry>* schema_ptr = nullptr;
        if (!schema_path.empty()) {
            schema_map = load_schema_file(schema_path);
            schema_ptr = &schema_map;
        }

        QuantPolicy policy;
        policy.target_name = target_upper;
        if (!policy_path.empty()) {
            policy = load_policy_file(policy_path, target_upper);
        }

        std::unordered_map<std::string, std::vector<float>> imatrix_map;
        const std::unordered_map<std::string, std::vector<float>>* imatrix_ptr = nullptr;
        if (!imatrix_path.empty()) {
            imatrix_map = load_imatrix_file(imatrix_path);
            imatrix_ptr = &imatrix_map;
        }

        quantize_file(input_path, output_path, target_upper, schema_ptr, policy, imatrix_ptr, threads);
        ggml_quantize_free();
        return 0;
    } catch (const std::exception& ex) {
        ggml_quantize_free();
        std::cerr << "forge-quantize error: " << ex.what() << "\n";
        return 1;
    }
}
