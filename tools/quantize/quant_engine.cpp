#include "quant_engine.h"

#include "gguf_metadata.h"
#include "quant_policy.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace quantize {
namespace {

namespace fs = std::filesystem;
using ggml_ops_ext::ops_storage_type_name;

} // namespace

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
    int quantized_tensor_count = 0;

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
            sensitivity = s.sensitivity;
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
                sensitivity = "high";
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

        const ggml_type chosen = select_tensor_type(
            plan, usage, sensitivity, q_layout, allowed, row_ndim, row_ne0,
            target_upper, policy, imatrix_map, logical_shapes);

        plan.out_type = chosen;
        const bool is_quant = ggml_is_quantized(chosen);
        if (is_quant) {
            ++quantized_tensor_count;
        }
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
            layouts.erase(plan.name);
            logical_shapes.emplace(plan.name, logical_dims);
        } else {
            plan.out_n_dims = plan.in_n_dims;
        }

        // Preserve GGUF schema rank metadata if trailing dimensions are 1.
        if (!plan.flattened_rows && !plan.channel_rows && schema_map &&
            logical_dims.size() > static_cast<size_t>(plan.in_n_dims)) {
            logical_shapes.emplace(plan.name, logical_dims);
        }

        type_counts[static_cast<int>(chosen)] += 1;
        plans.push_back(std::move(plan));
    }

    if (policy.rules.empty() && (target_upper == "Q4_K" || target_upper == "Q4_K_M") &&
        quantized_tensor_count == 0) {
        throw std::runtime_error("Target '" + target_upper + "' produced zero quantized tensors");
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

} // namespace quantize
