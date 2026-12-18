#include "providers/gpt_sovits/models/g2pw/g2pw.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "io/gguf.h"
#include "io/load.h"
#include "ops/ops.h"
#include "providers/gpt_sovits/frontend/utf8_utils.hpp"
#include "runtime/executor.h"

#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>

namespace gpt_sovits {

namespace {

int read_u32_meta(const struct gguf_context* ctx, const char* key, int fallback) {
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid >= 0 && gguf_get_kv_type(ctx, kid) == GGUF_TYPE_UINT32) {
        return static_cast<int>(gguf_get_val_u32(ctx, kid));
    }
    return fallback;
}

bool read_u32_array_meta(const struct gguf_context* ctx, const char* key, std::vector<uint32_t>& out) {
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
        return false;
    }
    const enum gguf_type arr_type = gguf_get_arr_type(ctx, kid);
    const size_t n = gguf_get_arr_n(ctx, kid);
    const void* data = gguf_get_arr_data(ctx, kid);
    if (!data && n > 0) {
        return false;
    }
    out.resize(n);
    if (arr_type == GGUF_TYPE_UINT32) {
        std::memcpy(out.data(), data, n * sizeof(uint32_t));
        return true;
    }
    if (arr_type == GGUF_TYPE_INT32) {
        const int32_t* src = static_cast<const int32_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<uint32_t>(src[i]);
        }
        return true;
    }
    if (arr_type == GGUF_TYPE_INT64) {
        const int64_t* src = static_cast<const int64_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<uint32_t>(src[i]);
        }
        return true;
    }
    if (arr_type == GGUF_TYPE_UINT64) {
        const uint64_t* src = static_cast<const uint64_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<uint32_t>(src[i]);
        }
        return true;
    }
    return false;
}

bool read_str_array_meta(const struct gguf_context* ctx, const char* key, std::vector<std::string>& out) {
    const int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(ctx, kid) != GGUF_TYPE_STRING) {
        return false;
    }
    const size_t n = gguf_get_arr_n(ctx, kid);
    out.clear();
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const char* s = gguf_get_arr_str(ctx, kid, i);
        out.emplace_back(s ? s : "");
    }
    return true;
}

} // namespace

bool G2pWModel::read_metadata(const struct gguf_context* ctx_gguf) {
    if (!ctx_gguf) return false;

    n_heads = read_u32_meta(ctx_gguf, "attention.head_count", 12);
    n_layers = read_u32_meta(ctx_gguf, "g2pw.n_layers", 12);
    hidden_dim = read_u32_meta(ctx_gguf, "g2pw.hidden_dim", 768);
    num_pos = read_u32_meta(ctx_gguf, "g2pw.num_pos", 11);
    if (n_heads <= 0 || n_layers <= 0 || hidden_dim <= 0 || hidden_dim % n_heads != 0 || num_pos <= 0) {
        return false;
    }

    std::vector<std::string> polyphonic_chars;
    if (!read_str_array_meta(ctx_gguf, "g2pw.polyphonic_chars", polyphonic_chars) || polyphonic_chars.empty()) {
        return false;
    }
    char_to_id.clear();
    char_to_id.reserve(polyphonic_chars.size());
    for (size_t i = 0; i < polyphonic_chars.size(); ++i) {
        const std::u32string u32 = phonemizer::utf8_to_utf32(polyphonic_chars[i]);
        if (!u32.empty()) {
            char_to_id[u32[0]] = static_cast<int32_t>(i);
        }
    }

    if (!read_str_array_meta(ctx_gguf, "g2pw.phoneme_labels", phoneme_labels) || phoneme_labels.empty()) {
        return false;
    }
    if (!read_u32_array_meta(ctx_gguf, "g2pw.char_offsets", char_offsets) ||
        char_offsets.size() != polyphonic_chars.size() + 1) {
        return false;
    }
    if (!read_u32_array_meta(ctx_gguf, "g2pw.pair_phoneme_ids", pair_phoneme_ids) ||
        pair_phoneme_ids.size() != static_cast<size_t>(char_offsets.back())) {
        return false;
    }
    return true;
}

bool G2pWModel::load(const std::string& path, ggml_backend_t backend) {
    if (!backend) return false;

    std::unique_ptr<io::GGUFSource> source;
    try {
        source = std::make_unique<io::GGUFSource>(path);
    } catch (const std::exception& error) {
        std::cerr << "[G2pW] " << error.what() << "\n";
        return false;
    }

    const gguf_context* metadata = source->metadata_context();
    const int64_t architecture_key = gguf_find_key(metadata, "general.architecture");
    if (architecture_key < 0 ||
        gguf_get_kv_type(metadata, architecture_key) != GGUF_TYPE_STRING ||
        std::string(gguf_get_val_str(metadata, architecture_key)) != "gpt_sovits_g2pw" ||
        !read_metadata(metadata)) {
        std::cerr << "[G2pW] Invalid architecture or G2PW metadata.\n";
        return false;
    }

    const int head_dim = hidden_dim / n_heads;
    encoder.layers.clear();
    for (int i = 0; i < n_layers; ++i) {
        encoder.layers.emplace_back(n_heads, head_dim, nn::ActivationType::GELU, 1e-12f, false);
    }

    io::LoadResult loaded = io::load_into(*this, *source, backend);
    if (!loaded) {
        std::cerr << "[G2pW] " << loaded.error << "\n";
        return false;
    }
    this->to(backend);

    struct ggml_tensor* desc_tensor = descriptor_weights.tensor();
    const size_t expected_elements = static_cast<size_t>(num_pos) * pair_phoneme_ids.size();
    if (!desc_tensor || desc_tensor->type != GGML_TYPE_F32 ||
        static_cast<size_t>(ggml_nelements(desc_tensor)) != expected_elements) {
        std::cerr << "[G2pW] descriptor_weights shape/type mismatch.\n";
        return false;
    }
    descriptor_weights_host.resize(expected_elements);
    if (desc_tensor->buffer == nullptr) {
        std::memcpy(descriptor_weights_host.data(), desc_tensor->data, expected_elements * sizeof(float));
    } else {
        ggml_backend_tensor_get(desc_tensor, descriptor_weights_host.data(), 0, expected_elements * sizeof(float));
    }

    return true;
}

std::pair<tensor::Tensor, tensor::Tensor> G2pWModel::forward_queries(
    const tensor::Tensor& input_ids,
    const tensor::Tensor& position_ids,
    const tensor::Tensor& token_type_ids,
    const tensor::Tensor& query_positions
) {
    tensor::Context& context = tensor::require_same_context(
        input_ids, position_ids, token_type_ids, query_positions);
    tensor::Tensor x = word_embeddings(input_ids)
        + position_embeddings(position_ids)
        + token_type_embeddings(token_type_ids);
    if (x.dtype() != GGML_TYPE_F32) {
        x = x.cast(GGML_TYPE_F32).contiguous();
    }
    x = embeddings_ln(x);
    tensor::Tensor seq_out = encoder(x);
    ggml_tensor* h_raw = ggml_get_rows(
        context.native_handle(), seq_out.as_ggml_2d(), query_positions.as_ggml_1d());
    tensor::Tensor h = tensor::Tensor::from_ggml(
        context, h_raw, {query_positions.size(0), seq_out.size(1)});
    tensor::Tensor pos_logits = pos_classifier(h);
    tensor::Tensor phoneme_logits = classifier(h);
    return {pos_logits, phoneme_logits};
}

G2pWRunner::G2pWRunner(G2pWModel& model, ggml_backend_t backend, runtime::Workspace* workspace)
    : model_(model), backend_(backend), workspace_(workspace) {}

G2pWRunner::~G2pWRunner() = default;

std::vector<std::string> G2pWRunner::predict(
    const std::vector<int32_t>& input_ids,
    const std::vector<int32_t>& query_positions,
    const std::vector<int32_t>& char_ids
) {
    const size_t n_queries = query_positions.size();
    if (!backend_ || input_ids.empty() || n_queries == 0 || char_ids.size() != n_queries) {
        return {};
    }

    const int seq_len = static_cast<int>(input_ids.size());
    std::vector<int32_t> position_ids(seq_len);
    for (int i = 0; i < seq_len; ++i) {
        // g2pW uses bert-base-chinese (0-based position_ids), NOT RoBERTa (+2)
        position_ids[i] = i;
    }
    std::vector<int32_t> token_type_ids(seq_len, 0);

    tensor::Context execution_context(backend_);
    tensor::Tensor input_ids_t = execution_context.input<int32_t>("g2pw.input_ids", {seq_len});
    tensor::Tensor position_ids_t = execution_context.input<int32_t>("g2pw.position_ids", {seq_len});
    tensor::Tensor token_type_ids_t = execution_context.input<int32_t>("g2pw.token_type_ids", {seq_len});
    tensor::Tensor query_pos_t = execution_context.input<int32_t>(
        "g2pw.query_positions", {static_cast<int64_t>(n_queries)});

    auto [pos_logits_t, phoneme_logits_t] = model_.forward_queries(
        input_ids_t, position_ids_t, token_type_ids_t, query_pos_t);

    const int n_pos = model_.num_pos;
    const int n_labels = static_cast<int>(model_.phoneme_labels.size());
    std::vector<float> pos_logits(n_queries * static_cast<size_t>(n_pos), 0.0f);
    std::vector<float> phoneme_logits(n_queries * static_cast<size_t>(n_labels), 0.0f);

    try {
        runtime::Executor executor(backend_, workspace_);
        runtime::Graph graph = executor.build(
            execution_context, std::vector<tensor::Tensor>{pos_logits_t, phoneme_logits_t});
        graph.set_input<int32_t>(input_ids_t, input_ids);
        graph.set_input<int32_t>(position_ids_t, position_ids);
        graph.set_input<int32_t>(token_type_ids_t, token_type_ids);
        graph.set_input<int32_t>(query_pos_t, query_positions);
        graph.run();
        graph.read_output<float>(pos_logits_t, pos_logits.data(), pos_logits.size());
        graph.read_output<float>(phoneme_logits_t, phoneme_logits.data(), phoneme_logits.size());
    } catch (const std::exception& error) {
        std::cerr << "[G2pW] " << error.what() << "\n";
        return {};
    }

    std::vector<std::string> results(n_queries);
    for (size_t q = 0; q < n_queries; ++q) {
        const float* pl = pos_logits.data() + q * static_cast<size_t>(n_pos);
        int best_pos = 0;
        float best_pos_val = pl[0];
        for (int p = 1; p < n_pos; ++p) {
            if (pl[p] > best_pos_val) {
                best_pos_val = pl[p];
                best_pos = p;
            }
        }

        const int32_t cid = char_ids[q];
        if (cid < 0 || static_cast<size_t>(cid + 1) >= model_.char_offsets.size()) {
            continue;
        }
        const uint32_t begin = model_.char_offsets[static_cast<size_t>(cid)];
        const uint32_t end = model_.char_offsets[static_cast<size_t>(cid) + 1];
        if (begin >= end) {
            continue;
        }

        const float* ql = phoneme_logits.data() + q * static_cast<size_t>(n_labels);
        float max_logit = ql[model_.pair_phoneme_ids[begin]];
        for (uint32_t k = begin + 1; k < end; ++k) {
            const float val = ql[model_.pair_phoneme_ids[k]];
            if (val > max_logit) {
                max_logit = val;
            }
        }

        uint32_t best_pair = begin;
        float best_score = -1.0f;
        for (uint32_t k = begin; k < end; ++k) {
            const uint32_t p_id = model_.pair_phoneme_ids[k];
            const float cond_weight = model_.descriptor_weights_host[static_cast<size_t>(k) * n_pos + best_pos];
            const float unnorm_prob = std::exp(ql[p_id] - max_logit) * cond_weight;
            if (unnorm_prob > best_score) {
                best_score = unnorm_prob;
                best_pair = k;
            }
        }

        const uint32_t best_label_id = model_.pair_phoneme_ids[best_pair];
        if (best_label_id < model_.phoneme_labels.size()) {
            results[q] = model_.phoneme_labels[best_label_id];
        }
    }

    return results;
}

} // namespace gpt_sovits
