#include "providers/gpt_sovits/models/t2s/gpt_t2s.h"
#include "providers/gpt_sovits/models/t2s/sampling.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"
#include "ops/ops.h"
#include "nn/nn.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"
#include <atomic>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <random>
#include <map>
#include <chrono>
#include <exception>
#include <memory>

namespace gpt_sovits {

T2SInputs::T2SInputs(ggml_backend_t backend, int max_text_len, int max_audio_len) {
    const int safe_text = std::max(1, max_text_len);
    const int safe_audio = std::max(1, max_audio_len);
    text_ids = context.empty<int32_t>("input_text_ids", {safe_text});
    audio_ids = context.empty<int32_t>("input_audio_ids", {safe_audio});
    token = context.empty<int32_t>("input_token", {1});
    bert_features = context.empty<float>("input_bert_features", {1024, safe_text});
    buffer_ = ggml_backend_alloc_ctx_tensors(context.native_handle(), backend);
    if (!buffer_) throw std::runtime_error("failed to allocate T2S input tensors");
}

T2SInputs::~T2SInputs() {
    if (buffer_) ggml_backend_buffer_free(buffer_);
}
namespace {

static std::vector<float> compute_positional_embeddings(int seq_len, int hidden_dim, float alpha, int pos_offset = 0) {
    std::vector<float> data(static_cast<size_t>(seq_len) * hidden_dim, 0.0f);
    std::vector<float> inv_denoms(static_cast<size_t>(hidden_dim / 2));
    for (int i = 0; i < hidden_dim / 2; ++i) {
        inv_denoms[static_cast<size_t>(i)] =
            1.0f / std::pow(10000.0f, (2.0f * i) / static_cast<float>(hidden_dim));
    }

    for (int i_pos = 0; i_pos < seq_len; ++i_pos) {
        int pos = i_pos + pos_offset;
        for (int i = 0; i < hidden_dim / 2; ++i) {
            float val = static_cast<float>(pos) * inv_denoms[static_cast<size_t>(i)];
            data[static_cast<size_t>(i_pos) * hidden_dim + 2 * i] = alpha * std::sin(val);
            data[static_cast<size_t>(i_pos) * hidden_dim + 2 * i + 1] = alpha * std::cos(val);
        }
    }
    return data;
}

static std::vector<float> compute_prefix_causal_mask(int seq_len, int text_len, int n_heads) {
    std::vector<float> data(static_cast<size_t>(seq_len) * seq_len * n_heads, 0.0f);
    for (int h = 0; h < n_heads; ++h) {
        for (int r = 0; r < seq_len; ++r) {
            for (int c = 0; c < seq_len; ++c) {
                int64_t idx = static_cast<int64_t>(h) * (seq_len * seq_len) +
                              static_cast<int64_t>(r) * seq_len + c;
                if (r < text_len) {
                    data[idx] = (c < text_len) ? 0.0f : -1e9f;
                } else {
                    data[idx] = (c <= r) ? 0.0f : -1e9f;
                }
            }
        }
    }
    return data;
}



// Low-level sampler for top-k/top-p logits sampling
static int32_t sample_logits(
    std::vector<float>& logits, 
    const std::vector<int32_t>& current_audio_ids,
    float temp, int top_k, float top_p, float rep_penalty, bool is_greedy,
    std::mt19937& rng
) {
    const auto probabilities = t2s_sampling_probabilities(
        logits, current_audio_ids, is_greedy ? 1.f : temp,
        is_greedy ? 1 : top_k, is_greedy ? 1.f : top_p, rep_penalty);
    if (is_greedy) return static_cast<int32_t>(std::distance(probabilities.begin(),
        std::max_element(probabilities.begin(), probabilities.end())));
    std::discrete_distribution<int32_t> distribution(probabilities.begin(), probabilities.end());
    return distribution(rng);
}

} // namespace

bool T2SModel::read_metadata(const struct gguf_context* ctx_gguf) {
    auto read_u32 = [&](const char* key) {
        const int id = gguf_find_key(ctx_gguf, key);
        return id >= 0 && gguf_get_kv_type(ctx_gguf, id) == GGUF_TYPE_UINT32
            ? static_cast<int>(gguf_get_val_u32(ctx_gguf, id)) : 0;
    };
    family = read_u32("gpt_sovits.t2s.family");
    n_layers = read_u32("gpt_sovits.t2s.n_layers");
    metadata_hidden_dim = read_u32("gpt_sovits.t2s.hidden_dim");
    n_heads = read_u32("attention.head_count");
    if (family < 1 || family > 3 || n_layers <= 0 || metadata_hidden_dim <= 0 || n_heads <= 0) return false;

    return true;
}

struct T2SModel::DecodeScratch {
    ggml_backend_t backend = nullptr;
    int max_text_len = 0;
    int max_audio_len = 0;
    int max_total_tokens = 0;
    int max_pe_rows = 0;
    ggml_type k_type = GGML_TYPE_COUNT;
    ggml_type v_type = GGML_TYPE_COUNT;
    std::unique_ptr<T2SInputs> inputs;
    std::unique_ptr<nn::KVCache> kv_cache;
    ggml_context* dev_ctx = nullptr;
    ggml_backend_buffer_t dev_buffer = nullptr;
    ggml_tensor* audio_pe_table = nullptr;
    ggml_tensor* decode_ctrl = nullptr;
    ggml_context* host_ctx = nullptr;
    ggml_backend_buffer_t host_buffer = nullptr;
    std::vector<int32_t> fallback_ctrl;
    std::vector<float> fallback_logits;
    int32_t* ctrl_host_ptr = nullptr;
    float* logits_host_ptr = nullptr;

    ~DecodeScratch() {
        if (host_buffer) ggml_backend_buffer_free(host_buffer);
        if (host_ctx) ggml_free(host_ctx);
        if (dev_buffer) ggml_backend_buffer_free(dev_buffer);
        if (dev_ctx) ggml_free(dev_ctx);
    }
};

T2SModel::T2SModel() { apply_sensitivity(); }
T2SModel::~T2SModel() = default;

void T2SModel::apply_sensitivity() {
    predict.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    bert_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    if (!decoder.layers.empty()) {
        for (size_t idx : {size_t{0}, decoder.layers.size() - 1}) {
            decoder.layers[idx].self_attn.v_proj.weight.set_sensitivity(
                nn::Parameter::Sensitivity::high);
            decoder.layers[idx].self_attn.out_proj.weight.set_sensitivity(
                nn::Parameter::Sensitivity::high);
        }
    }
}

bool T2SModel::load(const std::string& path, ggml_backend_t backend) {
    if (!backend) return false;
    decode_scratch.reset();

    std::unique_ptr<nn::io::GGUFSource> source;
    try {
        source = std::make_unique<nn::io::GGUFSource>(path);
    } catch (const std::exception& error) {
        std::cerr << "[T2S] " << error.what() << "\n";
        return false;
    }

    const gguf_context* metadata = source->metadata_context();
    const int64_t architecture_key = gguf_find_key(metadata, "general.architecture");
    const int64_t version_key = gguf_find_key(metadata, "gpt_sovits.version");
    if (architecture_key < 0 || gguf_get_kv_type(metadata, architecture_key) != GGUF_TYPE_STRING ||
        std::string(gguf_get_val_str(metadata, architecture_key)) != "gpt_sovits_t2s" ||
        version_key < 0 || gguf_get_kv_type(metadata, version_key) != GGUF_TYPE_STRING) {
        std::cerr << "[T2S] Invalid architecture or missing gpt_sovits.version metadata.\n";
        return false;
    }
    version_string = canonical_model_version(gguf_get_val_str(metadata, version_key));
    version = coarse_version_from_string(version_string);
    if (version_string.empty() || version == 0 || !read_metadata(metadata)) {
        std::cerr << "[T2S] Invalid or incomplete model metadata.\n";
        return false;
    }

    const auto text_embedding_index = source->find("word_embeddings.weight");
    if (!text_embedding_index) {
        std::cerr << "[T2S] Text embedding tensor is missing.\n";
        return false;
    }
    const nn::Shape& text_embedding_shape = source->info(*text_embedding_index).logical_shape;
    if (text_embedding_shape.empty() || text_embedding_shape[0] != metadata_hidden_dim ||
        metadata_hidden_dim % n_heads != 0) {
        std::cerr << "[T2S] Invalid or incomplete Transformer topology metadata.\n";
        return false;
    }
    const int model_hidden_dim = metadata_hidden_dim;
    decoder.reset(n_layers, n_heads, model_hidden_dim / n_heads, nn::ActivationType::RELU, 1e-5f);
    apply_sensitivity();

    nn::io::LoadResult loaded = nn::io::load_into(*this, *source, backend);
    if (!loaded) {
        std::cerr << "[T2S] " << loaded.error << "\n";
        return false;
    }
    this->to(backend);

    head_dim = model_hidden_dim / n_heads;

    // Configure head counting parameters and pack decode projections per layer
    for (int i = 0; i < n_layers; ++i) {
        decoder.layers[i].self_attn.n_heads = n_heads;
        decoder.layers[i].self_attn.head_dim = head_dim;
        decoder.layers[i].self_attn.pack_projections(backend);
    }

    if (text_position_alpha.is_bound()) {
        ggml_backend_tensor_get(text_position_alpha.local_tensor(), &text_alpha, 0, sizeof(float));
    }
    if (audio_position_alpha.is_bound()) {
        ggml_backend_tensor_get(audio_position_alpha.local_tensor(), &audio_alpha, 0, sizeof(float));
    }
    text_position_cache = compute_positional_embeddings(512, model_hidden_dim, text_alpha);
    audio_position_cache = compute_positional_embeddings(512, model_hidden_dim, audio_alpha);

    return true;
}

void T2SModel::ensure_position_cache(int text_needed, int audio_needed) {
    const int hidden_dim = metadata_hidden_dim > 0 ? metadata_hidden_dim : 512;
    const int current_text_len = static_cast<int>(text_position_cache.size() / hidden_dim);
    if (text_needed > current_text_len) {
        text_position_cache = compute_positional_embeddings(text_needed, hidden_dim, text_alpha);
    }
    const int current_audio_len = static_cast<int>(audio_position_cache.size() / hidden_dim);
    if (audio_needed > current_audio_len) {
        audio_position_cache = compute_positional_embeddings(audio_needed, hidden_dim, audio_alpha);
    }
}

std::vector<int32_t> T2SModel::forward(
    struct ggml_context* ctx_graph,
    const std::vector<int32_t>& prompt_phones,
    const std::vector<int32_t>& target_phones,
    const std::vector<int32_t>& prompt_semantics,
    struct ggml_tensor* bert_features,
    const std::vector<int32_t>& target_word2ph,
    int max_len,
    ggml_backend_t backend,
    std::mt19937& rng,
    nn::Workspace* workspace,
    const std::function<void(int)>& on_step
) {
    const int hidden_dim = metadata_hidden_dim > 0 ? metadata_hidden_dim : (n_heads * head_dim > 0 ? n_heads * head_dim : 512);
    const int text_len = static_cast<int>(prompt_phones.size() + target_phones.size());
    const int prompt_audio_len = static_cast<int>(prompt_semantics.size());
    const int max_total_tokens = std::min(
        2048, std::max(512, text_len + prompt_audio_len + std::max(1, max_len) + 16));
    ensure_position_cache(std::max(512, text_len), max_total_tokens);

    const int req_text_len = std::max(512, text_len);
    const int req_audio_len = std::max(512, max_total_tokens - text_len);
    const int pe_rows = static_cast<int>(audio_position_cache.size() / hidden_dim);
    if (!decode_scratch ||
        decode_scratch->backend != backend ||
        decode_scratch->max_text_len < req_text_len ||
        decode_scratch->max_audio_len < req_audio_len ||
        decode_scratch->max_total_tokens < max_total_tokens ||
        decode_scratch->max_pe_rows < pe_rows ||
        decode_scratch->k_type != attention_cache_config.key_type ||
        decode_scratch->v_type != attention_cache_config.value_type) {
        auto next_scratch = std::make_unique<DecodeScratch>();
        next_scratch->backend = backend;
        next_scratch->max_text_len = req_text_len;
        next_scratch->max_audio_len = req_audio_len;
        next_scratch->max_total_tokens = max_total_tokens;
        next_scratch->max_pe_rows = pe_rows;
        next_scratch->k_type = attention_cache_config.key_type;
        next_scratch->v_type = attention_cache_config.value_type;
        try {
            next_scratch->inputs = std::make_unique<T2SInputs>(
                backend, req_text_len, req_audio_len);
        } catch (const std::exception& error) {
            std::cerr << "[T2S] Failed to initialize session inputs: " << error.what() << "\n";
            return {};
        }
        next_scratch->kv_cache = std::make_unique<nn::KVCache>();
        if (!next_scratch->kv_cache->allocate(
                backend, head_dim, max_total_tokens, n_heads, n_layers, attention_cache_config)) {
            std::cerr << "[T2S] Failed to allocate attention cache.\n";
            return {};
        }
        ggml_init_params dev_init{ggml_tensor_overhead() * 8, nullptr, true};
        next_scratch->dev_ctx = ggml_init(dev_init);
        if (!next_scratch->dev_ctx) return {};
        next_scratch->audio_pe_table = ggml_new_tensor_2d(
            next_scratch->dev_ctx, GGML_TYPE_F32, hidden_dim, pe_rows);
        next_scratch->decode_ctrl = ggml_new_tensor_1d(next_scratch->dev_ctx, GGML_TYPE_I32, 4);
        next_scratch->dev_buffer = ggml_backend_alloc_ctx_tensors(next_scratch->dev_ctx, backend);
        if (!next_scratch->dev_buffer) {
            std::cerr << "[T2S] Failed to allocate persistent decode buffers.\n";
            return {};
        }
        ggml_backend_tensor_set(
            next_scratch->audio_pe_table,
            audio_position_cache.data(),
            0,
            audio_position_cache.size() * sizeof(float));

        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_buffer_type_t host_buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (host_buft) {
            ggml_init_params host_init{ggml_tensor_overhead() * 8, nullptr, true};
            next_scratch->host_ctx = ggml_init(host_init);
            if (next_scratch->host_ctx) {
                ggml_tensor* ctrl_t = ggml_new_tensor_1d(next_scratch->host_ctx, GGML_TYPE_I32, 4);
                ggml_tensor* logits_t = ggml_new_tensor_1d(next_scratch->host_ctx, GGML_TYPE_F32, 1025);
                next_scratch->host_buffer =
                    ggml_backend_alloc_ctx_tensors_from_buft(next_scratch->host_ctx, host_buft);
                if (next_scratch->host_buffer) {
                    next_scratch->ctrl_host_ptr = static_cast<int32_t*>(ctrl_t->data);
                    next_scratch->logits_host_ptr = static_cast<float*>(logits_t->data);
                } else {
                    ggml_free(next_scratch->host_ctx);
                    next_scratch->host_ctx = nullptr;
                }
            }
        }
        if (!next_scratch->ctrl_host_ptr) {
            next_scratch->fallback_ctrl.resize(4);
            next_scratch->ctrl_host_ptr = next_scratch->fallback_ctrl.data();
        }
        if (!next_scratch->logits_host_ptr) {
            next_scratch->fallback_logits.resize(1025);
            next_scratch->logits_host_ptr = next_scratch->fallback_logits.data();
        }
        decode_scratch = std::move(next_scratch);
    }
    T2SInputs* inputs = decode_scratch->inputs.get();
    nn::KVCache& attention_cache = *decode_scratch->kv_cache;

    if (!word_embeddings.weight.is_bound() || !audio_embeddings.weight.is_bound() ||
        !bert_proj.weight.is_bound() || !bert_proj.bias.is_bound() || !predict.weight.is_bound()) {
        std::cerr << "[T2S] Error: Missing model weights in GGUF weight mapping!\n";
        return {};
    }

    std::vector<int32_t> text_ids_vec;
    text_ids_vec.reserve(text_len);
    text_ids_vec.insert(text_ids_vec.end(), prompt_phones.begin(), prompt_phones.end());
    text_ids_vec.insert(text_ids_vec.end(), target_phones.begin(), target_phones.end());

    std::vector<int32_t> current_audio_ids = prompt_semantics;
    std::vector<int32_t> generated_semantics;
    int total_decoded = 0;
    bool reached_eos = false;

    struct SchedGuard {
        ggml_backend_t blas_backend = nullptr;
        ggml_backend_sched_t sched = nullptr;
        ~SchedGuard() {
            if (sched) ggml_backend_sched_free(sched);
            if (blas_backend) ggml_backend_free(blas_backend);
        }
    } guard;

    const char* bname = ggml_backend_name(backend);
    if (bname && std::strcmp(bname, "CPU") == 0) {
        guard.blas_backend = ggml_backend_init_by_name("BLAS", nullptr);
        if (guard.blas_backend) {
            ggml_backend_t sched_backends[2] = { guard.blas_backend, backend };
            guard.sched = ggml_backend_sched_new(sched_backends, nullptr, 2, 4096, false, false);
        }
    }

    const nn::ComputePolicy compute_policy = nn::ComputePolicy::for_backend(backend);

    // Context size 4MB, allocated once and reset per step to stabilize graph keys
    nn::Context step_context(4 * 1024 * 1024, backend);
    step_context.set_compute_policy(compute_policy);

    std::vector<float> temp_bert;
    std::vector<float> text_pe_data;
    std::vector<float> audio_pe_data;
    std::vector<float> mask_data;
    std::vector<float> host_logits(1025);
    std::vector<float> greedy_logits;
    greedy_logits.reserve(1025);

    float eff_temp = sampling.temperature;
    int eff_top_k = sampling.top_k;
    float eff_top_p = sampling.top_p;
    float eff_rep_penalty = sampling.repetition_penalty;
    if (const char* env_temp = std::getenv("T2S_TEMPERATURE")) eff_temp = std::strtof(env_temp, nullptr);
    if (const char* env_top_k = std::getenv("T2S_TOP_K")) eff_top_k = static_cast<int>(std::strtol(env_top_k, nullptr, 10));
    if (const char* env_top_p = std::getenv("T2S_TOP_P")) eff_top_p = std::strtof(env_top_p, nullptr);
    if (const char* env_rep_penalty = std::getenv("T2S_REPETITION_PENALTY")) eff_rep_penalty = std::strtof(env_rep_penalty, nullptr);
    const bool align_mode = (std::getenv("T2S_ALIGNMENT") != nullptr);
    const bool is_greedy = align_mode || (eff_temp <= 0.0f) || (eff_top_k == 1);
    const bool is_cpu_backend = !bname || std::strcmp(bname, "CPU") == 0;

    const auto accept_logits = [&](ggml_tensor* logits_tensor) {
        host_logits.resize(1025);
        if (is_cpu_backend) {
            ggml_backend_tensor_get(logits_tensor, host_logits.data(), 0, 1025 * sizeof(float));
        } else {
            ggml_backend_tensor_get_async(backend, logits_tensor, decode_scratch->logits_host_ptr, 0, 1025 * sizeof(float));
            ggml_backend_synchronize(backend);
            std::memcpy(host_logits.data(), decode_scratch->logits_host_ptr, 1025 * sizeof(float));
        }
        if (!std::all_of(host_logits.begin(), host_logits.end(), [](float value) { return std::isfinite(value); })) return false;
        const size_t greedy_vocab_size = total_decoded < 11 ? 1024 : host_logits.size();
        greedy_logits.assign(host_logits.begin(), host_logits.begin() + greedy_vocab_size);
        if (std::isfinite(eff_rep_penalty) && eff_rep_penalty > 0.0f) {
            apply_t2s_repetition_penalty(greedy_logits, current_audio_ids, eff_rep_penalty);
        }
        const int32_t greedy_token = static_cast<int32_t>(std::distance(
            greedy_logits.begin(),
            std::max_element(greedy_logits.begin(), greedy_logits.end())));
        if (total_decoded < 11) {
            host_logits.resize(1024);
        }
        const int32_t next_token = sample_logits(
            host_logits, current_audio_ids, eff_temp, eff_top_k, eff_top_p, eff_rep_penalty, is_greedy, rng);
        if (next_token == 1024 || greedy_token == 1024) { reached_eos = true; return false; }
        current_audio_ids.push_back(next_token);
        generated_semantics.push_back(next_token);
        total_decoded++;
        return true;
    };

    // Prefill is request-shaped and intentionally built once per request.
    if (max_len > 0 && text_len + static_cast<int>(current_audio_ids.size()) < max_total_tokens) {
        const int audio_len = static_cast<int>(current_audio_ids.size());
        step_context.reset();
        ggml_cgraph* prefill_graph = step_context.create_graph();
        ggml_tensor* prefill_logits = prefill(
            step_context, *inputs, attention_cache, prefill_graph, text_len, audio_len,
            text_ids_vec, current_audio_ids, temp_bert, text_pe_data, audio_pe_data, mask_data,
            bert_features, backend);
        if (guard.sched) {
            ggml_backend_sched_reset(guard.sched);
            if (!ggml_backend_sched_alloc_graph(guard.sched, prefill_graph)) {
                std::cerr << "[T2S] Error: Failed to allocate prefill graph.\n";
                return {};
            }
            step_context.materialize();
            ggml_ops_ext::ops_backend_sched_graph_compute(guard.sched, prefill_graph);
        } else {
            try {
                nn::Executor prefill_executor(backend, workspace, compute_policy);
                prefill_executor.prepare(step_context, prefill_graph);
                prefill_executor.compute(step_context, prefill_graph);
            } catch (const std::exception& error) {
                std::cerr << "[T2S] " << error.what() << "\n";
                return {};
            }
        }
        if (!accept_logits(prefill_logits)) {
            return generated_semantics;
        }
    }

    if (total_decoded < max_len && text_len + static_cast<int>(current_audio_ids.size()) < max_total_tokens) {
        nn::Context decode_context(4 * 1024 * 1024, backend);
        decode_context.set_compute_policy(compute_policy);
        ggml_context* ctx_decode = decode_context.native_handle();
        ggml_tensor* ctrl = decode_scratch->decode_ctrl;
        ggml_tensor* token_view = ggml_view_1d(ctx_decode, ctrl, 1, 0);
        ggml_tensor* position_tensor = ggml_view_1d(ctx_decode, ctrl, 1, sizeof(int32_t));
        ggml_tensor* length_tensor = ggml_view_1d(ctx_decode, ctrl, 1, 2 * sizeof(int32_t));
        ggml_tensor* pe_idx_tensor = ggml_view_1d(ctx_decode, ctrl, 1, 3 * sizeof(int32_t));
        ggml_tensor* position_embedding = ggml_get_rows(
            ctx_decode, decode_scratch->audio_pe_table, pe_idx_tensor);
        ggml_tensor* x = audio_embeddings(decode_context, token_view);
        x = ggml_add(ctx_decode, x, position_embedding);
        x = decoder.decode(
            decode_context, x, attention_cache, position_tensor, length_tensor);
        ggml_tensor* logits = predict(decode_context, x);
        ggml_cgraph* decode_graph = decode_context.build(logits);
        ggml_ops_ext::assign_graph_uid(decode_graph);
        nn::Executor decode_executor(backend, workspace, compute_policy);
        decode_executor.prepare(decode_context, decode_graph);
        decode_context.materialize();

        ggml_ops_ext::ops_backend_lane_guard lane_guard(backend);

        while (total_decoded < max_len) {
            const int audio_len = static_cast<int>(current_audio_ids.size());
            const int valid_length = text_len + audio_len;
            if (valid_length >= max_total_tokens) break;
            decode_scratch->ctrl_host_ptr[0] = current_audio_ids.back();
            decode_scratch->ctrl_host_ptr[1] = valid_length - 1;
            decode_scratch->ctrl_host_ptr[2] = valid_length;
            decode_scratch->ctrl_host_ptr[3] = audio_len - 1;
            if (is_cpu_backend) {
                ggml_backend_tensor_set(ctrl, decode_scratch->ctrl_host_ptr, 0, 4 * sizeof(int32_t));
            } else {
                ggml_backend_tensor_set_async(backend, ctrl, decode_scratch->ctrl_host_ptr, 0, 4 * sizeof(int32_t));
            }
            const enum ggml_status status = is_cpu_backend
                ? ggml_backend_graph_compute(backend, decode_graph)
                : ggml_backend_graph_compute_async(backend, decode_graph);
            if (status != GGML_STATUS_SUCCESS) {
                std::cerr << "[T2S] Error: decode graph compute failed.\n";
                return {};
            }
            if (!accept_logits(logits)) break;
            if (on_step) on_step(total_decoded);
        }
    }
    if (!reached_eos) {
        std::cerr << "[T2S] Generation did not reach EOS within the context/token budget; refusing incomplete or degenerate speech.\n";
        return {};
    }
    return generated_semantics;
}

struct ggml_tensor* T2SModel::prefill(
    nn::Context& step_context,
    T2SInputs& inputs,
    nn::KVCache& attention_cache,
    struct ggml_cgraph* cgraph,
    int text_len,
    int audio_len,
    const std::vector<int32_t>& text_ids_vec,
    const std::vector<int32_t>& current_audio_ids,
    std::vector<float>& temp_bert,
    std::vector<float>& text_pe_data,
    std::vector<float>& audio_pe_data,
    std::vector<float>& mask_data,
    struct ggml_tensor* bert_features,
    ggml_backend_t backend
) {
    struct ggml_context* ctx_step = step_context.native_handle();
    struct ggml_tensor* x = nullptr;
    struct ggml_tensor* bert_features_local = nullptr;
    struct ggml_tensor* text_ids_tensor_view = nullptr;
    struct ggml_tensor* audio_ids_tensor_view = nullptr;
    struct ggml_tensor* text_pe = nullptr;
    struct ggml_tensor* audio_pe = nullptr;
    struct ggml_tensor* mask = nullptr;

    struct ggml_tensor* t_emb = nullptr;
    struct ggml_tensor* text_fused = nullptr;
    struct ggml_tensor* text_rep = nullptr;
    struct ggml_tensor* audio_rep = nullptr;

    temp_bert.resize(1024 * text_len);
        if (bert_features->buffer) {
            ggml_backend_tensor_get(bert_features, temp_bert.data(), 0, temp_bert.size() * sizeof(float));
        } else if (bert_features->data) {
            std::memcpy(temp_bert.data(), bert_features->data, temp_bert.size() * sizeof(float));
        }

        // First step: Process prompt phones and prompt semantics entirely
        inputs.context.write(inputs.bert_features, temp_bert.data(), temp_bert.size());

        bert_features_local = ggml_view_2d(ctx_step, inputs.bert_features, 1024, text_len, inputs.bert_features->nb[1], 0);

        struct ggml_tensor* bert_proj_aligned = bert_proj(step_context, bert_features_local);

        // Text embeddings
        inputs.context.write(inputs.text_ids, text_ids_vec.data(), text_len);

        text_ids_tensor_view = ggml_view_1d(ctx_step, inputs.text_ids, text_len, 0);

        t_emb = word_embeddings(step_context, text_ids_tensor_view);
        text_fused = ggml_add(ctx_step, t_emb, bert_proj_aligned);

        const int hidden_dim = metadata_hidden_dim > 0 ? metadata_hidden_dim : (n_heads * head_dim > 0 ? n_heads * head_dim : 512);
        ensure_position_cache(text_len, std::max(1, audio_len));

        text_pe_data.assign(text_position_cache.begin(), text_position_cache.begin() + text_len * hidden_dim);
        text_pe = step_context.input<float>(
            "text_position", {hidden_dim, text_len}, nn::data::borrow(text_pe_data));

        text_rep = ggml_add(ctx_step, text_fused, text_pe);

        if (audio_len > 0) {
            // Audio embeddings
            inputs.context.write(inputs.audio_ids, current_audio_ids.data(), audio_len);

            audio_ids_tensor_view = ggml_view_1d(ctx_step, inputs.audio_ids, audio_len, 0);

            struct ggml_tensor* a_emb = audio_embeddings(step_context, audio_ids_tensor_view);

            audio_pe_data.assign(audio_position_cache.begin(), audio_position_cache.begin() + audio_len * hidden_dim);
            audio_pe = step_context.input<float>(
                "audio_position", {hidden_dim, audio_len}, nn::data::borrow(audio_pe_data));

            audio_rep = ggml_add(ctx_step, a_emb, audio_pe);
            x = ggml_concat(ctx_step, text_rep, audio_rep, 1);
        } else {
            x = text_rep;
        }

    int total_len = text_len + audio_len;

    // Generate mask
    mask_data = compute_prefix_causal_mask(total_len, text_len, n_heads);
    mask = step_context.input<float>(
        "attention_mask", {total_len, total_len, n_heads}, nn::data::borrow(mask_data));
 
    int q_len = total_len;
 
    // Execute decoder stack
    x = decoder.prefill(step_context, x, attention_cache, mask);

    // Predict logits
    struct ggml_tensor* last_token_rep = ggml_view_2d(ctx_step, x, hidden_dim, 1, x->nb[1], (q_len - 1) * x->nb[1]);
    struct ggml_tensor* logits_tensor = predict(step_context, last_token_rep);
    ggml_build_forward_expand(cgraph, logits_tensor);
    return logits_tensor;
}

int32_t T2SModel::sample_next_token(
    std::vector<float>& host_logits,
    const std::vector<int32_t>& current_audio_ids,
    int total_decoded,
    std::mt19937& rng
) {
    if (total_decoded < 11) {
        host_logits.resize(1024);
    }

    // Config sampling
    float temp = sampling.temperature;
    int top_k = sampling.top_k;
    float top_p = sampling.top_p;
    float rep_penalty = sampling.repetition_penalty;
    const char* env_temp = std::getenv("T2S_TEMPERATURE");
    if (env_temp) temp = std::strtof(env_temp, nullptr);
    const char* env_top_k = std::getenv("T2S_TOP_K");
    if (env_top_k) top_k = (int)std::strtol(env_top_k, nullptr, 10);
    const char* env_top_p = std::getenv("T2S_TOP_P");
    if (env_top_p) top_p = std::strtof(env_top_p, nullptr);
    const char* env_rep_penalty = std::getenv("T2S_REPETITION_PENALTY");
    if (env_rep_penalty) rep_penalty = std::strtof(env_rep_penalty, nullptr);

    bool align_mode = (std::getenv("T2S_ALIGNMENT") != nullptr);
    bool is_greedy = align_mode || (temp <= 0.0f) || (top_k == 1);
    return sample_logits(host_logits, current_audio_ids, temp, top_k, top_p, rep_penalty, is_greedy, rng);
}

} // namespace gpt_sovits
