#include "models/talker.h"

#include "ggml-alloc.h"
#include "ggml-impl.h"
#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"
#include "ops/ops.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace qwen3_tts {
namespace {

std::atomic<uint64_t> g_next_qwen3_graph_uid{10000};

class FilteredSource final : public nn::io::Source {
public:
    FilteredSource(nn::io::Source& inner, size_t excluded_index)
        : inner_(inner), excluded_(excluded_index) {
        const size_t n = inner_.size();
        map_.reserve(n > 0 ? n - 1 : 0);
        for (size_t i = 0; i < n; ++i) {
            if (i == excluded_) continue;
            const size_t out_idx = map_.size();
            map_.push_back(i);
            by_name_.emplace(inner_.info(i).name, out_idx);
        }
    }

    size_t size() const override { return map_.size(); }
    const nn::io::TensorInfo& info(size_t index) const override {
        return inner_.info(map_.at(index));
    }
    std::optional<size_t> find(std::string_view name) const override {
        const auto it = by_name_.find(std::string(name));
        if (it == by_name_.end()) return std::nullopt;
        return it->second;
    }
    bool read(size_t index, size_t offset, void* destination, size_t bytes) override {
        return inner_.read(map_.at(index), offset, destination, bytes);
    }

private:
    nn::io::Source& inner_;
    size_t excluded_ = 0;
    std::vector<size_t> map_;
    std::unordered_map<std::string, size_t> by_name_;
};

bool read_gguf_u32(const gguf_context* ctx, const char* key, int& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_UINT32) {
        out = static_cast<int>(gguf_get_val_u32(ctx, idx));
        return true;
    }
    if (t == GGUF_TYPE_INT32) {
        out = gguf_get_val_i32(ctx, idx);
        return true;
    }
    return false;
}

bool read_gguf_f32(const gguf_context* ctx, const char* key, float& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_FLOAT32) return false;
    out = gguf_get_val_f32(ctx, idx);
    return true;
}

bool read_gguf_str(const gguf_context* ctx, const char* key, std::string& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_STRING) return false;
    out = gguf_get_val_str(ctx, idx);
    return true;
}

bool read_gguf_bool(const gguf_context* ctx, const char* key, bool& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_BOOL) return false;
    out = gguf_get_val_bool(ctx, idx);
    return true;
}

void read_gguf_str_array(const gguf_context* ctx, const char* key, std::vector<std::string>& out) {
    out.clear();
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_ARRAY) return;
    if (gguf_get_arr_type(ctx, idx) != GGUF_TYPE_STRING) return;
    const size_t n = gguf_get_arr_n(ctx, idx);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        out.emplace_back(gguf_get_arr_str(ctx, idx, i));
    }
}

void read_gguf_i32_array(const gguf_context* ctx, const char* key, std::vector<int32_t>& out) {
    out.clear();
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_ARRAY) return;
    const gguf_type at = gguf_get_arr_type(ctx, idx);
    const size_t n = gguf_get_arr_n(ctx, idx);
    const void* data = gguf_get_arr_data(ctx, idx);
    out.resize(n);
    if (at == GGUF_TYPE_INT32) {
        std::memcpy(out.data(), data, n * sizeof(int32_t));
    } else if (at == GGUF_TYPE_UINT32) {
        const auto* u = static_cast<const uint32_t*>(data);
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(u[i]);
    } else {
        out.clear();
    }
}

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

void dump_float_bin(const std::string& dir, const std::string& name, const float* data, size_t count) {
    if (dir.empty() || !data || count == 0) return;
    std::filesystem::create_directories(std::filesystem::u8path(dir));
    std::ofstream out(std::filesystem::u8path(dir) / name, std::ios::binary);
    if (out) out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(float)));
}

void dump_i32_bin(const std::string& dir, const std::string& name, const int32_t* data, size_t count) {
    if (dir.empty() || !data || count == 0) return;
    std::filesystem::create_directories(std::filesystem::u8path(dir));
    std::ofstream out(std::filesystem::u8path(dir) / name, std::ios::binary);
    if (out) out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(int32_t)));
}

int32_t sample_logits_vec(
    std::vector<float>& logits,
    const std::vector<int32_t>* history,
    float repetition_penalty,
    float temperature,
    int top_k,
    float top_p,
    bool do_sample,
    bool greedy,
    std::mt19937_64& rng
) {
    const int vocab = static_cast<int>(logits.size());
    if (history && repetition_penalty > 0.0f && repetition_penalty != 1.0f) {
        std::vector<uint8_t> seen(vocab, 0);
        for (int32_t tok : *history) {
            if (tok >= 0 && tok < vocab && !seen[tok]) {
                seen[tok] = 1;
                float& s = logits[tok];
                if (std::isfinite(s)) {
                    s = (s < 0.0f) ? (s * repetition_penalty) : (s / repetition_penalty);
                }
            }
        }
    }

    if (greedy || !do_sample || temperature <= 0.0f || top_k == 1) {
        int best_idx = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab; ++i) {
            if (std::isfinite(logits[i]) && logits[i] > best_val) {
                best_val = logits[i];
                best_idx = i;
            }
        }
        return best_idx;
    }

    const float inv_temp = 1.0f / temperature;
    std::vector<std::pair<float, int>> candidates;
    candidates.reserve(vocab);
    for (int i = 0; i < vocab; ++i) {
        const float v = logits[i];
        if (std::isfinite(v) && v > -1e30f) {
            candidates.emplace_back(v * inv_temp, i);
        }
    }
    if (candidates.empty()) return 0;

    if (top_k > 0 && top_k < static_cast<int>(candidates.size())) {
        std::nth_element(
            candidates.begin(), candidates.begin() + top_k, candidates.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        candidates.resize(static_cast<size_t>(top_k));
    }

    std::sort(
        candidates.begin(), candidates.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    const float max_l = candidates[0].first;
    std::vector<double> probs(candidates.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const double p = std::exp(static_cast<double>(candidates[i].first - max_l));
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0) return candidates[0].second;
    for (double& p : probs) p /= sum_p;

    size_t keep = probs.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= static_cast<double>(top_p)) {
                keep = i + 1;
                break;
            }
        }
    }

    std::discrete_distribution<size_t> dist(probs.begin(), probs.begin() + static_cast<std::ptrdiff_t>(keep));
    return candidates[dist(rng)].second;
}

} // namespace

void Qwen3TTSCodePredictorInner::configure(const Qwen3TTSTalkerConfig& cfg) {
    codec_embedding.clear();
    for (int i = 0; i < cfg.num_code_groups - 1; ++i) {
        codec_embedding.emplace_back();
    }
    layers.clear();
    for (int i = 0; i < cfg.cp_num_layers; ++i) {
        auto& layer = layers.emplace_back();
        layer.input_layernorm.eps = cfg.cp_rms_norm_eps;
        layer.post_attention_layernorm.eps = cfg.cp_rms_norm_eps;
        layer.self_attn.n_heads = cfg.cp_num_heads;
        layer.self_attn.n_kv_heads = cfg.cp_num_kv_heads;
        layer.self_attn.head_dim = cfg.cp_head_dim;
        layer.self_attn.rms_norm_eps = cfg.cp_rms_norm_eps;
        layer.self_attn.rope_theta = cfg.cp_rope_theta;
        layer.self_attn.max_position_embeddings = cfg.cp_max_pos;
        layer.self_attn.configure_qk_norm(true);
    }
    norm.eps = cfg.cp_rms_norm_eps;
}

void Qwen3TTSCodePredictor::configure(const Qwen3TTSTalkerConfig& cfg) {
    model.configure(cfg);
    lm_head.clear();
    for (int i = 0; i < cfg.num_code_groups - 1; ++i) {
        lm_head.emplace_back();
    }
    if (cfg.talker_hidden_size != cfg.cp_hidden_size && !small_to_mtp_projection) {
        small_to_mtp_projection = &submodule<nn::Linear>("mtp_proj");
    }
}

void Qwen3TTSTalkerInner::configure(const Qwen3TTSTalkerConfig& cfg) {
    layers.clear();
    for (int i = 0; i < cfg.talker_num_layers; ++i) {
        auto& layer = layers.emplace_back();
        layer.input_layernorm.eps = cfg.talker_rms_norm_eps;
        layer.post_attention_layernorm.eps = cfg.talker_rms_norm_eps;
        layer.self_attn.n_heads = cfg.talker_num_heads;
        layer.self_attn.n_kv_heads = cfg.talker_num_kv_heads;
        layer.self_attn.head_dim = cfg.talker_head_dim;
        layer.self_attn.rms_norm_eps = cfg.talker_rms_norm_eps;
        layer.self_attn.rope_theta = cfg.talker_rope_theta;
        layer.self_attn.max_position_embeddings = cfg.talker_max_pos;
        layer.self_attn.configure_qk_norm(true);
    }
    norm.eps = cfg.talker_rms_norm_eps;
}

void Qwen3TTSTalkerSubmodule::configure(const Qwen3TTSTalkerConfig& cfg) {
    model.configure(cfg);
    code_predictor.configure(cfg);
}

struct Qwen3TTSTalkerModel::TextEmbeddingStore {
    std::vector<uint8_t> data;
    ggml_type storage_type = GGML_TYPE_COUNT;
    int64_t dim = 0;
    int64_t vocab = 0;
    size_t row_bytes = 0;
};

struct Qwen3TTSTalkerModel::DecodeScratch {
    ggml_backend_t backend = nullptr;
    bool is_cpu = true;
    int talker_capacity = 0;
    int talker_hidden = 0;
    int talker_vocab = 0;
    int cp_hidden = 0;
    int cp_vocab = 0;
    int num_code_groups = 16;
    int max_trailing = 0;

    std::unique_ptr<nn::KVCache> talker_kv;
    std::unique_ptr<nn::KVCache> cp_kv;

    // Persistent device buffers for Talker decode and static 15-step CodePredictor graphs
    ggml_context* dev_ctx = nullptr;
    ggml_backend_buffer_t dev_buffer = nullptr;
    ggml_tensor* talker_ctrl = nullptr;      // I32 [20]: c0..c15, pos, valid_len, trailing_idx
    ggml_tensor* dev_trailing = nullptr;     // F32 [talker_hidden, max_trailing]
    ggml_tensor* cp_past_hidden = nullptr;   // F32 [talker_hidden, 1]
    ggml_tensor* cp_ctrl = nullptr;          // I32 [4]: token_id, pos, valid_len, c0_for_prefill
    ggml_tensor* cp_prefill_pos = nullptr;   // I32 [2]: {0, 1}
    ggml_tensor* cp_prefill_zero = nullptr;  // I32 [1]: {0}
    ggml_tensor* cp_prefill_two = nullptr;   // I32 [1]: {2}
    ggml_tensor* cp_prefill_mask = nullptr;  // F32 [cp_kv_cap, 2, cp_num_heads]

    // Host-pinned mirrors
    ggml_context* host_ctx = nullptr;
    ggml_backend_buffer_t host_buffer = nullptr;
    int32_t* talker_ctrl_host = nullptr;
    int32_t* cp_ctrl_host = nullptr;
    float* talker_out_host = nullptr;
    float* cp_past_hidden_host = nullptr;
    float* cp_logits_host = nullptr;

    std::vector<float> fallback_talker_out;
    std::vector<float> fallback_cp_logits;

    // Persistent Talker single-token decode graph (CUDA Graph across requests)
    struct TalkerDecodeGraph {
        std::unique_ptr<nn::Context> ctx;
        ggml_cgraph* graph = nullptr;
        ggml_tensor* out_pack = nullptr;
        std::unique_ptr<nn::Executor> executor;
    } talker_decode;

    // Persistent CodePredictor step graphs (0: prefill 2 tokens -> lm_head[0], 1..14: decode 1 token -> lm_head[i])
    struct CPGraph {
        std::unique_ptr<nn::Context> ctx;
        ggml_cgraph* graph = nullptr;
        ggml_tensor* logits = nullptr;
        std::unique_ptr<nn::Executor> executor;
    };
    std::vector<CPGraph> cp_graphs;

    ~DecodeScratch() {
        talker_decode.executor.reset();
        talker_decode.ctx.reset();
        cp_graphs.clear();
        talker_kv.reset();
        cp_kv.reset();
        if (host_buffer) ggml_backend_buffer_free(host_buffer);
        if (host_ctx) ggml_free(host_ctx);
        if (dev_buffer) ggml_backend_buffer_free(dev_buffer);
        if (dev_ctx) ggml_free(dev_ctx);
    }

    bool init(
        Qwen3TTSTalkerModel& owner,
        ggml_backend_t b,
        nn::Workspace* workspace,
        int needed_talker_cap,
        int needed_trailing
    ) {
        backend = b;
        const char* bname = ggml_backend_name(b);
        is_cpu = (!bname || std::strcmp(bname, "CPU") == 0);
        talker_capacity = std::max(512, needed_talker_cap);
        max_trailing = std::max(512, needed_trailing);
        talker_hidden = owner.config.talker_hidden_size;
        talker_vocab = owner.config.talker_vocab_size;
        cp_hidden = owner.config.cp_hidden_size;
        cp_vocab = owner.config.cp_vocab_size;
        num_code_groups = owner.config.num_code_groups;

        talker_kv = std::make_unique<nn::KVCache>();
        cp_kv = std::make_unique<nn::KVCache>();
        nn::KVCacheConfig kv_cfg;
        kv_cfg.key_type = GGML_TYPE_F16;
        kv_cfg.value_type = GGML_TYPE_F16;

        if (!talker_kv->allocate(
                b, owner.config.talker_head_dim, talker_capacity,
                owner.config.talker_num_kv_heads, owner.config.talker_num_layers, kv_cfg)) {
            return false;
        }
        constexpr int cp_kv_cap = 24;
        if (!cp_kv->allocate(
                b, owner.config.cp_head_dim, cp_kv_cap,
                owner.config.cp_num_kv_heads, owner.config.cp_num_layers, kv_cfg)) {
            return false;
        }

        ggml_init_params d_init{ggml_tensor_overhead() * 32, nullptr, true};
        dev_ctx = ggml_init(d_init);
        if (!dev_ctx) return false;
        talker_ctrl = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_I32, 20);
        dev_trailing = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_F32, talker_hidden, max_trailing);
        cp_past_hidden = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_F32, talker_hidden, 1);
        cp_ctrl = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_I32, 4);
        cp_prefill_pos = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_I32, 2);
        cp_prefill_zero = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_I32, 1);
        cp_prefill_two = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_I32, 1);
        cp_prefill_mask = ggml_new_tensor_3d(dev_ctx, GGML_TYPE_F32, cp_kv_cap, 2, owner.config.cp_num_heads);
        dev_buffer = ggml_backend_alloc_ctx_tensors(dev_ctx, b);
        if (!dev_buffer) return false;

        // Upload static CodePredictor prefill constants into persistent dev_buffer
        {
            const int32_t pos_vals[2] = {0, 1};
            const int32_t zero_val = 0;
            const int32_t two_val = 2;
            ggml_backend_tensor_set(cp_prefill_pos, pos_vals, 0, sizeof(pos_vals));
            ggml_backend_tensor_set(cp_prefill_zero, &zero_val, 0, sizeof(zero_val));
            ggml_backend_tensor_set(cp_prefill_two, &two_val, 0, sizeof(two_val));
            std::vector<float> mask_vals(static_cast<size_t>(cp_kv_cap) * 2 * owner.config.cp_num_heads, 0.0f);
            for (int r = 0; r < 2; ++r) {
                for (int c = r + 1; c < cp_kv_cap; ++c) {
                    mask_vals[static_cast<size_t>(r) * cp_kv_cap + c] = -1e9f;
                }
            }
            const size_t plane = static_cast<size_t>(cp_kv_cap) * 2;
            for (int h = 1; h < owner.config.cp_num_heads; ++h) {
                std::memcpy(mask_vals.data() + static_cast<size_t>(h) * plane, mask_vals.data(), plane * sizeof(float));
            }
            ggml_backend_tensor_set(cp_prefill_mask, mask_vals.data(), 0, mask_vals.size() * sizeof(float));
        }

        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        ggml_backend_buffer_type_t host_buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (host_buft) {
            ggml_init_params h_init{ggml_tensor_overhead() * 16, nullptr, true};
            host_ctx = ggml_init(h_init);
            if (host_ctx) {
                ggml_tensor* h_tctrl = ggml_new_tensor_1d(host_ctx, GGML_TYPE_I32, 20);
                ggml_tensor* h_cctrl = ggml_new_tensor_1d(host_ctx, GGML_TYPE_I32, 4);
                ggml_tensor* h_tout = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, talker_vocab + talker_hidden);
                ggml_tensor* h_cphid = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, talker_hidden);
                ggml_tensor* h_cplog = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, cp_vocab);
                host_buffer = ggml_backend_alloc_ctx_tensors_from_buft(host_ctx, host_buft);
                if (host_buffer) {
                    talker_ctrl_host = static_cast<int32_t*>(h_tctrl->data);
                    cp_ctrl_host = static_cast<int32_t*>(h_cctrl->data);
                    talker_out_host = static_cast<float*>(h_tout->data);
                    cp_past_hidden_host = static_cast<float*>(h_cphid->data);
                    cp_logits_host = static_cast<float*>(h_cplog->data);
                } else {
                    ggml_free(host_ctx);
                    host_ctx = nullptr;
                }
            }
        }
        fallback_talker_out.resize(static_cast<size_t>(talker_vocab + talker_hidden));
        fallback_cp_logits.resize(static_cast<size_t>(cp_vocab));

        return build_talker_decode_graph(owner) && build_cp_graphs(owner, workspace);
    }

    bool build_talker_decode_graph(Qwen3TTSTalkerModel& owner) {
        const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(backend);
        talker_decode.ctx = std::make_unique<nn::Context>(4 * 1024 * 1024);
        talker_decode.ctx->set_compute_policy(policy);
        ggml_context* dctx = talker_decode.ctx->native_handle();
        ggml_tensor* t_ctrl = talker_ctrl;

        ggml_tensor* c0_view = ggml_view_1d(dctx, t_ctrl, 1, 0);
        ggml_tensor* pos_view = ggml_view_1d(dctx, t_ctrl, 1, 16 * sizeof(int32_t));
        ggml_tensor* len_view = ggml_view_1d(dctx, t_ctrl, 1, 17 * sizeof(int32_t));
        ggml_tensor* tr_view = ggml_view_1d(dctx, t_ctrl, 1, 18 * sizeof(int32_t));

        ggml_tensor* step_emb = owner.talker->model.codec_embedding.forward(*talker_decode.ctx, c0_view);
        for (int g = 1; g < num_code_groups; ++g) {
            ggml_tensor* cg_view = ggml_view_1d(dctx, t_ctrl, 1, static_cast<size_t>(g) * sizeof(int32_t));
            ggml_tensor* g_emb = owner.talker->code_predictor.model.codec_embedding[static_cast<size_t>(g - 1)]
                .forward(*talker_decode.ctx, cg_view);
            step_emb = ggml_add(dctx, step_emb, g_emb);
        }
        ggml_tensor* trail_emb = ggml_get_rows(dctx, dev_trailing, tr_view);
        step_emb = ggml_add(dctx, step_emb, trail_emb);

        ggml_tensor* dh = step_emb;
        for (int l = 0; l < owner.config.talker_num_layers; ++l) {
            dh = owner.talker->model.layers[static_cast<size_t>(l)].forward_decode(
                *talker_decode.ctx, dh, *talker_kv, l, pos_view, len_view, backend);
        }
        dh = owner.talker->model.norm.forward(*talker_decode.ctx, dh);
        ggml_tensor* decode_logits = owner.talker->codec_head.forward(*talker_decode.ctx, dh);
        talker_decode.out_pack = ggml_concat(dctx, decode_logits, dh, 0);

        talker_decode.graph = talker_decode.ctx->build(talker_decode.out_pack);
        talker_decode.graph->uid = g_next_qwen3_graph_uid.fetch_add(1, std::memory_order_relaxed);
        talker_decode.executor = std::make_unique<nn::Executor>(backend, nullptr, policy);
        talker_decode.executor->prepare(*talker_decode.ctx, talker_decode.graph);
        talker_decode.ctx->materialize();
        return true;
    }

    bool build_cp_graphs(Qwen3TTSTalkerModel& owner, nn::Workspace* workspace) {
        const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(backend);
        auto& cp = owner.talker->code_predictor;
        const int n_steps = num_code_groups - 1; // 15
        cp_graphs.resize(static_cast<size_t>(n_steps));

        // Step 0: prefill 2 tokens [past_hidden, talker.codec_embedding(c0)]
        {
            auto& step = cp_graphs[0];
            step.ctx = std::make_unique<nn::Context>(4 * 1024 * 1024);
            step.ctx->set_compute_policy(policy);
            ggml_context* ctx = step.ctx->native_handle();

            ggml_tensor* c0_id = ggml_view_1d(ctx, cp_ctrl, 1, 0);
            ggml_tensor* c0_emb = owner.talker->model.codec_embedding.forward(*step.ctx, c0_id);
            ggml_tensor* seq = ggml_concat(ctx, cp_past_hidden, c0_emb, 1); // [talker_hidden, 2]
            ggml_tensor* h = cp.project_input(*step.ctx, seq);

            for (int l = 0; l < owner.config.cp_num_layers; ++l) {
                h = cp.model.layers[static_cast<size_t>(l)].forward_decode(
                    *step.ctx, h, *cp_kv, l, cp_prefill_pos, cp_prefill_two,
                    backend, cp_prefill_mask, cp_prefill_zero);
            }
            h = cp.model.norm.forward(*step.ctx, h);
            ggml_tensor* last = ggml_cont(ctx, ggml_view_2d(ctx, h, cp_hidden, 1, h->nb[1], h->nb[1]));
            step.logits = cp.lm_head[0].forward(*step.ctx, last);
            step.graph = step.ctx->build(step.logits);
            step.graph->uid = g_next_qwen3_graph_uid.fetch_add(1, std::memory_order_relaxed);
            step.executor = std::make_unique<nn::Executor>(backend, nullptr, policy);
            step.executor->prepare(*step.ctx, step.graph);
            step.ctx->materialize();
        }

        // Steps 1..14: single-token decode predicting codebook i+1 from codebook i
        for (int i = 1; i < n_steps; ++i) {
            auto& step = cp_graphs[static_cast<size_t>(i)];
            step.ctx = std::make_unique<nn::Context>(4 * 1024 * 1024);
            step.ctx->set_compute_policy(policy);
            ggml_context* ctx = step.ctx->native_handle();

            ggml_tensor* tok_id = ggml_view_1d(ctx, cp_ctrl, 1, 0);
            ggml_tensor* pos_t = ggml_view_1d(ctx, cp_ctrl, 1, sizeof(int32_t));
            ggml_tensor* valid_len_t = ggml_view_1d(ctx, cp_ctrl, 1, 2 * sizeof(int32_t));

            ggml_tensor* emb = cp.model.codec_embedding[static_cast<size_t>(i - 1)].forward(*step.ctx, tok_id);
            ggml_tensor* h = cp.project_input(*step.ctx, emb);

            for (int l = 0; l < owner.config.cp_num_layers; ++l) {
                h = cp.model.layers[static_cast<size_t>(l)].forward_decode(
                    *step.ctx, h, *cp_kv, l, pos_t, valid_len_t, backend);
            }
            h = cp.model.norm.forward(*step.ctx, h);
            step.logits = cp.lm_head[static_cast<size_t>(i)].forward(*step.ctx, h);
            step.graph = step.ctx->build(step.logits);
            step.graph->uid = g_next_qwen3_graph_uid.fetch_add(1, std::memory_order_relaxed);
            step.executor = std::make_unique<nn::Executor>(backend, nullptr, policy);
            step.executor->prepare(*step.ctx, step.graph);
            step.ctx->materialize();
        }

        return true;
    }
};

Qwen3TTSTalkerModel::Qwen3TTSTalkerModel() {
    configure(config);
}

Qwen3TTSTalkerModel::Qwen3TTSTalkerModel(const Qwen3TTSTalkerConfig& cfg) {
    configure(cfg);
}

Qwen3TTSTalkerModel::~Qwen3TTSTalkerModel() = default;

void Qwen3TTSTalkerModel::configure(const Qwen3TTSTalkerConfig& cfg) {
    config = cfg;
    clear_submodules();
    speaker_encoder = nullptr;
    talker = &submodule<Qwen3TTSTalkerSubmodule>("talker");
    if (config.has_speaker_encoder) {
        speaker_encoder = &submodule<Qwen3TTSSpeakerEncoder>("speaker_encoder", config.speaker_enc_dim);
        speaker_encoder->enc_dim = config.speaker_enc_dim;
    }
    talker->configure(config);
}

bool Qwen3TTSTalkerModel::load(const std::string& path, ggml_backend_t target_backend) {
    if (!target_backend) return false;
    scratch_.reset();
    text_emb_store_.reset();

    std::unique_ptr<nn::io::GGUFSource> source;
    try {
        source = std::make_unique<nn::io::GGUFSource>(path);
    } catch (const std::exception& error) {
        std::cerr << "[Qwen3TTS Talker] " << error.what() << "\n";
        return false;
    }

    const gguf_context* meta = source->metadata_context();
    std::string arch;
    if (!read_gguf_str(meta, "general.architecture", arch) || arch != "qwen3_tts_talker") {
        std::cerr << "[Qwen3TTS Talker] Invalid GGUF architecture: '" << arch << "'\n";
        return false;
    }

    Qwen3TTSTalkerConfig cfg;
    read_gguf_str(meta, "qwen3_tts.model_type", cfg.tts_model_type);
    read_gguf_str(meta, "qwen3_tts.model_size", cfg.tts_model_size);
    read_gguf_bool(meta, "qwen3_tts.has_speaker_encoder", cfg.has_speaker_encoder);
    read_gguf_u32(meta, "qwen3_tts.speaker_enc_dim", cfg.speaker_enc_dim);

    read_gguf_u32(meta, "qwen3_tts.talker.hidden_size", cfg.talker_hidden_size);
    read_gguf_u32(meta, "qwen3_tts.talker.intermediate_size", cfg.talker_intermediate_size);
    read_gguf_u32(meta, "qwen3_tts.talker.num_hidden_layers", cfg.talker_num_layers);
    read_gguf_u32(meta, "qwen3_tts.talker.num_attention_heads", cfg.talker_num_heads);
    read_gguf_u32(meta, "qwen3_tts.talker.num_key_value_heads", cfg.talker_num_kv_heads);
    read_gguf_u32(meta, "qwen3_tts.talker.head_dim", cfg.talker_head_dim);
    read_gguf_u32(meta, "qwen3_tts.talker.vocab_size", cfg.talker_vocab_size);
    read_gguf_u32(meta, "qwen3_tts.talker.max_position_embeddings", cfg.talker_max_pos);
    read_gguf_f32(meta, "qwen3_tts.talker.rms_norm_eps", cfg.talker_rms_norm_eps);
    read_gguf_f32(meta, "qwen3_tts.talker.rope_theta", cfg.talker_rope_theta);
    read_gguf_u32(meta, "qwen3_tts.talker.text_hidden_size", cfg.text_hidden_size);
    read_gguf_u32(meta, "qwen3_tts.talker.text_vocab_size", cfg.text_vocab_size);
    read_gguf_u32(meta, "qwen3_tts.talker.num_code_groups", cfg.num_code_groups);

    read_gguf_u32(meta, "qwen3_tts.cp.hidden_size", cfg.cp_hidden_size);
    read_gguf_u32(meta, "qwen3_tts.cp.intermediate_size", cfg.cp_intermediate_size);
    read_gguf_u32(meta, "qwen3_tts.cp.num_hidden_layers", cfg.cp_num_layers);
    read_gguf_u32(meta, "qwen3_tts.cp.num_attention_heads", cfg.cp_num_heads);
    read_gguf_u32(meta, "qwen3_tts.cp.num_key_value_heads", cfg.cp_num_kv_heads);
    read_gguf_u32(meta, "qwen3_tts.cp.head_dim", cfg.cp_head_dim);
    read_gguf_u32(meta, "qwen3_tts.cp.vocab_size", cfg.cp_vocab_size);
    read_gguf_u32(meta, "qwen3_tts.cp.max_position_embeddings", cfg.cp_max_pos);
    read_gguf_f32(meta, "qwen3_tts.cp.rms_norm_eps", cfg.cp_rms_norm_eps);
    read_gguf_f32(meta, "qwen3_tts.cp.rope_theta", cfg.cp_rope_theta);

    int tmp = 0;
    if (read_gguf_u32(meta, "qwen3_tts.tts_pad_token_id", tmp)) cfg.tts_pad_token_id = tmp;
    if (read_gguf_u32(meta, "qwen3_tts.tts_bos_token_id", tmp)) cfg.tts_bos_token_id = tmp;
    if (read_gguf_u32(meta, "qwen3_tts.tts_eos_token_id", tmp)) cfg.tts_eos_token_id = tmp;
    if (read_gguf_u32(meta, "qwen3_tts.codec_pad_id", tmp)) cfg.codec_pad_id = tmp;
    if (read_gguf_u32(meta, "qwen3_tts.codec_bos_id", tmp)) cfg.codec_bos_id = tmp;
    if (read_gguf_u32(meta, "qwen3_tts.codec_eos_token_id", tmp)) cfg.codec_eos_token_id = tmp;
    if (read_gguf_u32(meta, "qwen3_tts.codec_think_id", tmp)) cfg.codec_think_id = tmp;
    if (read_gguf_u32(meta, "qwen3_tts.codec_nothink_id", tmp)) cfg.codec_nothink_id = tmp;
    if (read_gguf_u32(meta, "qwen3_tts.codec_think_bos_id", tmp)) cfg.codec_think_bos_id = tmp;
    if (read_gguf_u32(meta, "qwen3_tts.codec_think_eos_id", tmp)) cfg.codec_think_eos_id = tmp;

    std::vector<std::string> lang_names, spk_names, spk_dialects;
    std::vector<int32_t> lang_ids, spk_ids;
    read_gguf_str_array(meta, "qwen3_tts.language_names", lang_names);
    read_gguf_i32_array(meta, "qwen3_tts.language_ids", lang_ids);
    for (size_t i = 0; i < std::min(lang_names.size(), lang_ids.size()); ++i) {
        cfg.language_ids[to_lower_ascii(lang_names[i])] = lang_ids[i];
    }
    read_gguf_str_array(meta, "qwen3_tts.speaker_names", spk_names);
    read_gguf_i32_array(meta, "qwen3_tts.speaker_ids", spk_ids);
    read_gguf_str_array(meta, "qwen3_tts.speaker_dialects", spk_dialects);
    for (size_t i = 0; i < std::min(spk_names.size(), spk_ids.size()); ++i) {
        const std::string key = to_lower_ascii(spk_names[i]);
        cfg.speaker_ids[key] = spk_ids[i];
        if (i < spk_dialects.size() && !spk_dialects[i].empty()) {
            cfg.speaker_dialects[key] = to_lower_ascii(spk_dialects[i]);
        }
    }

    configure(cfg);

    bool used_offload = false;
    if (auto te_idx = source->find("talker.model.text_embedding.weight")) {
        const nn::io::TensorInfo& te_info = source->info(*te_idx);
        if (te_info.storage_shape.size() == 2 && te_info.storage_shape[0] > 0 && te_info.storage_shape[1] > 0) {
            const int64_t te_dim = te_info.storage_shape[0];
            const int64_t te_vocab = te_info.storage_shape[1];
            const size_t rb = ggml_row_size(te_info.storage_type, te_dim);
            const bool decodable =
                (te_info.storage_type == GGML_TYPE_F32) ||
                (te_info.storage_type == GGML_TYPE_F16) ||
                (te_info.storage_type == GGML_TYPE_BF16) ||
                (ggml_get_type_traits(te_info.storage_type)->to_float != nullptr);
            if (decodable && rb > 0 && rb * static_cast<size_t>(te_vocab) == te_info.bytes) {
                FilteredSource filtered(*source, *te_idx);
                nn::io::LoadResult loaded = nn::io::load_into(*this, filtered, target_backend);
                if (!loaded) {
                    std::cerr << "[Qwen3TTS Talker] Load failed: " << loaded.error << "\n";
                    return false;
                }
                auto store = std::make_unique<TextEmbeddingStore>();
                store->data.resize(te_info.bytes);
                constexpr size_t kChunk = 16 * 1024 * 1024;
                for (size_t offset = 0; offset < te_info.bytes;) {
                    const size_t nbytes = std::min(kChunk, te_info.bytes - offset);
                    if (!source->read(*te_idx, offset, store->data.data() + offset, nbytes)) {
                        std::cerr << "[Qwen3TTS Talker] Failed to read text_embedding.weight into host memory.\n";
                        return false;
                    }
                    offset += nbytes;
                }
                store->storage_type = te_info.storage_type;
                store->dim = te_dim;
                store->vocab = te_vocab;
                store->row_bytes = rb;
                text_emb_store_ = std::move(store);
                used_offload = true;
            }
        }
    }
    if (!used_offload) {
        nn::io::LoadResult loaded = nn::io::load_into(*this, *source, target_backend);
        if (!loaded) {
            std::cerr << "[Qwen3TTS Talker] Load failed: " << loaded.error << "\n";
            return false;
        }
    }
    this->to(target_backend);
    return true;
}

bool Qwen3TTSTalkerModel::lookup_text_embeddings_f32(
    const std::vector<int32_t>& ids,
    std::vector<float>& out
) const {
    if (!text_emb_store_ || text_emb_store_->data.empty() || ids.empty()) return false;
    const int64_t dim = text_emb_store_->dim;
    const int64_t vocab = text_emb_store_->vocab;
    const size_t rb = text_emb_store_->row_bytes;
    if (static_cast<size_t>(vocab) * rb > text_emb_store_->data.size()) return false;
    out.resize(ids.size() * static_cast<size_t>(dim));

    for (size_t i = 0; i < ids.size(); ++i) {
        const int64_t id = std::clamp<int64_t>(ids[i], 0, vocab - 1);
        const uint8_t* raw = text_emb_store_->data.data() + static_cast<size_t>(id) * rb;
        float* dst = out.data() + i * static_cast<size_t>(dim);
        if (text_emb_store_->storage_type == GGML_TYPE_F32) {
            std::memcpy(dst, raw, rb);
        } else if (text_emb_store_->storage_type == GGML_TYPE_F16) {
            const auto* src = reinterpret_cast<const ggml_fp16_t*>(raw);
            for (int64_t j = 0; j < dim; ++j) dst[j] = ggml_fp16_to_fp32(src[j]);
        } else if (text_emb_store_->storage_type == GGML_TYPE_BF16) {
            const auto* src = reinterpret_cast<const ggml_bf16_t*>(raw);
            for (int64_t j = 0; j < dim; ++j) dst[j] = ggml_bf16_to_fp32(src[j]);
        } else {
            const auto* traits = ggml_get_type_traits(text_emb_store_->storage_type);
            if (!traits || !traits->to_float) return false;
            traits->to_float(raw, dst, dim);
        }
    }
    return true;
}

bool Qwen3TTSTalkerModel::extract_speaker_embedding(
    const float* audio_24k,
    size_t sample_count,
    ggml_backend_t target_backend,
    nn::Workspace* workspace,
    std::vector<float>& out_embedding
) {
    if (!speaker_encoder) {
        std::cerr << "[Qwen3TTS Talker] This checkpoint has no speaker_encoder ("
                  << config.tts_model_type << ").\n";
        return false;
    }
    return speaker_encoder->extract_embedding(
        audio_24k, sample_count, target_backend ? target_backend : backend, workspace, out_embedding);
}

std::vector<int32_t> Qwen3TTSTalkerModel::generate(
    const Qwen3TTSTalkerPrompt& prompt,
    const Qwen3TTSSamplingParams& sampling,
    ggml_backend_t target_backend,
    std::mt19937_64& rng,
    nn::Workspace* workspace,
    const std::function<void(const int32_t*, int)>& on_frame
) {
    ggml_backend_t b = target_backend ? target_backend : backend;
    if (!b || prompt.target_text_body.empty()) return {};

    const int D = config.talker_hidden_size;
    const int G = config.num_code_groups;
    const nn::ComputePolicy compute_policy = nn::ComputePolicy::for_backend(b);

    std::string dump_dir = sampling.dump_dir;
    if (dump_dir.empty()) {
        if (const char* env = std::getenv("QWEN3_TTS_DUMP_DIR")) dump_dir = env;
    }
    bool greedy = sampling.greedy_override;
    if (const char* env_g = std::getenv("QWEN3_TTS_GREEDY")) {
        if (std::string(env_g) == "1" || std::string(env_g) == "true") greedy = true;
    }

    // Resolve language_id and optional speaker preset id
    std::string lang_lower = to_lower_ascii(prompt.language.empty() ? "auto" : prompt.language);
    int32_t language_id = -1;
    if (lang_lower != "auto") {
        const auto it = config.language_ids.find(lang_lower);
        if (it == config.language_ids.end()) {
            std::cerr << "[Qwen3TTS Talker] Unsupported language: '" << prompt.language << "'\n";
            return {};
        }
        language_id = it->second;
    }

    int32_t preset_spk_id = -1;
    bool use_speaker_vec = !prompt.speaker_embedding.empty();
    if (!use_speaker_vec && !prompt.speaker.empty()) {
        const std::string spk_lower = to_lower_ascii(prompt.speaker);
        const auto it = config.speaker_ids.find(spk_lower);
        if (it == config.speaker_ids.end()) {
            std::cerr << "[Qwen3TTS Talker] Unsupported speaker preset: '" << prompt.speaker << "'\n";
            return {};
        }
        preset_spk_id = it->second;
        if (lang_lower == "chinese" || lang_lower == "auto") {
            const auto dit = config.speaker_dialects.find(spk_lower);
            if (dit != config.speaker_dialects.end()) {
                const auto l_it = config.language_ids.find(dit->second);
                if (l_it != config.language_ids.end()) language_id = l_it->second;
            }
        }
    }

    const bool icl_mode = (!prompt.x_vector_only && prompt.ref_code_frames > 0 &&
                           static_cast<int>(prompt.ref_codes.size()) >= prompt.ref_code_frames * G);

    // Compute exact prompt + trailing lengths matching modeling_qwen3_tts.py
    std::vector<int32_t> codec_prefill_ids;
    if (language_id < 0) {
        codec_prefill_ids = {config.codec_nothink_id, config.codec_think_bos_id, config.codec_think_eos_id};
    } else {
        codec_prefill_ids = {config.codec_think_id, config.codec_think_bos_id, language_id, config.codec_think_eos_id};
    }
    const int n_spk_tokens = (use_speaker_vec || preset_spk_id >= 0) ? 1 : 0;
    const int L_c = static_cast<int>(codec_prefill_ids.size()) + n_spk_tokens + 2; // + [codec_pad, codec_bos]
    const int L_instruct = static_cast<int>(prompt.instruct_ids.size());
    const int L_role = static_cast<int>(prompt.role_prefix_ids.size()); // 3
    int L_tail_prefill = 0;
    int trailing_len = 0;
    if (icl_mode) {
        const int L_t = static_cast<int>(prompt.ref_text_body.size() + prompt.target_text_body.size()) + 1;
        const int L_codec = prompt.ref_code_frames + 1;
        if (prompt.non_streaming_mode) {
            L_tail_prefill = L_t + L_codec;
            trailing_len = 0;
        } else {
            L_tail_prefill = L_codec;
            trailing_len = (L_t > L_codec) ? (L_t - L_codec) : 0;
        }
    } else {
        if (prompt.non_streaming_mode) {
            L_tail_prefill = static_cast<int>(prompt.target_text_body.size()) + 2;
            trailing_len = 0;
        } else {
            L_tail_prefill = 1;
            trailing_len = static_cast<int>(prompt.target_text_body.size()); // rest[1:] + eos
        }
    }
    const int prefill_len = L_instruct + L_role + (L_c - 1) + L_tail_prefill;
    const int needed_cap = prefill_len + sampling.max_new_tokens + 8;
    const int needed_trailing = trailing_len + 1;

    if (!scratch_ || scratch_->backend != b || scratch_->talker_capacity < needed_cap ||
        scratch_->max_trailing < needed_trailing) {
        scratch_ = std::make_unique<DecodeScratch>();
        if (!scratch_->init(*this, b, workspace, needed_cap, needed_trailing)) {
            std::cerr << "[Qwen3TTS Talker] Failed to initialize decode scratch/KV cache.\n";
            scratch_.reset();
            return {};
        }
    }

    // ------------------------------------------------------------------------
    // Stage 1: Build prompt embeddings + trailing table + prefill graph on GPU
    // ------------------------------------------------------------------------
    nn::Context prefill_ctx(16 * 1024 * 1024);
    prefill_ctx.set_compute_policy(compute_policy);
    ggml_context* pctx = prefill_ctx.native_handle();

    auto embed_text_proj = [&](const std::string& name, const std::vector<int32_t>& ids) -> ggml_tensor* {
        ggml_tensor* e = nullptr;
        if (text_emb_store_) {
            std::vector<float> emb_f32;
            if (lookup_text_embeddings_f32(ids, emb_f32)) {
                e = prefill_ctx.constant<float>(
                    name + ".emb",
                    {text_emb_store_->dim, static_cast<int64_t>(ids.size())},
                    nn::data::copy(emb_f32.data(), emb_f32.size()));
            }
        }
        if (!e && talker->model.text_embedding.weight.is_bound()) {
            ggml_tensor* t_ids = prefill_ctx.constant<int32_t>(
                name + ".ids", {static_cast<int64_t>(ids.size())}, nn::data::copy(ids.data(), ids.size()));
            e = ggml_get_rows(pctx, talker->model.text_embedding.weight.tensor(), t_ids);
        }
        return talker->text_projection.forward(prefill_ctx, e);
    };

    const int32_t special_ids[3] = {config.tts_bos_token_id, config.tts_eos_token_id, config.tts_pad_token_id};
    ggml_tensor* special_embs = embed_text_proj(
        "tts_special", std::vector<int32_t>(special_ids, special_ids + 3));
    ggml_tensor* tts_bos_emb = ggml_view_2d(pctx, special_embs, D, 1, special_embs->nb[1], 0);
    ggml_tensor* tts_eos_emb = ggml_view_2d(pctx, special_embs, D, 1, special_embs->nb[1], special_embs->nb[1]);
    ggml_tensor* tts_pad_emb = ggml_view_2d(pctx, special_embs, D, 1, special_embs->nb[1], 2 * special_embs->nb[1]);

    ggml_tensor* role_emb = embed_text_proj("role_prefix", prompt.role_prefix_ids);

    // Codec prefill: [think/nothink, think_bos, (lang), think_eos] + [speaker?] + [codec_pad, codec_bos]
    ggml_tensor* c_pref_ids = prefill_ctx.constant<int32_t>(
        "codec_prefill_0", {static_cast<int64_t>(codec_prefill_ids.size())},
        nn::data::copy(codec_prefill_ids.data(), codec_prefill_ids.size()));
    ggml_tensor* codec_in_emb = talker->model.codec_embedding.forward(prefill_ctx, c_pref_ids);

    if (use_speaker_vec) {
        ggml_tensor* spk_t = prefill_ctx.constant<float>(
            "speaker_emb", {D, 1}, nn::data::copy(prompt.speaker_embedding.data(), static_cast<size_t>(D)));
        codec_in_emb = ggml_concat(pctx, codec_in_emb, spk_t, 1);
    } else if (preset_spk_id >= 0) {
        ggml_tensor* spk_id_t = prefill_ctx.constant<int32_t>(
            "speaker_id", {1}, nn::data::copy(&preset_spk_id, 1));
        ggml_tensor* spk_t = talker->model.codec_embedding.forward(prefill_ctx, spk_id_t);
        codec_in_emb = ggml_concat(pctx, codec_in_emb, spk_t, 1);
    }

    const int32_t pad_bos[2] = {config.codec_pad_id, config.codec_bos_id};
    ggml_tensor* pad_bos_ids = prefill_ctx.constant<int32_t>("codec_pad_bos", {2}, nn::data::copy(pad_bos, 2));
    ggml_tensor* pad_bos_emb = talker->model.codec_embedding.forward(prefill_ctx, pad_bos_ids);
    codec_in_emb = ggml_concat(pctx, codec_in_emb, pad_bos_emb, 1); // [D, L_c]

    // Combine (tts_pad*(L_c-2) + tts_bos) with codec_in_emb[:, :-1]
    ggml_tensor* pad_shape = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, D, L_c - 2);
    ggml_tensor* tts_pads = ggml_repeat(pctx, tts_pad_emb, pad_shape);
    ggml_tensor* tts_prefill = ggml_concat(pctx, tts_pads, tts_bos_emb, 1);
    ggml_tensor* codec_prefix_slice = ggml_cont(
        pctx, ggml_view_2d(pctx, codec_in_emb, D, L_c - 1, codec_in_emb->nb[1], 0));
    ggml_tensor* combined_prefix = ggml_add(pctx, tts_prefill, codec_prefix_slice);

    ggml_tensor* prompt_embed = ggml_concat(pctx, role_emb, combined_prefix, 1);
    if (L_instruct > 0) {
        ggml_tensor* inst_emb = embed_text_proj("instruct", prompt.instruct_ids);
        prompt_embed = ggml_concat(pctx, inst_emb, prompt_embed, 1);
    }

    ggml_tensor* trailing_table = nullptr;
    ggml_tensor* codec_pad_emb = ggml_cont(
        pctx, ggml_view_2d(pctx, codec_in_emb, D, 1, codec_in_emb->nb[1], static_cast<size_t>(L_c - 2) * codec_in_emb->nb[1]));
    ggml_tensor* codec_bos_emb = ggml_cont(
        pctx, ggml_view_2d(pctx, codec_in_emb, D, 1, codec_in_emb->nb[1], static_cast<size_t>(L_c - 1) * codec_in_emb->nb[1]));

    if (icl_mode) {
        std::vector<int32_t> combined_txt = prompt.ref_text_body;
        combined_txt.insert(combined_txt.end(), prompt.target_text_body.begin(), prompt.target_text_body.end());
        ggml_tensor* txt_emb = embed_text_proj("icl_text", combined_txt);
        ggml_tensor* text_part = ggml_concat(pctx, txt_emb, tts_eos_emb, 1); // [D, L_t]
        const int L_t = static_cast<int>(combined_txt.size()) + 1;
        const int T_ref = prompt.ref_code_frames;
        const int L_codec = T_ref + 1;

        std::vector<int32_t> col_ids(static_cast<size_t>(T_ref));
        for (int t = 0; t < T_ref; ++t) col_ids[t] = prompt.ref_codes[t * G + 0];
        ggml_tensor* c0_t = prefill_ctx.constant<int32_t>(
            "icl_ref_c0", {T_ref}, nn::data::copy(col_ids.data(), T_ref));
        ggml_tensor* ref_sum = talker->model.codec_embedding.forward(prefill_ctx, c0_t);
        for (int g = 1; g < G; ++g) {
            for (int t = 0; t < T_ref; ++t) col_ids[t] = prompt.ref_codes[t * G + g];
            ggml_tensor* cg_t = prefill_ctx.constant<int32_t>(
                "icl_ref_c" + std::to_string(g), {T_ref}, nn::data::copy(col_ids.data(), T_ref));
            ggml_tensor* g_emb = talker->code_predictor.model.codec_embedding[static_cast<size_t>(g - 1)]
                .forward(prefill_ctx, cg_t);
            ref_sum = ggml_add(pctx, ref_sum, g_emb);
        }
        ggml_tensor* codec_part = ggml_concat(pctx, codec_bos_emb, ref_sum, 1); // [D, L_codec]

        if (prompt.non_streaming_mode) {
            ggml_tensor* cpad_rep = ggml_repeat(pctx, codec_pad_emb, ggml_new_tensor_2d(pctx, GGML_TYPE_F32, D, L_t));
            ggml_tensor* txt_with_cpad = ggml_add(pctx, text_part, cpad_rep);
            ggml_tensor* tpad_rep = ggml_repeat(pctx, tts_pad_emb, ggml_new_tensor_2d(pctx, GGML_TYPE_F32, D, L_codec));
            ggml_tensor* codec_with_tpad = ggml_add(pctx, codec_part, tpad_rep);
            ggml_tensor* icl_block = ggml_concat(pctx, txt_with_cpad, codec_with_tpad, 1);
            prompt_embed = ggml_concat(pctx, prompt_embed, icl_block, 1);
            trailing_table = ggml_cont(pctx, tts_pad_emb);
        } else if (L_t > L_codec) {
            ggml_tensor* text_head = ggml_cont(
                pctx, ggml_view_2d(pctx, text_part, D, L_codec, text_part->nb[1], 0));
            ggml_tensor* icl_block = ggml_add(pctx, text_head, codec_part);
            prompt_embed = ggml_concat(pctx, prompt_embed, icl_block, 1);
            ggml_tensor* text_tail = ggml_cont(
                pctx, ggml_view_2d(
                    pctx, text_part, D, L_t - L_codec, text_part->nb[1],
                    static_cast<size_t>(L_codec) * text_part->nb[1]));
            trailing_table = ggml_concat(pctx, text_tail, tts_pad_emb, 1);
        } else {
            ggml_tensor* text_padded = text_part;
            if (L_codec > L_t) {
                ggml_tensor* rep_shape = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, D, L_codec - L_t);
                ggml_tensor* rep_pad = ggml_repeat(pctx, tts_pad_emb, rep_shape);
                text_padded = ggml_concat(pctx, text_part, rep_pad, 1);
            }
            ggml_tensor* icl_block = ggml_add(pctx, text_padded, codec_part);
            prompt_embed = ggml_concat(pctx, prompt_embed, icl_block, 1);
            trailing_table = ggml_cont(pctx, tts_pad_emb);
        }
    } else {
        ggml_tensor* tgt_emb = embed_text_proj("target_text", prompt.target_text_body);
        if (prompt.non_streaming_mode) {
            const int L_t = static_cast<int>(prompt.target_text_body.size()) + 1;
            ggml_tensor* text_with_eos = ggml_concat(pctx, tgt_emb, tts_eos_emb, 1);
            ggml_tensor* cpad_rep = ggml_repeat(pctx, codec_pad_emb, ggml_new_tensor_2d(pctx, GGML_TYPE_F32, D, L_t));
            ggml_tensor* txt_block = ggml_add(pctx, text_with_eos, cpad_rep);
            ggml_tensor* bos_block = ggml_add(pctx, tts_pad_emb, codec_bos_emb);
            prompt_embed = ggml_concat(pctx, prompt_embed, txt_block, 1);
            prompt_embed = ggml_concat(pctx, prompt_embed, bos_block, 1);
            trailing_table = ggml_cont(pctx, tts_pad_emb);
        } else {
            ggml_tensor* first_tok = ggml_cont(pctx, ggml_view_2d(pctx, tgt_emb, D, 1, tgt_emb->nb[1], 0));
            ggml_tensor* first_combined = ggml_add(pctx, first_tok, codec_bos_emb);
            prompt_embed = ggml_concat(pctx, prompt_embed, first_combined, 1);

            if (prompt.target_text_body.size() > 1) {
                const int rest = static_cast<int>(prompt.target_text_body.size()) - 1;
                ggml_tensor* rest_toks = ggml_cont(
                    pctx, ggml_view_2d(pctx, tgt_emb, D, rest, tgt_emb->nb[1], tgt_emb->nb[1]));
                trailing_table = ggml_concat(pctx, rest_toks, tts_eos_emb, 1);
                trailing_table = ggml_concat(pctx, trailing_table, tts_pad_emb, 1);
            } else {
                trailing_table = ggml_concat(pctx, tts_eos_emb, tts_pad_emb, 1);
            }
        }
    }

    // Upload trailing_table into persistent scratch_->dev_trailing before decode loop
    ggml_tensor* dev_trailing = scratch_->dev_trailing;

    // Talker prefill over prompt_embed
    std::vector<int32_t> prefill_pos(static_cast<size_t>(prefill_len));
    std::iota(prefill_pos.begin(), prefill_pos.end(), 0);
    ggml_tensor* pos_t = prefill_ctx.constant<int32_t>(
        "prefill.pos", {prefill_len}, nn::data::copy(prefill_pos.data(), prefill_len));
    const auto causal_mask = build_causal_sliding_mask(prefill_len, config.talker_num_heads, -1);
    ggml_tensor* mask_t = prefill_ctx.constant<float>(
        "prefill.mask", {prefill_len, prefill_len, config.talker_num_heads},
        nn::data::copy(causal_mask.data(), causal_mask.size()));

    ggml_tensor* h = prompt_embed;
    for (int l = 0; l < config.talker_num_layers; ++l) {
        h = talker->model.layers[static_cast<size_t>(l)].forward_prefill(
            prefill_ctx, h, *scratch_->talker_kv, l, pos_t, mask_t, b);
    }
    h = talker->model.norm.forward(prefill_ctx, h);
    ggml_tensor* prefill_last_hidden = ggml_cont(
        pctx, ggml_view_2d(pctx, h, D, 1, h->nb[1], static_cast<size_t>(prefill_len - 1) * h->nb[1]));
    ggml_tensor* prefill_logits = talker->codec_head.forward(prefill_ctx, prefill_last_hidden);
    ggml_tensor* prefill_out_pack = ggml_concat(pctx, prefill_logits, prefill_last_hidden, 0);

    ggml_cgraph* prefill_graph = prefill_ctx.build({prompt_embed, trailing_table, prefill_out_pack});

    {
        nn::Executor prefill_exec(b, workspace, compute_policy);
        prefill_exec.prepare(prefill_ctx, prefill_graph);
        prefill_ctx.materialize();
        prefill_exec.compute(prefill_ctx, prefill_graph);
        prefill_exec.synchronize();
    }

    // Copy computed trailing_table & optional debug prompt_embeds to host/device
    std::vector<float> tmp_trail(static_cast<size_t>(D) * (trailing_len + 1));
    ggml_backend_tensor_get(trailing_table, tmp_trail.data(), 0, tmp_trail.size() * sizeof(float));
    ggml_backend_tensor_set(dev_trailing, tmp_trail.data(), 0, tmp_trail.size() * sizeof(float));

    if (!dump_dir.empty()) {
        std::vector<float> p_host(static_cast<size_t>(D) * prefill_len);
        ggml_backend_tensor_get(prompt_embed, p_host.data(), 0, p_host.size() * sizeof(float));
        dump_float_bin(dump_dir, "prompt_embeds.bin", p_host.data(), p_host.size());
    }

    const size_t talker_out_floats = static_cast<size_t>(config.talker_vocab_size + D);
    float* talker_out_ptr = scratch_->talker_out_host
        ? scratch_->talker_out_host
        : scratch_->fallback_talker_out.data();

    auto read_talker_out = [&](ggml_tensor* t_pack) {
        if (scratch_->is_cpu) {
            ggml_backend_tensor_get(t_pack, talker_out_ptr, 0, talker_out_floats * sizeof(float));
        } else {
            ggml_backend_tensor_get_async(b, t_pack, talker_out_ptr, 0, talker_out_floats * sizeof(float));
            ggml_backend_synchronize(b);
        }
    };
    read_talker_out(prefill_out_pack);

    if (!dump_dir.empty()) {
        dump_float_bin(dump_dir, "prefill_logits.bin", talker_out_ptr, static_cast<size_t>(config.talker_vocab_size));
    }

    // ------------------------------------------------------------------------
    // Stage 2: Reuse persistent single-token Talker decode graph (CUDA Graph!)
    // ------------------------------------------------------------------------
    ggml_tensor* t_ctrl = scratch_->talker_ctrl;
    ggml_cgraph* decode_graph = scratch_->talker_decode.graph;
    ggml_tensor* decode_out_pack = scratch_->talker_decode.out_pack;

    // Helper: run 15-step CodePredictor for one frame given (c0, past_hidden)
    std::vector<int32_t> c0_history;
    std::vector<int32_t> generated_frames;
    std::vector<float> step_logits(static_cast<size_t>(config.talker_vocab_size));
    std::vector<float> cp_logits(static_cast<size_t>(config.cp_vocab_size));
    std::vector<float> dump_step0_cp;

    int32_t* t_ctrl_host = scratch_->talker_ctrl_host;
    int32_t fallback_t_ctrl[20] = {};
    if (!t_ctrl_host) t_ctrl_host = fallback_t_ctrl;

    int32_t* c_ctrl_host = scratch_->cp_ctrl_host;
    int32_t fallback_c_ctrl[4] = {};
    if (!c_ctrl_host) c_ctrl_host = fallback_c_ctrl;

    float* cp_hid_host = scratch_->cp_past_hidden_host;
    float* cp_log_host = scratch_->cp_logits_host
        ? scratch_->cp_logits_host
        : scratch_->fallback_cp_logits.data();

    ggml_ops_ext::ops_backend_lane_guard lane_guard(b);

    for (int step = 0; step < sampling.max_new_tokens; ++step) {
        std::memcpy(
            step_logits.data(),
            talker_out_ptr,
            static_cast<size_t>(config.talker_vocab_size) * sizeof(float));
        const float* past_hidden_ptr = talker_out_ptr + config.talker_vocab_size;

        // Suppress invalid upper codec tokens [vocab-1024 .. vocab-1] except codec_eos_token_id
        const int sup_start = config.talker_vocab_size - 1024;
        for (int idx = sup_start; idx < config.talker_vocab_size; ++idx) {
            if (idx != config.codec_eos_token_id) {
                step_logits[static_cast<size_t>(idx)] = -std::numeric_limits<float>::infinity();
            }
        }
        if (step < sampling.min_new_tokens) {
            step_logits[static_cast<size_t>(config.codec_eos_token_id)] = -std::numeric_limits<float>::infinity();
        }

        const int32_t c0 = sample_logits_vec(
            step_logits, &c0_history, sampling.repetition_penalty,
            sampling.temperature, sampling.top_k, sampling.top_p,
            sampling.do_sample, greedy, rng);

        if (c0 == config.codec_eos_token_id) {
            break;
        }
        c0_history.push_back(c0);

        // Run CodePredictor for codebooks 1..15
        if (cp_hid_host) {
            std::memcpy(cp_hid_host, past_hidden_ptr, static_cast<size_t>(D) * sizeof(float));
            if (scratch_->is_cpu) {
                ggml_backend_tensor_set(scratch_->cp_past_hidden, cp_hid_host, 0, static_cast<size_t>(D) * sizeof(float));
            } else {
                ggml_backend_tensor_set_async(b, scratch_->cp_past_hidden, cp_hid_host, 0, static_cast<size_t>(D) * sizeof(float));
            }
        } else {
            ggml_backend_tensor_set(scratch_->cp_past_hidden, past_hidden_ptr, 0, static_cast<size_t>(D) * sizeof(float));
        }

        int32_t frame[16] = {};
        frame[0] = c0;

        // CP step 0 (prefill)
        c_ctrl_host[0] = c0;
        c_ctrl_host[1] = 0;
        c_ctrl_host[2] = 2;
        if (scratch_->is_cpu) {
            ggml_backend_tensor_set(scratch_->cp_ctrl, c_ctrl_host, 0, 4 * sizeof(int32_t));
            ggml_backend_graph_compute(b, scratch_->cp_graphs[0].graph);
            ggml_backend_tensor_get(
                scratch_->cp_graphs[0].logits, cp_log_host, 0, static_cast<size_t>(config.cp_vocab_size) * sizeof(float));
        } else {
            ggml_backend_tensor_set_async(b, scratch_->cp_ctrl, c_ctrl_host, 0, 4 * sizeof(int32_t));
            ggml_backend_graph_compute_async(b, scratch_->cp_graphs[0].graph);
            ggml_backend_tensor_get_async(
                b, scratch_->cp_graphs[0].logits, cp_log_host, 0, static_cast<size_t>(config.cp_vocab_size) * sizeof(float));
            ggml_backend_synchronize(b);
        }
        std::memcpy(cp_logits.data(), cp_log_host, static_cast<size_t>(config.cp_vocab_size) * sizeof(float));
        if (!dump_dir.empty() && step == 0) {
            dump_step0_cp.insert(dump_step0_cp.end(), cp_logits.begin(), cp_logits.end());
        }
        frame[1] = sample_logits_vec(
            cp_logits, nullptr, 1.0f,
            sampling.subtalker_temperature, sampling.subtalker_top_k, sampling.subtalker_top_p,
            sampling.subtalker_do_sample, greedy, rng);

        // CP steps 1..14
        for (int g = 1; g < G - 1; ++g) {
            c_ctrl_host[0] = frame[g];
            c_ctrl_host[1] = g + 1;
            c_ctrl_host[2] = g + 2;
            auto& cg = scratch_->cp_graphs[static_cast<size_t>(g)];
            if (scratch_->is_cpu) {
                ggml_backend_tensor_set(scratch_->cp_ctrl, c_ctrl_host, 0, 4 * sizeof(int32_t));
                ggml_backend_graph_compute(b, cg.graph);
                ggml_backend_tensor_get(
                    cg.logits, cp_log_host, 0, static_cast<size_t>(config.cp_vocab_size) * sizeof(float));
            } else {
                ggml_backend_tensor_set_async(b, scratch_->cp_ctrl, c_ctrl_host, 0, 4 * sizeof(int32_t));
                ggml_backend_graph_compute_async(b, cg.graph);
                ggml_backend_tensor_get_async(
                    b, cg.logits, cp_log_host, 0, static_cast<size_t>(config.cp_vocab_size) * sizeof(float));
                ggml_backend_synchronize(b);
            }
            std::memcpy(cp_logits.data(), cp_log_host, static_cast<size_t>(config.cp_vocab_size) * sizeof(float));
            if (!dump_dir.empty() && step == 0) {
                dump_step0_cp.insert(dump_step0_cp.end(), cp_logits.begin(), cp_logits.end());
            }
            frame[g + 1] = sample_logits_vec(
                cp_logits, nullptr, 1.0f,
                sampling.subtalker_temperature, sampling.subtalker_top_k, sampling.subtalker_top_p,
                sampling.subtalker_do_sample, greedy, rng);
        }

        generated_frames.insert(generated_frames.end(), frame, frame + G);
        if (on_frame) on_frame(frame, step);

        if (step + 1 >= sampling.max_new_tokens) break;
        const int next_pos = prefill_len + step;
        if (next_pos >= scratch_->talker_capacity) break;

        for (int g = 0; g < G; ++g) t_ctrl_host[g] = frame[g];
        t_ctrl_host[16] = next_pos;
        t_ctrl_host[17] = next_pos + 1;
        t_ctrl_host[18] = std::min(step, trailing_len);
        t_ctrl_host[19] = 0;

        if (scratch_->is_cpu) {
            ggml_backend_tensor_set(t_ctrl, t_ctrl_host, 0, 20 * sizeof(int32_t));
            if (ggml_backend_graph_compute(b, decode_graph) != GGML_STATUS_SUCCESS) {
                std::cerr << "[Qwen3TTS Talker] Decode graph failed.\n";
                break;
            }
        } else {
            ggml_backend_tensor_set_async(b, t_ctrl, t_ctrl_host, 0, 20 * sizeof(int32_t));
            if (ggml_backend_graph_compute_async(b, decode_graph) != GGML_STATUS_SUCCESS) {
                std::cerr << "[Qwen3TTS Talker] Async decode graph failed.\n";
                break;
            }
        }
        read_talker_out(decode_out_pack);
    }

    if (!dump_dir.empty()) {
        dump_float_bin(dump_dir, "step0_cp_logits.bin", dump_step0_cp.data(), dump_step0_cp.size());
        dump_i32_bin(dump_dir, "generated_codes.bin", generated_frames.data(), generated_frames.size());
    }

    return generated_frames;
}

} // namespace qwen3_tts
