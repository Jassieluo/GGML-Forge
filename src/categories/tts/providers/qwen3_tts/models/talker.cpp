#include "shared/sampling.h"
#include "models/talker.h"

#include "gguf.h"
#include "io/fs.h"
#include "io/gguf.h"
#include "io/gguf_metadata.h"
#include "io/load.h"
#include "ops/ops.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/policy.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <unordered_map>

namespace qwen3_tts {
namespace {

class FilteredSource final : public io::Source {
public:
    FilteredSource(io::Source& inner, size_t excluded_index)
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
    const io::TensorInfo& info(size_t index) const override {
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
    io::Source& inner_;
    size_t excluded_ = 0;
    std::vector<size_t> map_;
    std::unordered_map<std::string, size_t> by_name_;
};

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

void dump_float_bin(const std::string& dir, const std::string& name, const float* data, size_t count) {
    if (dir.empty() || !data || count == 0) return;
    std::filesystem::create_directories(io::utf8_to_path(dir));
    std::ofstream out(io::utf8_to_path(dir) / name, std::ios::binary);
    if (out) out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(float)));
}

void dump_i32_bin(const std::string& dir, const std::string& name, const int32_t* data, size_t count) {
    if (dir.empty() || !data || count == 0) return;
    std::filesystem::create_directories(io::utf8_to_path(dir));
    std::ofstream out(io::utf8_to_path(dir) / name, std::ios::binary);
    if (out) out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(int32_t)));
}

tensor::Tensor repeat_rows(tensor::Context& context, const tensor::Tensor& row, int64_t count) {
    if (count == 1) return row;
    ggml_context* ctx = context.native_handle();
    const int64_t cols = row.size(1);
    ggml_tensor* shape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, count);
    ggml_tensor* repeated = ggml_repeat(ctx, row.as_ggml_2d(), shape);
    return tensor::Tensor::from_ggml(context, repeated, {count, cols});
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
    if (history) {
        tts::shared::apply_repetition_penalty(logits.data(), vocab, *history, repetition_penalty, true);
    }

    if (greedy || !do_sample || temperature <= 0.0f || top_k == 1) {
        return tts::shared::argmax_finite(logits.data(), vocab);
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

    double keep_sum = 1.0;
    size_t keep = probs.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= static_cast<double>(top_p)) {
                keep = i + 1;
                keep_sum = cum;
                break;
            }
        }
    }

    const int32_t picked = tts::shared::sample_categorical(
        probs.data(), static_cast<int>(keep), keep_sum, rng);
    return candidates[static_cast<size_t>(picked)].second;
}

} // namespace

void Qwen3TTSCodePredictorInner::configure(const Qwen3TTSTalkerConfig& cfg) {
    codec_embedding.resize(static_cast<size_t>(std::max(0, cfg.num_code_groups - 1)));
    layers.resize(static_cast<size_t>(std::max(0, cfg.cp_num_layers)));
    for (size_t i = 0; i < layers.size(); ++i) {
        Qwen3DecoderLayer& layer = layers[i];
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
    lm_head.resize(static_cast<size_t>(std::max(0, cfg.num_code_groups - 1)));
    if (cfg.talker_hidden_size != cfg.cp_hidden_size) {
        if (!small_to_mtp_projection) {
            small_to_mtp_projection.emplace();
        }
    } else {
        small_to_mtp_projection.reset();
    }
}

void Qwen3TTSTalkerInner::configure(const Qwen3TTSTalkerConfig& cfg) {
    layers.resize(static_cast<size_t>(std::max(0, cfg.talker_num_layers)));
    for (size_t i = 0; i < layers.size(); ++i) {
        Qwen3DecoderLayer& layer = layers[i];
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

struct Qwen3TTSTalkerModel::DecodeScratch {
    ggml_backend_t backend = nullptr;
    int talker_capacity = 0;
    int talker_hidden = 0;
    int talker_vocab = 0;
    int cp_hidden = 0;
    int cp_vocab = 0;
    int num_code_groups = 16;
    int max_trailing = 0;

    std::unique_ptr<nn::KVCache> talker_kv;
    std::unique_ptr<nn::KVCache> cp_kv;

    // Persistent device buffer for trailing text embedding table indexed dynamically per step
    ggml_context* dev_ctx = nullptr;
    ggml_backend_buffer_t dev_buffer = nullptr;
    ggml_tensor* dev_trailing = nullptr; // GGML [talker_hidden, max_trailing]

    // Persistent Talker single-token decode graph (CUDA Graph across requests)
    struct TalkerDecodeGraph {
        runtime::Graph graph;
        tensor::Tensor ctrl;     // I32 [20]: c0..c15, pos, valid_len, trailing_idx
        tensor::Tensor out_pack; // F32 [1, talker_vocab + talker_hidden]
    } talker_decode;

    // Persistent CodePredictor step graphs (0: prefill 2 tokens -> lm_head[0], 1..14: decode 1 token -> lm_head[i])
    struct CPGraph {
        runtime::Graph graph;
        tensor::Tensor past_hidden; // F32 [1, talker_hidden] (used by step 0)
        tensor::Tensor ctrl;        // I32 [4]: token_id, pos, valid_len, reserved
        tensor::Tensor logits;      // F32 [1, cp_vocab]
    };
    std::vector<CPGraph> cp_graphs;

    ~DecodeScratch() {
        talker_decode.graph.reset();
        cp_graphs.clear();
        talker_kv.reset();
        cp_kv.reset();
        if (dev_buffer) ggml_backend_buffer_free(dev_buffer);
        if (dev_ctx) ggml_free(dev_ctx);
    }

    bool init(
        Qwen3TTSTalkerModel& owner,
        ggml_backend_t b,
        int needed_talker_cap,
        int needed_trailing
    ) {
        backend = b;
        talker_capacity = std::max(512, needed_talker_cap);
        max_trailing = std::max(512, needed_trailing);
        talker_hidden = owner.config.talker_hidden_size;
        talker_vocab = owner.config.talker_vocab_size;
        cp_hidden = owner.config.cp_hidden_size;
        cp_vocab = owner.config.cp_vocab_size;
        num_code_groups = owner.config.num_code_groups;

        talker_kv = std::make_unique<nn::KVCache>();
        cp_kv = std::make_unique<nn::KVCache>();
        nn::KVCacheConfig talker_kv_cfg;
        talker_kv_cfg.key_type = GGML_TYPE_Q8_0;
        talker_kv_cfg.value_type = GGML_TYPE_Q8_0;
        nn::KVCacheConfig cp_kv_cfg;
        cp_kv_cfg.key_type = GGML_TYPE_F16;
        cp_kv_cfg.value_type = GGML_TYPE_F16;

        if (!talker_kv->allocate(
                b, owner.config.talker_head_dim, talker_capacity,
                owner.config.talker_num_kv_heads, owner.config.talker_num_layers, talker_kv_cfg)) {
            return false;
        }
        constexpr int cp_kv_cap = 24;
        if (!cp_kv->allocate(
                b, owner.config.cp_head_dim, cp_kv_cap,
                owner.config.cp_num_kv_heads, owner.config.cp_num_layers, cp_kv_cfg)) {
            return false;
        }

        ggml_init_params d_init{ggml_tensor_overhead() * 8, nullptr, true};
        dev_ctx = ggml_init(d_init);
        if (!dev_ctx) return false;
        dev_trailing = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_F32, talker_hidden, max_trailing);
        dev_buffer = ggml_backend_alloc_ctx_tensors(dev_ctx, b);
        if (!dev_buffer) return false;

        return build_talker_decode_graph(owner) && build_cp_graphs(owner, cp_kv_cap);
    }

    bool build_talker_decode_graph(Qwen3TTSTalkerModel& owner) {
        const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(backend);
        tensor::Context ctx(backend, policy);

        talker_decode.ctrl = ctx.input<int32_t>("talker.ctrl", {20});
        const tensor::Tensor c0_view = talker_decode.ctrl.slice(0, 0, 1);
        const tensor::Tensor pos_view = talker_decode.ctrl.slice(0, 16, 17);
        const tensor::Tensor len_view = talker_decode.ctrl.slice(0, 17, 18);
        const tensor::Tensor tr_view = talker_decode.ctrl.slice(0, 18, 19);

        tensor::Tensor step_emb = owner.talker.model.codec_embedding.forward(ctx, c0_view);
        for (int g = 1; g < num_code_groups; ++g) {
            const tensor::Tensor cg_view = talker_decode.ctrl.slice(0, g, g + 1);
            const tensor::Tensor g_emb = owner.talker.code_predictor.model
                .codec_embedding[static_cast<size_t>(g - 1)]
                .forward(ctx, cg_view);
            step_emb = step_emb + g_emb;
        }

        ggml_tensor* trail_raw = ggml_get_rows(
            ctx.native_handle(), dev_trailing, tr_view.as_ggml_1d());
        const tensor::Tensor trail_emb = tensor::Tensor::from_ggml(
            ctx, trail_raw, {1, talker_hidden});
        step_emb = step_emb + trail_emb;

        tensor::Tensor dh = step_emb;
        for (int l = 0; l < owner.config.talker_num_layers; ++l) {
            dh = owner.talker.model.layers[static_cast<size_t>(l)].forward_decode(
                ctx, dh, *talker_kv, l, pos_view, len_view);
        }
        dh = owner.talker.model.norm.forward(ctx, dh);
        const tensor::Tensor decode_logits = owner.talker.codec_head.forward(ctx, dh);
        talker_decode.out_pack = tensor::Tensor::cat({decode_logits, dh}, 1);

        runtime::Executor executor(backend, nullptr, policy);
        talker_decode.graph = executor.build(ctx, talker_decode.out_pack, {.persistent = true});
        return talker_decode.graph.is_valid();
    }

    bool build_cp_graphs(Qwen3TTSTalkerModel& owner, int cp_kv_cap) {
        const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(backend);
        Qwen3TTSCodePredictor& cp = owner.talker.code_predictor;
        const int n_steps = num_code_groups - 1; // 15
        cp_graphs.resize(static_cast<size_t>(n_steps));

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

        // Step 0: prefill 2 tokens [past_hidden, talker.codec_embedding(c0)]
        {
            CPGraph& step = cp_graphs[0];
            tensor::Context ctx(backend, policy);

            step.past_hidden = ctx.input<float>("cp.past_hidden", {1, talker_hidden});
            step.ctrl = ctx.input<int32_t>("cp.ctrl", {4});
            const tensor::Tensor c0_id = step.ctrl.slice(0, 0, 1);

            const int32_t pos_vals[2] = {0, 1};
            const int32_t zero_val = 0;
            const int32_t two_val = 2;
            const tensor::Tensor cp_prefill_pos = ctx.constant<int32_t>(
                "cp.prefill.pos", {2}, std::span<const int32_t>(pos_vals, 2));
            const tensor::Tensor cp_prefill_zero = ctx.constant<int32_t>(
                "cp.prefill.zero", {1}, std::span<const int32_t>(&zero_val, 1));
            const tensor::Tensor cp_prefill_two = ctx.constant<int32_t>(
                "cp.prefill.two", {1}, std::span<const int32_t>(&two_val, 1));
            const tensor::Tensor cp_prefill_mask = ctx.constant<float>(
                "cp.prefill.mask", {owner.config.cp_num_heads, 2, cp_kv_cap},
                std::span<const float>(mask_vals));

            const tensor::Tensor c0_emb = owner.talker.model.codec_embedding.forward(ctx, c0_id);
            const tensor::Tensor seq = tensor::Tensor::cat({step.past_hidden, c0_emb}, 0); // [2, talker_hidden]
            tensor::Tensor h = cp.project_input(ctx, seq);

            for (int l = 0; l < owner.config.cp_num_layers; ++l) {
                h = cp.model.layers[static_cast<size_t>(l)].forward_decode(
                    ctx, h, *cp_kv, l, cp_prefill_pos, cp_prefill_two,
                    cp_prefill_mask, cp_prefill_zero);
            }
            h = cp.model.norm.forward(ctx, h);
            const tensor::Tensor last = h.slice(0, 1, 2).contiguous(); // [1, cp_hidden]
            step.logits = cp.lm_head[0].forward(ctx, last);

            runtime::Executor executor(backend, nullptr, policy);
            step.graph = executor.build(ctx, step.logits, {.persistent = true});
            if (!step.graph.is_valid()) return false;
        }

        // Steps 1..14: single-token decode predicting codebook i+1 from codebook i
        for (int i = 1; i < n_steps; ++i) {
            CPGraph& step = cp_graphs[static_cast<size_t>(i)];
            tensor::Context ctx(backend, policy);

            step.ctrl = ctx.input<int32_t>("cp.ctrl", {4});
            const tensor::Tensor tok_id = step.ctrl.slice(0, 0, 1);
            const tensor::Tensor pos_t = step.ctrl.slice(0, 1, 2);
            const tensor::Tensor valid_len_t = step.ctrl.slice(0, 2, 3);

            const tensor::Tensor emb = cp.model.codec_embedding[static_cast<size_t>(i - 1)]
                .forward(ctx, tok_id);
            tensor::Tensor h = cp.project_input(ctx, emb);

            for (int l = 0; l < owner.config.cp_num_layers; ++l) {
                h = cp.model.layers[static_cast<size_t>(l)].forward_decode(
                    ctx, h, *cp_kv, l, pos_t, valid_len_t);
            }
            h = cp.model.norm.forward(ctx, h);
            step.logits = cp.lm_head[static_cast<size_t>(i)].forward(ctx, h);

            runtime::Executor executor(backend, nullptr, policy);
            step.graph = executor.build(ctx, step.logits, {.persistent = true});
            if (!step.graph.is_valid()) return false;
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
    if (config.has_speaker_encoder) {
        if (!speaker_encoder) {
            speaker_encoder.emplace(config.speaker_enc_dim);
        }
        speaker_encoder->enc_dim = config.speaker_enc_dim;
    } else {
        speaker_encoder.reset();
    }
    talker.configure(config);
}

bool Qwen3TTSTalkerModel::load(const std::string& path, ggml_backend_t target_backend) {
    if (!target_backend) return false;
    scratch_.reset();
    host_text_emb_.clear();

    std::unique_ptr<io::GGUFSource> source;
    try {
        source = std::make_unique<io::GGUFSource>(path);
    } catch (const std::exception& error) {
        std::cerr << "[Qwen3TTS Talker] " << error.what() << "\n";
        return false;
    }

    const gguf_context* meta = source->metadata_context();
    std::string arch;
    if (!io::read_str(meta, "general.architecture", arch) || arch != "qwen3_tts_talker") {
        std::cerr << "[Qwen3TTS Talker] Invalid GGUF architecture: '" << arch << "'\n";
        return false;
    }

    Qwen3TTSTalkerConfig cfg;
    io::read_str(meta, "qwen3_tts.model_type", cfg.tts_model_type);
    io::read_str(meta, "qwen3_tts.model_size", cfg.tts_model_size);
    io::read_bool(meta, "qwen3_tts.has_speaker_encoder", cfg.has_speaker_encoder);
    io::read_u32(meta, "qwen3_tts.speaker_enc_dim", cfg.speaker_enc_dim);

    io::read_u32(meta, "qwen3_tts.talker.hidden_size", cfg.talker_hidden_size);
    io::read_u32(meta, "qwen3_tts.talker.intermediate_size", cfg.talker_intermediate_size);
    io::read_u32(meta, "qwen3_tts.talker.num_hidden_layers", cfg.talker_num_layers);
    io::read_u32(meta, "qwen3_tts.talker.num_attention_heads", cfg.talker_num_heads);
    io::read_u32(meta, "qwen3_tts.talker.num_key_value_heads", cfg.talker_num_kv_heads);
    io::read_u32(meta, "qwen3_tts.talker.head_dim", cfg.talker_head_dim);
    io::read_u32(meta, "qwen3_tts.talker.vocab_size", cfg.talker_vocab_size);
    io::read_u32(meta, "qwen3_tts.talker.max_position_embeddings", cfg.talker_max_pos);
    io::read_f32(meta, "qwen3_tts.talker.rms_norm_eps", cfg.talker_rms_norm_eps);
    io::read_f32(meta, "qwen3_tts.talker.rope_theta", cfg.talker_rope_theta);
    io::read_u32(meta, "qwen3_tts.talker.text_hidden_size", cfg.text_hidden_size);
    io::read_u32(meta, "qwen3_tts.talker.text_vocab_size", cfg.text_vocab_size);
    io::read_u32(meta, "qwen3_tts.talker.num_code_groups", cfg.num_code_groups);

    io::read_u32(meta, "qwen3_tts.cp.hidden_size", cfg.cp_hidden_size);
    io::read_u32(meta, "qwen3_tts.cp.intermediate_size", cfg.cp_intermediate_size);
    io::read_u32(meta, "qwen3_tts.cp.num_hidden_layers", cfg.cp_num_layers);
    io::read_u32(meta, "qwen3_tts.cp.num_attention_heads", cfg.cp_num_heads);
    io::read_u32(meta, "qwen3_tts.cp.num_key_value_heads", cfg.cp_num_kv_heads);
    io::read_u32(meta, "qwen3_tts.cp.head_dim", cfg.cp_head_dim);
    io::read_u32(meta, "qwen3_tts.cp.vocab_size", cfg.cp_vocab_size);
    io::read_u32(meta, "qwen3_tts.cp.max_position_embeddings", cfg.cp_max_pos);
    io::read_f32(meta, "qwen3_tts.cp.rms_norm_eps", cfg.cp_rms_norm_eps);
    io::read_f32(meta, "qwen3_tts.cp.rope_theta", cfg.cp_rope_theta);

    int tmp = 0;
    if (io::read_u32(meta, "qwen3_tts.tts_pad_token_id", tmp)) cfg.tts_pad_token_id = tmp;
    if (io::read_u32(meta, "qwen3_tts.tts_bos_token_id", tmp)) cfg.tts_bos_token_id = tmp;
    if (io::read_u32(meta, "qwen3_tts.tts_eos_token_id", tmp)) cfg.tts_eos_token_id = tmp;
    if (io::read_u32(meta, "qwen3_tts.codec_pad_id", tmp)) cfg.codec_pad_id = tmp;
    if (io::read_u32(meta, "qwen3_tts.codec_bos_id", tmp)) cfg.codec_bos_id = tmp;
    if (io::read_u32(meta, "qwen3_tts.codec_eos_token_id", tmp)) cfg.codec_eos_token_id = tmp;
    if (io::read_u32(meta, "qwen3_tts.codec_think_id", tmp)) cfg.codec_think_id = tmp;
    if (io::read_u32(meta, "qwen3_tts.codec_nothink_id", tmp)) cfg.codec_nothink_id = tmp;
    if (io::read_u32(meta, "qwen3_tts.codec_think_bos_id", tmp)) cfg.codec_think_bos_id = tmp;
    if (io::read_u32(meta, "qwen3_tts.codec_think_eos_id", tmp)) cfg.codec_think_eos_id = tmp;

    std::vector<std::string> lang_names;
    std::vector<std::string> spk_names;
    std::vector<std::string> spk_dialects;
    std::vector<int32_t> lang_ids;
    std::vector<int32_t> spk_ids;
    io::read_str_array(meta, "qwen3_tts.language_names", lang_names);
    io::read_i32_array(meta, "qwen3_tts.language_ids", lang_ids);
    for (size_t i = 0; i < std::min(lang_names.size(), lang_ids.size()); ++i) {
        cfg.language_ids[to_lower_ascii(lang_names[i])] = lang_ids[i];
    }
    io::read_str_array(meta, "qwen3_tts.speaker_names", spk_names);
    io::read_i32_array(meta, "qwen3_tts.speaker_ids", spk_ids);
    io::read_str_array(meta, "qwen3_tts.speaker_dialects", spk_dialects);
    for (size_t i = 0; i < std::min(spk_names.size(), spk_ids.size()); ++i) {
        const std::string key = to_lower_ascii(spk_names[i]);
        cfg.speaker_ids[key] = spk_ids[i];
        if (i < spk_dialects.size() && !spk_dialects[i].empty()) {
            cfg.speaker_dialects[key] = to_lower_ascii(spk_dialects[i]);
        }
    }

    configure(cfg);

    std::optional<size_t> te_idx;
    const bool used_offload = host_text_emb_.load(*source, "talker.model.text_embedding.weight", &te_idx);
    if (used_offload && te_idx) {
        FilteredSource filtered(*source, *te_idx);
        const io::LoadResult loaded = io::load_into(*this, filtered, target_backend);
        if (!loaded) {
            std::cerr << "[Qwen3TTS Talker] Load failed: " << loaded.error << "\n";
            return false;
        }
    } else {
        const io::LoadResult loaded = io::load_into(*this, *source, target_backend);
        if (!loaded) {
            std::cerr << "[Qwen3TTS Talker] Load failed: " << loaded.error << "\n";
            return false;
        }
    }
    this->set_backend(target_backend);
    return true;
}

bool Qwen3TTSTalkerModel::lookup_text_embeddings_f32(
    const std::vector<int32_t>& ids,
    std::vector<float>& out
) const {
    return host_text_emb_.lookup_f32(ids.data(), ids.size(), out);
}

bool Qwen3TTSTalkerModel::extract_speaker_embedding(
    const float* audio_24k,
    size_t sample_count,
    ggml_backend_t target_backend,
    runtime::Workspace* workspace,
    std::vector<float>& out_embedding
) {
    if (!speaker_encoder) {
        std::cerr << "[Qwen3TTS Talker] This checkpoint has no speaker_encoder ("
                  << config.tts_model_type << ").\n";
        return false;
    }
    return speaker_encoder->extract_embedding(
        audio_24k, sample_count, target_backend ? target_backend : backend(), workspace, out_embedding);
}

std::vector<int32_t> Qwen3TTSTalkerModel::generate(
    const Qwen3TTSTalkerPrompt& prompt,
    const Qwen3TTSSamplingParams& sampling,
    ggml_backend_t target_backend,
    std::mt19937_64& rng,
    runtime::Workspace* workspace,
    const std::function<void(const int32_t*, int)>& on_frame
) {
    ggml_backend_t b = target_backend ? target_backend : backend();
    if (!b || prompt.target_text_body.empty()) return {};

    const int D = config.talker_hidden_size;
    const int G = config.num_code_groups;
    const runtime::ComputePolicy compute_policy = runtime::ComputePolicy::for_backend(b);

    std::string dump_dir = sampling.dump_dir;
    if (dump_dir.empty()) {
        if (const char* env = std::getenv("QWEN3_TTS_DUMP_DIR")) dump_dir = env;
    }
    bool greedy = sampling.greedy_override;
    if (const char* env_g = std::getenv("QWEN3_TTS_GREEDY")) {
        if (std::string(env_g) == "1" || std::string(env_g) == "true") greedy = true;
    }

    // Resolve language_id and optional speaker preset id
    const std::string lang_lower = to_lower_ascii(prompt.language.empty() ? "auto" : prompt.language);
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
    const bool use_speaker_vec = !prompt.speaker_embedding.empty();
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
        if (!scratch_->init(*this, b, needed_cap, needed_trailing)) {
            std::cerr << "[Qwen3TTS Talker] Failed to initialize decode scratch/KV cache.\n";
            scratch_.reset();
            return {};
        }
    }

    // ------------------------------------------------------------------------
    // Stage 1: Build prompt embeddings + trailing table + prefill graph on GPU
    // ------------------------------------------------------------------------
    tensor::Context prefill_ctx(b, compute_policy);

    auto embed_text_proj = [&](const std::string& name, const std::vector<int32_t>& ids) -> tensor::Tensor {
        tensor::Tensor e;
        if (!host_text_emb_.empty()) {
            std::vector<float> emb_f32;
            if (lookup_text_embeddings_f32(ids, emb_f32)) {
                e = prefill_ctx.constant<float>(
                    name + ".emb",
                    {static_cast<int64_t>(ids.size()), host_text_emb_.dim()},
                    std::span<const float>(emb_f32));
            }
        }
        if (!e.defined() && talker.model.text_embedding.weight.is_bound()) {
            const tensor::Tensor t_ids = prefill_ctx.constant<int32_t>(
                name + ".ids", {static_cast<int64_t>(ids.size())},
                std::span<const int32_t>(ids));
            ggml_tensor* rows = ggml_get_rows(
                prefill_ctx.native_handle(),
                talker.model.text_embedding.weight.tensor(),
                t_ids.as_ggml_1d());
            e = tensor::Tensor::from_ggml(
                prefill_ctx, rows,
                {static_cast<int64_t>(ids.size()), talker.model.text_embedding.weight.tensor()->ne[0]});
        }
        return talker.text_projection.forward(prefill_ctx, e);
    };

    const std::vector<int32_t> special_ids = {
        config.tts_bos_token_id, config.tts_eos_token_id, config.tts_pad_token_id};
    const tensor::Tensor special_embs = embed_text_proj("tts_special", special_ids);
    const tensor::Tensor tts_bos_emb = special_embs.slice(0, 0, 1).contiguous();
    const tensor::Tensor tts_eos_emb = special_embs.slice(0, 1, 2).contiguous();
    const tensor::Tensor tts_pad_emb = special_embs.slice(0, 2, 3).contiguous();

    const tensor::Tensor role_emb = embed_text_proj("role_prefix", prompt.role_prefix_ids);

    // Codec prefill: [think/nothink, think_bos, (lang), think_eos] + [speaker?] + [codec_pad, codec_bos]
    const tensor::Tensor c_pref_ids = prefill_ctx.constant<int32_t>(
        "codec_prefill_0", {static_cast<int64_t>(codec_prefill_ids.size())},
        std::span<const int32_t>(codec_prefill_ids));
    tensor::Tensor codec_in_emb = talker.model.codec_embedding.forward(prefill_ctx, c_pref_ids);

    if (use_speaker_vec) {
        const tensor::Tensor spk_t = prefill_ctx.constant<float>(
            "speaker_emb", {1, D}, std::span<const float>(prompt.speaker_embedding.data(), static_cast<size_t>(D)));
        codec_in_emb = tensor::Tensor::cat({codec_in_emb, spk_t}, 0);
    } else if (preset_spk_id >= 0) {
        const tensor::Tensor spk_id_t = prefill_ctx.constant<int32_t>(
            "speaker_id", {1}, std::span<const int32_t>(&preset_spk_id, 1));
        const tensor::Tensor spk_t = talker.model.codec_embedding.forward(prefill_ctx, spk_id_t);
        codec_in_emb = tensor::Tensor::cat({codec_in_emb, spk_t}, 0);
    }

    const int32_t pad_bos[2] = {config.codec_pad_id, config.codec_bos_id};
    const tensor::Tensor pad_bos_ids = prefill_ctx.constant<int32_t>(
        "codec_pad_bos", {2}, std::span<const int32_t>(pad_bos, 2));
    const tensor::Tensor pad_bos_emb = talker.model.codec_embedding.forward(prefill_ctx, pad_bos_ids);
    codec_in_emb = tensor::Tensor::cat({codec_in_emb, pad_bos_emb}, 0); // [L_c, D]

    // Combine (tts_pad*(L_c-2) + tts_bos) with codec_in_emb[:-1, :]
    const tensor::Tensor tts_pads = repeat_rows(prefill_ctx, tts_pad_emb, L_c - 2);
    const tensor::Tensor tts_prefill = tensor::Tensor::cat({tts_pads, tts_bos_emb}, 0);
    const tensor::Tensor codec_prefix_slice = codec_in_emb.slice(0, 0, L_c - 1).contiguous();
    const tensor::Tensor combined_prefix = tts_prefill + codec_prefix_slice;

    tensor::Tensor prompt_embed = tensor::Tensor::cat({role_emb, combined_prefix}, 0);
    if (L_instruct > 0) {
        const tensor::Tensor inst_emb = embed_text_proj("instruct", prompt.instruct_ids);
        prompt_embed = tensor::Tensor::cat({inst_emb, prompt_embed}, 0);
    }

    tensor::Tensor trailing_table;
    const tensor::Tensor codec_pad_emb = codec_in_emb.slice(0, L_c - 2, L_c - 1).contiguous();
    const tensor::Tensor codec_bos_emb = codec_in_emb.slice(0, L_c - 1, L_c).contiguous();

    if (icl_mode) {
        std::vector<int32_t> combined_txt = prompt.ref_text_body;
        combined_txt.insert(combined_txt.end(), prompt.target_text_body.begin(), prompt.target_text_body.end());
        const tensor::Tensor txt_emb = embed_text_proj("icl_text", combined_txt);
        const tensor::Tensor text_part = tensor::Tensor::cat({txt_emb, tts_eos_emb}, 0); // [L_t, D]
        const int L_t = static_cast<int>(combined_txt.size()) + 1;
        const int T_ref = prompt.ref_code_frames;
        const int L_codec = T_ref + 1;

        std::vector<int32_t> col_ids(static_cast<size_t>(T_ref));
        for (int t = 0; t < T_ref; ++t) col_ids[static_cast<size_t>(t)] = prompt.ref_codes[static_cast<size_t>(t) * G + 0];
        const tensor::Tensor c0_t = prefill_ctx.constant<int32_t>(
            "icl_ref_c0", {T_ref}, std::span<const int32_t>(col_ids));
        tensor::Tensor ref_sum = talker.model.codec_embedding.forward(prefill_ctx, c0_t);
        for (int g = 1; g < G; ++g) {
            for (int t = 0; t < T_ref; ++t) {
                col_ids[static_cast<size_t>(t)] = prompt.ref_codes[static_cast<size_t>(t) * G + g];
            }
            const tensor::Tensor cg_t = prefill_ctx.constant<int32_t>(
                "icl_ref_c" + std::to_string(g), {T_ref}, std::span<const int32_t>(col_ids));
            const tensor::Tensor g_emb = talker.code_predictor.model
                .codec_embedding[static_cast<size_t>(g - 1)]
                .forward(prefill_ctx, cg_t);
            ref_sum = ref_sum + g_emb;
        }
        const tensor::Tensor codec_part = tensor::Tensor::cat({codec_bos_emb, ref_sum}, 0); // [L_codec, D]

        if (prompt.non_streaming_mode) {
            const tensor::Tensor cpad_rep = repeat_rows(prefill_ctx, codec_pad_emb, L_t);
            const tensor::Tensor txt_with_cpad = text_part + cpad_rep;
            const tensor::Tensor tpad_rep = repeat_rows(prefill_ctx, tts_pad_emb, L_codec);
            const tensor::Tensor codec_with_tpad = codec_part + tpad_rep;
            const tensor::Tensor icl_block = tensor::Tensor::cat({txt_with_cpad, codec_with_tpad}, 0);
            prompt_embed = tensor::Tensor::cat({prompt_embed, icl_block}, 0);
            trailing_table = tts_pad_emb;
        } else if (L_t > L_codec) {
            const tensor::Tensor text_head = text_part.slice(0, 0, L_codec).contiguous();
            const tensor::Tensor icl_block = text_head + codec_part;
            prompt_embed = tensor::Tensor::cat({prompt_embed, icl_block}, 0);
            const tensor::Tensor text_tail = text_part.slice(0, L_codec, L_t).contiguous();
            trailing_table = tensor::Tensor::cat({text_tail, tts_pad_emb}, 0);
        } else {
            tensor::Tensor text_padded = text_part;
            if (L_codec > L_t) {
                const tensor::Tensor rep_pad = repeat_rows(prefill_ctx, tts_pad_emb, L_codec - L_t);
                text_padded = tensor::Tensor::cat({text_part, rep_pad}, 0);
            }
            const tensor::Tensor icl_block = text_padded + codec_part;
            prompt_embed = tensor::Tensor::cat({prompt_embed, icl_block}, 0);
            trailing_table = tts_pad_emb;
        }
    } else {
        const tensor::Tensor tgt_emb = embed_text_proj("target_text", prompt.target_text_body);
        if (prompt.non_streaming_mode) {
            const int L_t = static_cast<int>(prompt.target_text_body.size()) + 1;
            const tensor::Tensor text_with_eos = tensor::Tensor::cat({tgt_emb, tts_eos_emb}, 0);
            const tensor::Tensor cpad_rep = repeat_rows(prefill_ctx, codec_pad_emb, L_t);
            const tensor::Tensor txt_block = text_with_eos + cpad_rep;
            const tensor::Tensor bos_block = tts_pad_emb + codec_bos_emb;
            prompt_embed = tensor::Tensor::cat({prompt_embed, txt_block, bos_block}, 0);
            trailing_table = tts_pad_emb;
        } else {
            const tensor::Tensor first_tok = tgt_emb.slice(0, 0, 1).contiguous();
            const tensor::Tensor first_combined = first_tok + codec_bos_emb;
            prompt_embed = tensor::Tensor::cat({prompt_embed, first_combined}, 0);

            if (prompt.target_text_body.size() > 1) {
                const int64_t total_toks = static_cast<int64_t>(prompt.target_text_body.size());
                const tensor::Tensor rest_toks = tgt_emb.slice(0, 1, total_toks).contiguous();
                trailing_table = tensor::Tensor::cat({rest_toks, tts_eos_emb, tts_pad_emb}, 0);
            } else {
                trailing_table = tensor::Tensor::cat({tts_eos_emb, tts_pad_emb}, 0);
            }
        }
    }

    // Talker prefill over prompt_embed
    std::vector<int32_t> prefill_pos(static_cast<size_t>(prefill_len));
    std::iota(prefill_pos.begin(), prefill_pos.end(), 0);
    const tensor::Tensor pos_t = prefill_ctx.constant<int32_t>(
        "prefill.pos", {prefill_len}, std::span<const int32_t>(prefill_pos));
    const std::vector<float> causal_mask = nn::functional::causal_mask(
        prefill_len, config.talker_num_heads, -1);
    const tensor::Tensor mask_t = prefill_ctx.constant<float>(
        "prefill.mask", {config.talker_num_heads, prefill_len, prefill_len},
        std::span<const float>(causal_mask));

    tensor::Tensor h = prompt_embed;
    for (int l = 0; l < config.talker_num_layers; ++l) {
        h = talker.model.layers[static_cast<size_t>(l)].forward_prefill(
            prefill_ctx, h, *scratch_->talker_kv, l, pos_t, mask_t);
    }
    h = talker.model.norm.forward(prefill_ctx, h);
    const tensor::Tensor prefill_last_hidden = h.slice(0, prefill_len - 1, prefill_len).contiguous();
    const tensor::Tensor prefill_logits = talker.codec_head.forward(prefill_ctx, prefill_last_hidden);
    const tensor::Tensor prefill_out_pack = tensor::Tensor::cat({prefill_logits, prefill_last_hidden}, 1);

    runtime::Executor prefill_exec(b, workspace, compute_policy);
    runtime::Graph prefill_graph = prefill_exec.build(
        prefill_ctx, {prompt_embed, trailing_table, prefill_out_pack});
    prefill_graph.run();

    // Copy computed trailing_table to persistent scratch_->dev_trailing
    const std::vector<float> tmp_trail = prefill_graph.read_output<float>(trailing_table);
    ggml_backend_tensor_set(
        scratch_->dev_trailing, tmp_trail.data(), 0, tmp_trail.size() * sizeof(float));

    if (!dump_dir.empty()) {
        const std::vector<float> p_host = prefill_graph.read_output<float>(prompt_embed);
        dump_float_bin(dump_dir, "prompt_embeds.bin", p_host.data(), p_host.size());
    }

    std::vector<float> talker_out_buf = prefill_graph.read_output<float>(prefill_out_pack);
    if (!dump_dir.empty()) {
        dump_float_bin(
            dump_dir, "prefill_logits.bin",
            talker_out_buf.data(), static_cast<size_t>(config.talker_vocab_size));
    }

    // ------------------------------------------------------------------------
    // Stage 2: Reuse persistent single-token Talker decode graph (CUDA Graph!)
    // ------------------------------------------------------------------------
    std::vector<int32_t> c0_history;
    std::vector<int32_t> generated_frames;
    std::vector<float> step_logits(static_cast<size_t>(config.talker_vocab_size));
    std::vector<float> cp_logits(static_cast<size_t>(config.cp_vocab_size));
    std::vector<float> dump_step0_cp;

    int32_t t_ctrl_host[20] = {};
    int32_t c_ctrl_host[4] = {};

    for (int step = 0; step < sampling.max_new_tokens; ++step) {
        std::memcpy(
            step_logits.data(),
            talker_out_buf.data(),
            static_cast<size_t>(config.talker_vocab_size) * sizeof(float));
        const float* past_hidden_ptr = talker_out_buf.data() + config.talker_vocab_size;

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

        int32_t frame[16] = {};
        frame[0] = c0;

        // CP step 0 (prefill)
        c_ctrl_host[0] = c0;
        c_ctrl_host[1] = 0;
        c_ctrl_host[2] = 2;
        DecodeScratch::CPGraph& cp0 = scratch_->cp_graphs[0];
        cp0.graph.set_input(cp0.past_hidden, past_hidden_ptr, static_cast<size_t>(D));
        cp0.graph.set_input(cp0.ctrl, c_ctrl_host, 4);
        cp0.graph.run();
        cp0.graph.read_output(cp0.logits, cp_logits.data(), static_cast<size_t>(config.cp_vocab_size));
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
            DecodeScratch::CPGraph& cg = scratch_->cp_graphs[static_cast<size_t>(g)];
            cg.graph.set_input(cg.ctrl, c_ctrl_host, 4);
            cg.graph.run();
            cg.graph.read_output(cg.logits, cp_logits.data(), static_cast<size_t>(config.cp_vocab_size));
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

        scratch_->talker_decode.graph.set_input(scratch_->talker_decode.ctrl, t_ctrl_host, 20);
        scratch_->talker_decode.graph.run();
        scratch_->talker_decode.graph.read_output(
            scratch_->talker_decode.out_pack, talker_out_buf.data(), talker_out_buf.size());
    }

    if (!dump_dir.empty()) {
        dump_float_bin(dump_dir, "step0_cp_logits.bin", dump_step0_cp.data(), dump_step0_cp.size());
        dump_i32_bin(dump_dir, "generated_codes.bin", generated_frames.data(), generated_frames.size());
    }

    return generated_frames;
}

} // namespace qwen3_tts
