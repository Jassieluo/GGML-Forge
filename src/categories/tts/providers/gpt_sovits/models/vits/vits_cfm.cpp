#include "providers/gpt_sovits/models/vits/vits.h"
#include "ops/ops.h"
#include "ggml/src/ggml-impl.h"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace gpt_sovits {

namespace {

constexpr int kAutoMinSteps = 16;

std::string to_lower_trimmed(std::string s) {
    auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

bool parse_int_strict(const std::string& text, int& out) {
    if (text.empty()) return false;
    char* end = nullptr;
    const long val = std::strtol(text.c_str(), &end, 10);
    if (!end || *end != '\0') return false;
    out = static_cast<int>(val);
    return true;
}

bool parse_float_strict(const std::string& text, float& out) {
    if (text.empty()) return false;
    char* end = nullptr;
    const float val = std::strtof(text.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(val)) return false;
    out = val;
    return true;
}

} // namespace

int DBCacheConfig::resolve_fn(int depth, int steps) const {
    if (depth <= 1) return 0;
    int raw_fn = 0;
    if (fn_override >= 0) {
        raw_fn = fn_override;
    } else {
        const std::string text = to_lower_trimmed(mode);
        if (text.empty() || text == "off" || text == "none" ||
            text == "0" || text == "false" || text == "no") {
            raw_fn = 0;
        } else if (text == "on" || text == "true" || text == "yes") {
            raw_fn = 8;
        } else if (text == "auto") {
            raw_fn = (steps >= kAutoMinSteps) ? 8 : 0;
        } else if (text.size() >= 2 && text[0] == 'f') {
            int parsed = 0;
            raw_fn = parse_int_strict(text.substr(1), parsed) ? parsed : 0;
        } else {
            int parsed = 0;
            raw_fn = parse_int_strict(text, parsed) ? parsed : 0;
        }
    }
    if (raw_fn <= 0) return 0;
    if (steps < kAutoMinSteps && !force) return 0;
    return std::clamp(raw_fn, 1, depth - 1);
}

DBCacheConfig DBCacheConfig::from_env() {
    DBCacheConfig cfg;
    if (const char* v = std::getenv("GSV_DBCACHE")) cfg.mode = v;
    if (const char* v = std::getenv("GSV_DBCACHE_FN")) {
        int parsed = -1;
        if (parse_int_strict(v, parsed) && parsed >= 0) cfg.fn_override = parsed;
    }
    if (const char* v = std::getenv("GSV_DBCACHE_THRESHOLD")) {
        float parsed = cfg.threshold;
        if (parse_float_strict(v, parsed)) cfg.threshold = parsed;
    }
    if (const char* v = std::getenv("GSV_DBCACHE_WARMUP")) {
        int parsed = cfg.warmup;
        if (parse_int_strict(v, parsed)) cfg.warmup = std::max(0, parsed);
    }
    if (const char* v = std::getenv("GSV_DBCACHE_DOWNSAMPLE")) {
        int parsed = cfg.downsample;
        if (parse_int_strict(v, parsed)) cfg.downsample = std::max(1, parsed);
    }
    if (const char* v = std::getenv("GSV_DBCACHE_WARMUP_INTERVAL")) {
        int parsed = cfg.warmup_interval;
        if (parse_int_strict(v, parsed)) cfg.warmup_interval = std::max(1, parsed);
    }
    if (const char* v = std::getenv("GSV_DBCACHE_MAX_CACHED")) {
        int parsed = cfg.max_cached;
        if (parse_int_strict(v, parsed)) cfg.max_cached = parsed;
    }
    if (const char* v = std::getenv("GSV_DBCACHE_MAX_CONT")) {
        int parsed = cfg.max_cont;
        if (parse_int_strict(v, parsed)) cfg.max_cont = parsed;
    }
    if (const char* v = std::getenv("GSV_DBCACHE_MAX_ACCUM")) {
        float parsed = cfg.max_accum;
        if (parse_float_strict(v, parsed)) cfg.max_accum = parsed;
    }
    if (const char* v = std::getenv("GSV_DBCACHE_FD_IGNORE_PROMPT")) {
        int parsed = 0;
        if (parse_int_strict(v, parsed)) cfg.fd_ignore_prompt = (parsed != 0);
    }
    if (const char* v = std::getenv("GSV_DBCACHE_TRACE")) {
        int parsed = 0;
        if (parse_int_strict(v, parsed)) cfg.trace = (parsed != 0);
    }
    if (const char* v = std::getenv("GSV_DBCACHE_FORCE")) {
        int parsed = 0;
        if (parse_int_strict(v, parsed)) cfg.force = (parsed != 0);
    }
    return cfg;
}

bool DBCacheBranchState::can_cache(int step, float fd, const DBCacheConfig& cfg) {
    last_fd = fd;
    const int interval = std::max(1, cfg.warmup_interval);
    const bool in_warmup = (step < cfg.warmup) && ((step % interval) == 0);
    bool hit = false;
    if (valid && cfg.threshold > 0.0f && !in_warmup && fd >= 0.0f) {
        bool ok = fd < cfg.threshold;
        if (ok && cfg.max_cached >= 0 && cached_steps >= cfg.max_cached) {
            ok = false;
        }
        if (ok && cfg.max_cont >= 0 && cont >= cfg.max_cont) {
            ok = false;
            cont = 0;
        }
        if (ok && cfg.max_accum > 0.0f && acc >= cfg.max_accum) {
            ok = false;
        }
        hit = ok;
    }
    if (valid && fd > 0.0f) {
        acc += fd;
    }
    if (hit) {
        ++hits;
        ++cached_steps;
        ++cont;
    }
    return hit;
}

void DBCacheBranchState::record_miss() {
    valid = true;
    ++misses;
    cont = 0;
}

struct ggml_tensor* VITSModelCFM::forward_from_latent(
    nn::Context& context,
    struct ggml_tensor* latent,
    struct ggml_tensor* speaker_embedding,
    VITSRunState& state,
    ggml_backend_t backend
) {
    (void)state;
    return generator->forward(context, latent, speaker_embedding, backend);
}

struct ggml_tensor* VITSModelCFM::condition_features(
    nn::Context& context,
    ggml_tensor* semantic_features,
    ggml_tensor* speaker_embedding,
    ggml_backend_t backend
) {
    if (!semantic_features) return nullptr;
    ggml_context* ctx = context.native_handle();
    ggml_tensor* features = bridge_projection.forward(context, semantic_features, backend);
    features = ggml_leaky_relu(ctx, features, 0.01f, false);
    const double scale = profile.feature_rate_scale;
    const int64_t target_length = static_cast<int64_t>(semantic_features->ne[1] * scale);
    features = nn::F::interpolate_nearest(context, features, target_length, scale);
    return wns1.forward(context, features, speaker_embedding, backend);
}

FlowMatchingInputs VITSModelCFM::prepare_inputs(
    nn::Context& context,
    int T_mel,
    int cur_len,
    int prompt_len,
    struct ggml_tensor* prompt_mel_tensor,
    std::mt19937& gen
) {
    struct ggml_context* ctx = context.native_handle();
    const int mel_channels = profile.prompt_mel_channels > 0 ? profile.prompt_mel_channels : 100;
    const float temperature = profile.noise_temperature > 0.0f ? profile.noise_temperature : 1.0f;

    // Generate initial noise x_init on host
    std::vector<float> x_host(static_cast<size_t>(mel_channels * T_mel));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int i = 0; i < mel_channels * T_mel; ++i) {
        x_host[static_cast<size_t>(i)] = dist(gen) * temperature;
    }
    for (int t = 0; t < prompt_len; ++t) {
        for (int c = 0; c < mel_channels; ++c) {
            x_host[static_cast<size_t>(t * mel_channels + c)] = 0.0f;
        }
    }
    struct ggml_tensor* x = context.constant<float>(
        "vits.cfm.noise", {mel_channels, T_mel}, nn::data::copy(x_host));

    // Construct prompt_x
    struct ggml_tensor* prompt_x = nullptr;
    if (prompt_len > 0 && prompt_mel_tensor) {
        std::vector<float> zero_tail(static_cast<size_t>(mel_channels * cur_len), 0.0f);
        struct ggml_tensor* tail = context.constant<float>(
            "vits.cfm.prompt_tail", {mel_channels, cur_len}, nn::data::copy(zero_tail));
        prompt_x = ggml_concat(ctx, prompt_mel_tensor, tail, 1);
    } else {
        std::vector<float> zeros(static_cast<size_t>(mel_channels * T_mel), 0.0f);
        prompt_x = context.constant<float>(
            "vits.cfm.prompt", {mel_channels, T_mel}, nn::data::copy(zeros));
    }

    // Construct prompt_mask
    std::vector<float> mask_host(T_mel, 1.0f);
    for (int t = 0; t < prompt_len; ++t) {
        mask_host[t] = 0.0f;
    }
    struct ggml_tensor* prompt_mask = context.constant<float>(
        "vits.cfm.prompt_mask", {1, T_mel}, nn::data::copy(mask_host));

    // Construct pos_tensor for RoPE
    std::vector<int32_t> pos_host(T_mel);
    for (int i = 0; i < T_mel; ++i) pos_host[i] = i;
    struct ggml_tensor* pos_tensor = context.constant<int32_t>(
        "vits.cfm.position", {T_mel}, nn::data::copy(pos_host));

    FlowMatchingInputs inputs;
    inputs.x = x;
    inputs.prompt_x = prompt_x;
    inputs.prompt_mask = prompt_mask;
    inputs.pos_tensor = pos_tensor;
    return inputs;
}

struct ggml_tensor* VITSModelCFM::integrate(
    nn::Context& context,
    const FlowMatchingInputs& inputs,
    struct ggml_tensor* text_embed,
    ggml_backend_t backend
) {
    struct ggml_context* ctx = context.native_handle();
    int n_timesteps = this->cfm_steps;
    if (n_timesteps < 1) {
        n_timesteps = profile.default_inference_steps > 0 ? profile.default_inference_steps : 8;
    }
    const float dt = 1.0f / n_timesteps;
    const float cfg_rate = (this->cfm_cfg_rate >= 0.0f) ? this->cfm_cfg_rate : profile.default_cfg_rate;
    const bool use_cfg = cfg_rate > 1e-5f;
    struct ggml_tensor* x = inputs.x;

    // Precompute static timestep embeddings (TS optimization)
    struct ggml_tensor* d_emb = estimator.has_step_embedding()
        ? estimator.embed_delta(context, dt, backend)
        : nullptr;
    std::vector<struct ggml_tensor*> t_cond_list(n_timesteps);
    for (int j = 0; j < n_timesteps; ++j) {
        const float t_val = std::max(0.0f, std::min(1.0f, static_cast<float>(j) * dt));
        struct ggml_tensor* t_emb = estimator.embed_time(context, t_val, backend);
        t_cond_list[j] = d_emb ? ggml_add(ctx, t_emb, d_emb) : t_emb;
    }

    struct ggml_tensor* zero_prompt = nullptr;
    if (use_cfg) {
        const size_t n_elems = static_cast<size_t>(x->ne[0] * x->ne[1]);
        std::vector<float> zeros(n_elems, 0.0f);
        zero_prompt = context.constant<float>(
            "vits.cfm.zero_prompt", {x->ne[0], x->ne[1]}, nn::data::copy(zeros));
    }

    for (int j = 0; j < n_timesteps; ++j) {
        struct ggml_tensor* v_pred = estimator.velocity(
            context, x, inputs.prompt_x, t_cond_list[j], text_embed,
            inputs.pos_tensor, backend);
        if (use_cfg) {
            struct ggml_tensor* v_neg = estimator.velocity(
                context, x, zero_prompt, t_cond_list[j], text_embed,
                inputs.pos_tensor, backend);
            struct ggml_tensor* diff = ggml_sub(ctx, v_pred, v_neg);
            v_pred = ggml_add(ctx, v_pred, ggml_scale(ctx, diff, cfg_rate));
        }
        x = ggml_add(ctx, x, ggml_scale(ctx, v_pred, dt));
        x = ggml_mul(ctx, x, ggml_repeat(ctx, inputs.prompt_mask, x));
    }
    if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-CFM Debug] Completed ODE Euler loop" << std::endl;
    return x;
}

struct ggml_tensor* VITSModelCFM::forward(
    nn::Context& context,
    struct ggml_tensor* phone_ids,
    struct ggml_tensor* phone_lengths,
    struct ggml_tensor* word2ph,
    struct ggml_tensor* bert_features,
    struct ggml_tensor* prompt_semantics,
    struct ggml_tensor* refer_audio,
    VITSRunState& state,
    float speed,
    ggml_backend_t backend
) {
    struct ggml_context* ctx_graph = context.native_handle();
    EncodeResult res = encode_semantic_base(context, phone_ids, prompt_semantics, refer_audio, backend);
    struct ggml_tensor* y2 = res.y2;
    struct ggml_tensor* ge = res.ge;
    int T_y = res.T_y;

    if (!y2) {
        return nullptr;
    }

    // Bridge projection: 192 -> 512
    if (speed > 0.0f && speed != 1.0f) {
        const int64_t speed_adjusted_len = static_cast<int64_t>(T_y / speed) + 1;
        y2 = nn::F::interpolate_linear(context, y2, speed_adjusted_len);
        if (!y2) {
            return nullptr;
        }
        T_y = static_cast<int>(speed_adjusted_len);
    }

    struct ggml_tensor* cond_text = condition_features(context, y2, ge, backend);
    if (!cond_text) return nullptr;
    const int64_t target_len = cond_text->ne[1];

    int prompt_len = 0;
    int prompt_start = 0;
    const int mel_channels = profile.prompt_mel_channels > 0 ? profile.prompt_mel_channels : 100;
    int mel_frames = !state.prompt_mel.empty()
        ? static_cast<int>(state.prompt_mel.size() / mel_channels) : 0;
    int fea_ref_frames = !state.prompt_features.empty() ? (int)(state.prompt_features.size() / 512) : 0;

    int T_min = 0;
    if (mel_frames > 0 && fea_ref_frames > 0) {
        T_min = std::min(mel_frames, fea_ref_frames);
        int Tref = profile.max_prompt_frames;
        if (T_min > Tref) {
            prompt_start = T_min - Tref;
            T_min = Tref;
        }
        prompt_len = T_min;
    }

    const bool is_v5 = profile.is_v5();
    const int t_chunk = profile.exact_version == "v3"
        ? 934
        : ((profile.exact_version == "v4" || is_v5) ? 1000 : std::max(profile.max_prompt_frames * 2, 934));
    const int chunk_len = is_v5
        ? std::max(1, std::min(1000 - prompt_len, 640))
        : std::max(1, t_chunk - prompt_len);

    std::random_device rd;
    uint32_t seed = rd();
    if (const char* seed_env = std::getenv("CFM_RANDOM_SEED")) {
        seed = static_cast<uint32_t>(std::strtoul(seed_env, nullptr, 10));
    }
    std::mt19937 gen(seed);

    struct ggml_tensor* orig_fea_ref = nullptr;
    struct ggml_tensor* orig_prompt_mel = nullptr;
    struct ggml_tensor* rolling_fea_ref = nullptr;
    struct ggml_tensor* rolling_prompt_mel = nullptr;
    if (prompt_len > 0) {
        const float* sliced_fea_ptr = state.prompt_features.data() + prompt_start * 512;
        orig_fea_ref = context.constant<float>(
            "vits.cfm.prompt_features", {512, prompt_len},
            nn::data::copy(sliced_fea_ptr, static_cast<size_t>(512 * prompt_len)));
        const float* sliced_mel_ptr = state.prompt_mel.data() + prompt_start * mel_channels;
        orig_prompt_mel = context.constant<float>(
            "vits.cfm.prompt_init", {mel_channels, prompt_len},
            nn::data::copy(sliced_mel_ptr, static_cast<size_t>(mel_channels * prompt_len)));
        rolling_fea_ref = orig_fea_ref;
        rolling_prompt_mel = orig_prompt_mel;
    }

    struct ggml_tensor* all_chunks = nullptr;
    for (int64_t idx = 0; idx < target_len; idx += chunk_len) {
        const int64_t cur_len = std::min<int64_t>(chunk_len, target_len - idx);
        struct ggml_tensor* cond_chunk = (idx == 0 && cur_len == target_len)
            ? cond_text
            : ggml_cont(ctx_graph, ggml_view_2d(
                  ctx_graph, cond_text, 512, cur_len, cond_text->nb[1],
                  static_cast<size_t>(idx) * cond_text->nb[1]));

        struct ggml_tensor* chunk_fea_ref = rolling_fea_ref;
        struct ggml_tensor* chunk_prompt_mel = rolling_prompt_mel;
        if (is_v5 && idx > 0 && prompt_len > 0 && orig_fea_ref && orig_prompt_mel && rolling_fea_ref && rolling_prompt_mel) {
            const int tail = std::min({
                32, prompt_len,
                static_cast<int>(rolling_prompt_mel->ne[1]),
                static_cast<int>(rolling_fea_ref->ne[1])
            });
            const int prefix = prompt_len - tail;
            if (prefix > 0 && tail > 0) {
                auto* mel_prefix = ggml_cont(ctx_graph, ggml_view_2d(
                    ctx_graph, orig_prompt_mel, mel_channels, prefix, orig_prompt_mel->nb[1], 0));
                auto* mel_tail = ggml_cont(ctx_graph, ggml_view_2d(
                    ctx_graph, rolling_prompt_mel, mel_channels, tail, rolling_prompt_mel->nb[1],
                    static_cast<size_t>(rolling_prompt_mel->ne[1] - tail) * rolling_prompt_mel->nb[1]));
                chunk_prompt_mel = ggml_concat(ctx_graph, mel_prefix, mel_tail, 1);

                auto* fea_prefix = ggml_cont(ctx_graph, ggml_view_2d(
                    ctx_graph, orig_fea_ref, 512, prefix, orig_fea_ref->nb[1], 0));
                auto* fea_tail = ggml_cont(ctx_graph, ggml_view_2d(
                    ctx_graph, rolling_fea_ref, 512, tail, rolling_fea_ref->nb[1],
                    static_cast<size_t>(rolling_fea_ref->ne[1] - tail) * rolling_fea_ref->nb[1]));
                chunk_fea_ref = ggml_concat(ctx_graph, fea_prefix, fea_tail, 1);
            } else if (prefix == 0 && tail > 0) {
                chunk_prompt_mel = rolling_prompt_mel;
                chunk_fea_ref = rolling_fea_ref;
            } else {
                chunk_prompt_mel = orig_prompt_mel;
                chunk_fea_ref = orig_fea_ref;
            }
        }

        const int cur_prompt_len = chunk_fea_ref ? static_cast<int>(chunk_fea_ref->ne[1]) : 0;
        const int T_mel = cur_prompt_len + static_cast<int>(cur_len);

        struct ggml_tensor* cond_padded = cur_prompt_len > 0
            ? ggml_concat(ctx_graph, chunk_fea_ref, cond_chunk, 1)
            : cond_chunk;
        struct ggml_tensor* text_embed = estimator.encode_text(
            context, cond_padded, T_mel, backend);
        FlowMatchingInputs inputs = prepare_inputs(
            context, T_mel, static_cast<int>(cur_len), cur_prompt_len, chunk_prompt_mel, gen);
        struct ggml_tensor* x_chunk = integrate(context, inputs, text_embed, backend);
        struct ggml_tensor* res_chunk = cur_prompt_len > 0
            ? ggml_cont(ctx_graph, ggml_view_2d(
                  ctx_graph, x_chunk, mel_channels, cur_len, x_chunk->nb[1],
                  static_cast<size_t>(cur_prompt_len) * x_chunk->nb[1]))
            : x_chunk;

        all_chunks = all_chunks ? ggml_concat(ctx_graph, all_chunks, res_chunk, 1) : res_chunk;

        if (idx + cur_len < target_len && prompt_len > 0) {
            const int next_prompt_len = std::min(prompt_len, static_cast<int>(cur_len));
            const size_t mel_offset = static_cast<size_t>(cur_len - next_prompt_len) * res_chunk->nb[1];
            rolling_prompt_mel = ggml_cont(ctx_graph, ggml_view_2d(
                ctx_graph, res_chunk, mel_channels, next_prompt_len, res_chunk->nb[1], mel_offset));
            const size_t fea_offset = static_cast<size_t>(cur_len - next_prompt_len) * cond_chunk->nb[1];
            rolling_fea_ref = ggml_cont(ctx_graph, ggml_view_2d(
                ctx_graph, cond_chunk, 512, next_prompt_len, cond_chunk->nb[1], fea_offset));
        }
    }

    // Denormalize Mel spectrogram back to linear range: (x + 1)/2 * 14 - 12
    struct ggml_tensor* target_mel = nn::F::add_scalar(
        ctx_graph, ggml_scale(ctx_graph, nn::F::add_scalar(ctx_graph, all_chunks, 1.0f), 7.0f), -12.0f);

    // Feed to final BigVGAN / HiFi-GAN generator vocoder
    if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-CFM Debug] Running Final Generator Vocoder" << std::endl;
    return generator->forward(context, target_mel, ge, backend);
}

bool VITSModelCFM::synthesize_staged(
    const std::vector<int32_t>& target_phone_ids,
    const std::vector<int32_t>& pred_semantics,
    const std::vector<float>& speaker_embedding,
    VITSRunState& state,
    float speed,
    ggml_backend_t backend,
    nn::Workspace* workspace,
    std::vector<float>& out_audio
) {
    if (!backend || target_phone_ids.empty() || pred_semantics.empty() || speaker_embedding.empty()) {
        return false;
    }

    static std::atomic<uint64_t> next_graph_uid{1000};
    const nn::ComputePolicy compute_policy = nn::ComputePolicy::for_backend(backend);

    // Stage 1: Semantic encoding, optional speed resampling, and wns1 conditioning.
    std::vector<float> cond_text_host;
    std::vector<float> ge_host;
    int64_t cond_dim = 0;
    int64_t target_len = 0;
    int64_t ge_ne0 = 0;
    int64_t ge_ne1 = 0;
    {
        nn::Context stage1_ctx(32 * 1024 * 1024);
        stage1_ctx.set_compute_policy(compute_policy);
        auto* phone_tensor = stage1_ctx.input<int32_t>(
            "target_phone_ids", {static_cast<int64_t>(target_phone_ids.size())},
            nn::data::borrow(target_phone_ids));
        auto* sem_tensor = stage1_ctx.input<int32_t>(
            "pred_semantics", {static_cast<int64_t>(pred_semantics.size())},
            nn::data::borrow(pred_semantics));
        auto* ge_in_tensor = stage1_ctx.input<float>(
            "speaker_embedding", {static_cast<int64_t>(speaker_embedding.size()), 1},
            nn::data::borrow(speaker_embedding));

        EncodeResult res = encode_semantic_base(stage1_ctx, phone_tensor, sem_tensor, ge_in_tensor, backend);
        struct ggml_tensor* y2 = res.y2;
        struct ggml_tensor* ge = res.ge;
        if (!y2 || !ge) return false;

        if (speed > 0.0f && speed != 1.0f) {
            const int64_t speed_adjusted_len = static_cast<int64_t>(res.T_y / speed) + 1;
            y2 = nn::F::interpolate_linear(stage1_ctx, y2, speed_adjusted_len);
            if (!y2) return false;
        }

        struct ggml_tensor* cond_text = condition_features(stage1_ctx, y2, ge, backend);
        if (!cond_text) return false;

        ggml_set_output(cond_text);
        ggml_set_output(ge);
        struct ggml_cgraph* gf1 = ggml_new_graph_custom(stage1_ctx.native_handle(), 65536, false);
        ggml_build_forward_expand(gf1, cond_text);
        ggml_build_forward_expand(gf1, ge);

        nn::Executor exec1(backend, workspace, compute_policy);
        exec1.prepare(stage1_ctx, gf1);
        exec1.compute(stage1_ctx, gf1);

        cond_dim = cond_text->ne[0];
        target_len = cond_text->ne[1];
        ge_ne0 = ge->ne[0];
        ge_ne1 = ge->ne[1];
        cond_text_host.resize(static_cast<size_t>(cond_dim * target_len));
        ge_host.resize(static_cast<size_t>(ge_ne0 * ge_ne1));
        ggml_backend_tensor_get(cond_text, cond_text_host.data(), 0, cond_text_host.size() * sizeof(float));
        ggml_backend_tensor_get(ge, ge_host.data(), 0, ge_host.size() * sizeof(float));
    }

    // Stage 2: Chunked Flow Matching ODE integration with a single reusable 1-step graph.
    int prompt_len = 0;
    int prompt_start = 0;
    const int mel_channels = profile.prompt_mel_channels > 0 ? profile.prompt_mel_channels : 100;
    const int mel_frames = !state.prompt_mel.empty()
        ? static_cast<int>(state.prompt_mel.size() / mel_channels) : 0;
    const int fea_ref_frames = !state.prompt_features.empty()
        ? static_cast<int>(state.prompt_features.size() / 512) : 0;

    if (mel_frames > 0 && fea_ref_frames > 0) {
        int T_min = std::min(mel_frames, fea_ref_frames);
        const int Tref = profile.max_prompt_frames;
        if (T_min > Tref) {
            prompt_start = T_min - Tref;
            T_min = Tref;
        }
        prompt_len = T_min;
    }

    const bool is_v5 = profile.is_v5();
    const int t_chunk = profile.exact_version == "v3"
        ? 934
        : ((profile.exact_version == "v4" || is_v5) ? 1000 : std::max(profile.max_prompt_frames * 2, 934));
    const int chunk_len = is_v5
        ? std::max(1, std::min(1000 - prompt_len, 640))
        : std::max(1, t_chunk - prompt_len);

    std::random_device rd;
    uint32_t seed = rd();
    if (const char* seed_env = std::getenv("CFM_RANDOM_SEED")) {
        seed = static_cast<uint32_t>(std::strtoul(seed_env, nullptr, 10));
    }
    std::mt19937 gen(seed);

    std::vector<float> orig_fea_host;
    std::vector<float> orig_mel_host;
    std::vector<float> rolling_fea_host;
    std::vector<float> rolling_mel_host;
    if (prompt_len > 0) {
        orig_fea_host.assign(
            state.prompt_features.begin() + prompt_start * 512,
            state.prompt_features.begin() + (prompt_start + prompt_len) * 512);
        orig_mel_host.assign(
            state.prompt_mel.begin() + prompt_start * mel_channels,
            state.prompt_mel.begin() + (prompt_start + prompt_len) * mel_channels);
        rolling_fea_host = orig_fea_host;
        rolling_mel_host = orig_mel_host;
    }

    const int default_steps = profile.default_inference_steps > 0 ? profile.default_inference_steps : 8;
    const int n_timesteps = std::max(1, this->cfm_steps > 0 ? this->cfm_steps : default_steps);
    const float dt = 1.0f / n_timesteps;
    const float temperature = profile.noise_temperature > 0.0f ? profile.noise_temperature : 1.0f;
    const float cfg_rate = (this->cfm_cfg_rate >= 0.0f) ? this->cfm_cfg_rate : profile.default_cfg_rate;
    const bool use_cfg = cfg_rate > 1e-5f;

    const DBCacheConfig eff_dbcache = has_dbcache_override ? this->dbcache : DBCacheConfig::from_env();
    const int dbcache_fn = eff_dbcache.resolve_fn(estimator.num_blocks(), n_timesteps);

    std::vector<float> all_chunks_host;
    all_chunks_host.reserve(static_cast<size_t>(mel_channels * target_len));

    struct ContextDeleter {
        void operator()(ggml_context* ctx) const { if (ctx) ggml_free(ctx); }
    };
    struct BufferDeleter {
        void operator()(ggml_backend_buffer_t buf) const { if (buf) ggml_backend_buffer_free(buf); }
    };
    struct OpsHookGuard {
        OpsHookGuard() { ggml_ops_ext::acquire_ops_hook(); }
        ~OpsHookGuard() { ggml_ops_ext::release_ops_hook(); }
    };

    for (int64_t idx = 0, chunk_idx = 0; idx < target_len; idx += chunk_len, ++chunk_idx) {
        const int64_t cur_len = std::min<int64_t>(chunk_len, target_len - idx);

        std::vector<float> chunk_fea_host;
        std::vector<float> chunk_mel_host;
        if (is_v5 && chunk_idx > 0 && prompt_len > 0) {
            const int roll_mel_len = static_cast<int>(rolling_mel_host.size() / mel_channels);
            const int roll_fea_len = static_cast<int>(rolling_fea_host.size() / 512);
            const int tail = std::min({32, prompt_len, roll_mel_len, roll_fea_len});
            const int prefix = prompt_len - tail;
            chunk_mel_host.reserve(static_cast<size_t>(prompt_len * mel_channels));
            chunk_fea_host.reserve(static_cast<size_t>(prompt_len * 512));
            if (prefix > 0) {
                chunk_mel_host.insert(
                    chunk_mel_host.end(), orig_mel_host.begin(),
                    orig_mel_host.begin() + static_cast<size_t>(prefix * mel_channels));
                chunk_fea_host.insert(
                    chunk_fea_host.end(), orig_fea_host.begin(),
                    orig_fea_host.begin() + static_cast<size_t>(prefix * 512));
            }
            if (tail > 0) {
                chunk_mel_host.insert(
                    chunk_mel_host.end(),
                    rolling_mel_host.end() - static_cast<size_t>(tail * mel_channels),
                    rolling_mel_host.end());
                chunk_fea_host.insert(
                    chunk_fea_host.end(),
                    rolling_fea_host.end() - static_cast<size_t>(tail * 512),
                    rolling_fea_host.end());
            }
        } else {
            chunk_fea_host = rolling_fea_host;
            chunk_mel_host = rolling_mel_host;
        }

        const int cur_prompt_len = chunk_fea_host.empty()
            ? 0 : static_cast<int>(chunk_fea_host.size() / 512);
        const int T_mel = cur_prompt_len + static_cast<int>(cur_len);

        std::vector<float> cond_padded_host;
        cond_padded_host.reserve(static_cast<size_t>(cond_dim * T_mel));
        if (cur_prompt_len > 0) {
            cond_padded_host.insert(cond_padded_host.end(), chunk_fea_host.begin(), chunk_fea_host.end());
        }
        cond_padded_host.insert(
            cond_padded_host.end(),
            cond_text_host.begin() + static_cast<size_t>(idx * cond_dim),
            cond_text_host.begin() + static_cast<size_t>((idx + cur_len) * cond_dim));

        // Sub-graph 2a: text_embed + precomputed per-step t_cond vectors.
        std::vector<float> text_embed_host;
        int64_t te_ne0 = 0;
        int64_t te_ne1 = 0;
        std::vector<std::vector<float>> t_cond_hosts(n_timesteps);
        int64_t tc_ne0 = 0;
        int64_t tc_ne1 = 0;
        {
            nn::Context prep_ctx(16 * 1024 * 1024);
            prep_ctx.set_compute_policy(compute_policy);
            auto* cond_in = prep_ctx.input<float>(
                "vits.cfm.cond_padded", {cond_dim, T_mel}, nn::data::borrow(cond_padded_host));
            struct ggml_tensor* text_embed = estimator.encode_text(prep_ctx, cond_in, T_mel, backend);
            struct ggml_tensor* d_emb = estimator.has_step_embedding()
                ? estimator.embed_delta(prep_ctx, dt, backend)
                : nullptr;
            std::vector<struct ggml_tensor*> t_cond_list(n_timesteps);
            for (int j = 0; j < n_timesteps; ++j) {
                const float t_val = std::max(0.0f, std::min(1.0f, static_cast<float>(j) * dt));
                struct ggml_tensor* t_emb = estimator.embed_time(prep_ctx, t_val, backend);
                t_cond_list[j] = d_emb ? ggml_add(prep_ctx.native_handle(), t_emb, d_emb) : t_emb;
            }

            ggml_set_output(text_embed);
            for (auto* tc : t_cond_list) {
                ggml_set_output(tc);
            }
            struct ggml_cgraph* gf_prep = ggml_new_graph_custom(prep_ctx.native_handle(), 16384, false);
            ggml_build_forward_expand(gf_prep, text_embed);
            for (auto* tc : t_cond_list) {
                ggml_build_forward_expand(gf_prep, tc);
            }

            nn::Executor prep_exec(backend, workspace, compute_policy);
            prep_exec.prepare(prep_ctx, gf_prep);
            prep_exec.compute(prep_ctx, gf_prep);

            te_ne0 = text_embed->ne[0];
            te_ne1 = text_embed->ne[1];
            text_embed_host.resize(static_cast<size_t>(te_ne0 * te_ne1));
            ggml_backend_tensor_get(text_embed, text_embed_host.data(), 0, text_embed_host.size() * sizeof(float));

            tc_ne0 = t_cond_list[0]->ne[0];
            tc_ne1 = t_cond_list[0]->ne[1];
            for (int j = 0; j < n_timesteps; ++j) {
                t_cond_hosts[j].resize(static_cast<size_t>(tc_ne0 * tc_ne1));
                ggml_backend_tensor_get(t_cond_list[j], t_cond_hosts[j].data(), 0, t_cond_hosts[j].size() * sizeof(float));
            }
        }

        // Prepare initial noise & conditioning inputs on host (matching prepare_inputs RNG draws).
        std::vector<float> x_host(static_cast<size_t>(mel_channels * T_mel));
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (int i = 0; i < mel_channels * T_mel; ++i) {
            x_host[static_cast<size_t>(i)] = dist(gen) * temperature;
        }
        for (int t = 0; t < cur_prompt_len; ++t) {
            for (int c = 0; c < mel_channels; ++c) {
                x_host[static_cast<size_t>(t * mel_channels + c)] = 0.0f;
            }
        }

        std::vector<float> prompt_x_host(static_cast<size_t>(mel_channels * T_mel), 0.0f);
        if (cur_prompt_len > 0) {
            std::copy(chunk_mel_host.begin(), chunk_mel_host.end(), prompt_x_host.begin());
        }
        std::vector<float> mask_host(static_cast<size_t>(T_mel), 1.0f);
        for (int t = 0; t < cur_prompt_len; ++t) {
            mask_host[static_cast<size_t>(t)] = 0.0f;
        }
        std::vector<int32_t> pos_host(static_cast<size_t>(T_mel));
        for (int i = 0; i < T_mel; ++i) pos_host[static_cast<size_t>(i)] = i;

        const char* bname = ggml_backend_name(backend);
        const bool is_cpu = !bname || std::string(bname) == "CPU";

        // Allocate persistent static device input/scratch tensors in an independent buffer.
        const size_t max_input_tensors = dbcache_fn > 0 ? 32 : 16;
        std::unique_ptr<ggml_context, ContextDeleter> input_ctx(
            ggml_init({ggml_tensor_overhead() * max_input_tensors, nullptr, true}));
        if (!input_ctx) return false;

        ggml_tensor* x_in = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, mel_channels, T_mel);
        ggml_set_name(x_in, "vits.cfm.step_x");
        ggml_tensor* prompt_x_in = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, mel_channels, T_mel);
        ggml_set_name(prompt_x_in, "vits.cfm.step_prompt_x");
        ggml_tensor* prompt_mask_in = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, 1, T_mel);
        ggml_set_name(prompt_mask_in, "vits.cfm.step_prompt_mask");
        ggml_tensor* pos_in = ggml_new_tensor_1d(input_ctx.get(), GGML_TYPE_I32, T_mel);
        ggml_set_name(pos_in, "vits.cfm.step_pos");
        ggml_tensor* text_embed_in = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, te_ne0, te_ne1);
        ggml_set_name(text_embed_in, "vits.cfm.step_text_embed");
        ggml_tensor* t_cond_in = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, tc_ne0, tc_ne1);
        ggml_set_name(t_cond_in, "vits.cfm.step_t_cond");

        const int ds = (dbcache_fn > 0 && eff_dbcache.downsample >= 1 && (T_mel % eff_dbcache.downsample) == 0)
            ? eff_dbcache.downsample
            : 1;
        const int n_fd_frames = std::max(1, T_mel / ds);
        const int n_branches = use_cfg ? 2 : 1;

        ggml_tensor* zeros_mel_buf = nullptr;
        ggml_tensor* cond_mel_in = nullptr;
        ggml_tensor* v_pos_in = nullptr;
        ggml_tensor* v_neg_in = nullptr;
        ggml_tensor* x_f_in = nullptr;
        ggml_tensor* m_res_in = nullptr;
        ggml_tensor* r_prev_in = nullptr;
        ggml_tensor* fd_mask_in = nullptr;
        ggml_tensor* m_res_buf[2] = {nullptr, nullptr};
        ggml_tensor* r_prev_buf[2] = {nullptr, nullptr};

        std::vector<float> zero_mel_host;
        std::vector<float> zero_hidden_host;
        std::vector<float> zero_r_host;
        std::vector<float> fd_mask_host;

        if (use_cfg || dbcache_fn > 0) {
            cond_mel_in = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, mel_channels, T_mel);
            ggml_set_name(cond_mel_in, "vits.cfm.cond_mel_in");
            v_pos_in = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, mel_channels, T_mel);
            ggml_set_name(v_pos_in, "vits.cfm.v_pos_in");
            if (use_cfg) {
                zeros_mel_buf = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, mel_channels, T_mel);
                ggml_set_name(zeros_mel_buf, "vits.cfm.zeros_mel_buf");
                v_neg_in = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, mel_channels, T_mel);
                ggml_set_name(v_neg_in, "vits.cfm.v_neg_in");
                zero_mel_host.assign(static_cast<size_t>(mel_channels * T_mel), 0.0f);
            }
        }
        if (dbcache_fn > 0) {
            x_f_in = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, 1024, T_mel);
            ggml_set_name(x_f_in, "vits.cfm.db_x_f_in");
            m_res_in = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, 1024, T_mel);
            ggml_set_name(m_res_in, "vits.cfm.db_m_res_in");
            r_prev_in = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, 1024, n_fd_frames);
            ggml_set_name(r_prev_in, "vits.cfm.db_r_prev_in");
            zero_hidden_host.assign(static_cast<size_t>(1024 * T_mel), 0.0f);
            zero_r_host.assign(static_cast<size_t>(1024 * n_fd_frames), 0.0f);
            for (int b = 0; b < n_branches; ++b) {
                m_res_buf[b] = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, 1024, T_mel);
                r_prev_buf[b] = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, 1024, n_fd_frames);
            }
            if (eff_dbcache.fd_ignore_prompt) {
                fd_mask_host.assign(static_cast<size_t>(n_fd_frames), 0.0f);
                float sum_mask = 0.0f;
                for (int f = 0; f < n_fd_frames; ++f) {
                    const float keep = (f * ds >= cur_prompt_len) ? 1.0f : 0.0f;
                    fd_mask_host[static_cast<size_t>(f)] = keep;
                    sum_mask += keep;
                }
                if (sum_mask > 0.0f) {
                    fd_mask_in = ggml_new_tensor_2d(input_ctx.get(), GGML_TYPE_F32, 1, n_fd_frames);
                    ggml_set_name(fd_mask_in, "vits.cfm.db_fd_mask");
                }
            }
        }

        std::unique_ptr<ggml_backend_buffer, BufferDeleter> input_buf(
            ggml_backend_alloc_ctx_tensors(input_ctx.get(), backend));
        if (!input_buf) return false;

        ggml_backend_tensor_set(x_in, x_host.data(), 0, x_host.size() * sizeof(float));
        ggml_backend_tensor_set(prompt_x_in, prompt_x_host.data(), 0, prompt_x_host.size() * sizeof(float));
        ggml_backend_tensor_set(prompt_mask_in, mask_host.data(), 0, mask_host.size() * sizeof(float));
        ggml_backend_tensor_set(pos_in, pos_host.data(), 0, pos_host.size() * sizeof(int32_t));
        ggml_backend_tensor_set(text_embed_in, text_embed_host.data(), 0, text_embed_host.size() * sizeof(float));
        if (zeros_mel_buf) {
            ggml_backend_tensor_set(zeros_mel_buf, zero_mel_host.data(), 0, zero_mel_host.size() * sizeof(float));
        }
        if (dbcache_fn > 0) {
            for (int b = 0; b < n_branches; ++b) {
                ggml_backend_tensor_set(m_res_buf[b], zero_hidden_host.data(), 0, zero_hidden_host.size() * sizeof(float));
                ggml_backend_tensor_set(r_prev_buf[b], zero_r_host.data(), 0, zero_r_host.size() * sizeof(float));
            }
            if (fd_mask_in) {
                ggml_backend_tensor_set(fd_mask_in, fd_mask_host.data(), 0, fd_mask_host.size() * sizeof(float));
            }
        }

        std::vector<float> x_chunk_host(static_cast<size_t>(mel_channels * T_mel));
        auto set_tensor = [&](ggml_tensor* dst, const void* data, size_t nbytes) {
            if (is_cpu) ggml_backend_tensor_set(dst, data, 0, nbytes);
            else ggml_backend_tensor_set_async(backend, dst, data, 0, nbytes);
        };
        auto copy_tensor = [&](ggml_tensor* src, ggml_tensor* dst) {
            if (is_cpu) ggml_backend_tensor_copy(src, dst);
            else ggml_backend_tensor_copy_async(backend, backend, src, dst);
        };
        auto run_graph = [&](struct ggml_cgraph* gf) -> bool {
            const enum ggml_status status = is_cpu
                ? ggml_ops_ext::ops_backend_graph_compute(backend, gf)
                : ggml_backend_graph_compute_async(backend, gf);
            return status == GGML_STATUS_SUCCESS;
        };
        auto get_tensor = [&](ggml_tensor* src, void* dst, size_t nbytes) {
            if (is_cpu) ggml_backend_tensor_get(src, dst, 0, nbytes);
            else ggml_backend_tensor_get_async(backend, src, dst, 0, nbytes);
        };

        if (dbcache_fn == 0 && !use_cfg) {
            // Fast path A: 1-step graph replayed across all steps.
            nn::Context step_ctx(24 * 1024 * 1024);
            step_ctx.set_compute_policy(compute_policy);
            ggml_context* ctx_step = step_ctx.native_handle();
            ggml_tensor* v_pred = estimator.velocity(
                step_ctx, x_in, prompt_x_in, t_cond_in, text_embed_in, pos_in, backend);
            if (!v_pred) return false;
            ggml_tensor* x_next = ggml_add(ctx_step, x_in, ggml_scale(ctx_step, v_pred, dt));
            x_next = ggml_mul(ctx_step, x_next, ggml_repeat(ctx_step, prompt_mask_in, x_next));
            ggml_set_output(x_next);

            struct ggml_cgraph* gf_step = ggml_new_graph_custom(ctx_step, 32768, false);
            ggml_build_forward_expand(gf_step, x_next);
            gf_step->uid = next_graph_uid.fetch_add(1, std::memory_order_relaxed);

            nn::Executor step_exec(backend, workspace, compute_policy);
            step_exec.prepare(step_ctx, gf_step);
            step_ctx.materialize();

            {
                OpsHookGuard hook_guard;
                ggml_ops_ext::ops_backend_lane_guard lane_guard(backend);
                for (int j = 0; j < n_timesteps; ++j) {
                    set_tensor(t_cond_in, t_cond_hosts[j].data(), t_cond_hosts[j].size() * sizeof(float));
                    if (!run_graph(gf_step)) return false;
                    copy_tensor(x_next, x_in);
                }
                get_tensor(x_in, x_chunk_host.data(), x_chunk_host.size() * sizeof(float));
                if (!is_cpu) ggml_backend_synchronize(backend);
            }
        } else if (dbcache_fn == 0 && use_cfg) {
            // Path B: CFG velocity graph + Euler update graph (disjoint allocators for CUDA Graph reuse).
            nn::Context vel_ctx(24 * 1024 * 1024);
            vel_ctx.set_compute_policy(compute_policy);
            ggml_tensor* vel_out = estimator.velocity(
                vel_ctx, x_in, cond_mel_in, t_cond_in, text_embed_in, pos_in, backend);
            if (!vel_out) return false;
            ggml_set_output(vel_out);
            struct ggml_cgraph* gf_vel = ggml_new_graph_custom(vel_ctx.native_handle(), 32768, false);
            ggml_build_forward_expand(gf_vel, vel_out);
            gf_vel->uid = next_graph_uid.fetch_add(1, std::memory_order_relaxed);
            nn::Executor vel_exec(backend, workspace, compute_policy);
            vel_exec.prepare(vel_ctx, gf_vel);
            vel_ctx.materialize();

            nn::Context euler_ctx(4 * 1024 * 1024);
            euler_ctx.set_compute_policy(compute_policy);
            ggml_context* ctx_euler = euler_ctx.native_handle();
            ggml_tensor* v_diff = ggml_sub(ctx_euler, v_pos_in, v_neg_in);
            ggml_tensor* v_cfg = ggml_add(ctx_euler, v_pos_in, ggml_scale(ctx_euler, v_diff, cfg_rate));
            ggml_tensor* x_next = ggml_add(ctx_euler, x_in, ggml_scale(ctx_euler, v_cfg, dt));
            x_next = ggml_mul(ctx_euler, x_next, ggml_repeat(ctx_euler, prompt_mask_in, x_next));
            ggml_set_output(x_next);
            struct ggml_cgraph* gf_euler = ggml_new_graph_custom(ctx_euler, 4096, false);
            ggml_build_forward_expand(gf_euler, x_next);
            gf_euler->uid = next_graph_uid.fetch_add(1, std::memory_order_relaxed);
            nn::Executor euler_exec(backend, nullptr, compute_policy);
            euler_exec.prepare(euler_ctx, gf_euler);
            euler_ctx.materialize();

            {
                OpsHookGuard hook_guard;
                ggml_ops_ext::ops_backend_lane_guard lane_guard(backend);
                for (int j = 0; j < n_timesteps; ++j) {
                    set_tensor(t_cond_in, t_cond_hosts[j].data(), t_cond_hosts[j].size() * sizeof(float));

                    copy_tensor(prompt_x_in, cond_mel_in);
                    if (!run_graph(gf_vel)) return false;
                    copy_tensor(vel_out, v_pos_in);

                    copy_tensor(zeros_mel_buf, cond_mel_in);
                    if (!run_graph(gf_vel)) return false;
                    copy_tensor(vel_out, v_neg_in);

                    if (!run_graph(gf_euler)) return false;
                    copy_tensor(x_next, x_in);
                }
                get_tensor(x_in, x_chunk_host.data(), x_chunk_host.size() * sizeof(float));
                if (!is_cpu) ggml_backend_synchronize(backend);
            }
        } else {
            // Path C: cache-dit (DBCache) 3-segment DiT graphs with separate CFG branch states.
            const int depth = estimator.num_blocks();

            nn::Context front_ctx(16 * 1024 * 1024);
            front_ctx.set_compute_policy(compute_policy);
            ggml_context* ctx_front = front_ctx.native_handle();
            ggml_tensor* trunk_out = estimator.trunk(
                front_ctx, x_in, cond_mel_in, text_embed_in, backend);
            ggml_tensor* x_f = estimator.run_blocks(
                front_ctx, trunk_out, t_cond_in, pos_in, 0, dbcache_fn, backend);
            if (!trunk_out || !x_f) return false;
            ggml_tensor* r_full = ggml_sub(ctx_front, x_f, trunk_out);
            ggml_tensor* r_sub = (ds > 1)
                ? ggml_cont(ctx_front, ggml_view_2d(
                      ctx_front, r_full, 1024, n_fd_frames,
                      r_full->nb[1] * static_cast<size_t>(ds), 0))
                : r_full;
            ggml_tensor* diff = ggml_abs(ctx_front, ggml_sub(ctx_front, r_sub, r_prev_in));
            ggml_tensor* prev_abs = ggml_abs(ctx_front, r_prev_in);
            if (fd_mask_in) {
                diff = ggml_mul(ctx_front, diff, ggml_repeat(ctx_front, fd_mask_in, diff));
                prev_abs = ggml_mul(ctx_front, prev_abs, ggml_repeat(ctx_front, fd_mask_in, prev_abs));
            }
            ggml_tensor* num_out = ggml_sum(ctx_front, diff);
            ggml_tensor* den_out = ggml_sum(ctx_front, prev_abs);
            ggml_set_output(x_f);
            ggml_set_output(r_sub);
            ggml_set_output(num_out);
            ggml_set_output(den_out);
            struct ggml_cgraph* gf_front = ggml_new_graph_custom(ctx_front, 16384, false);
            ggml_build_forward_expand(gf_front, x_f);
            ggml_build_forward_expand(gf_front, r_sub);
            ggml_build_forward_expand(gf_front, num_out);
            ggml_build_forward_expand(gf_front, den_out);
            gf_front->uid = next_graph_uid.fetch_add(1, std::memory_order_relaxed);
            nn::Executor front_exec(backend, workspace, compute_policy);
            front_exec.prepare(front_ctx, gf_front);
            front_ctx.materialize();

            nn::Context mid_ctx(20 * 1024 * 1024);
            mid_ctx.set_compute_policy(compute_policy);
            ggml_context* ctx_mid = mid_ctx.native_handle();
            ggml_tensor* x_m = estimator.run_blocks(
                mid_ctx, x_f_in, t_cond_in, pos_in, dbcache_fn, depth, backend);
            if (!x_m) return false;
            ggml_tensor* m_res_out = ggml_sub(ctx_mid, x_m, x_f_in);
            ggml_tensor* mid_vel_out = estimator.head(mid_ctx, x_m, t_cond_in, backend);
            if (!mid_vel_out) return false;
            ggml_set_output(m_res_out);
            ggml_set_output(mid_vel_out);
            struct ggml_cgraph* gf_mid = ggml_new_graph_custom(ctx_mid, 24576, false);
            ggml_build_forward_expand(gf_mid, m_res_out);
            ggml_build_forward_expand(gf_mid, mid_vel_out);
            gf_mid->uid = next_graph_uid.fetch_add(1, std::memory_order_relaxed);
            nn::Executor mid_exec(backend, nullptr, compute_policy);
            mid_exec.prepare(mid_ctx, gf_mid);
            mid_ctx.materialize();

            nn::Context hit_ctx(4 * 1024 * 1024);
            hit_ctx.set_compute_policy(compute_policy);
            ggml_context* ctx_hit = hit_ctx.native_handle();
            ggml_tensor* x_mid = ggml_add(ctx_hit, x_f_in, m_res_in);
            ggml_tensor* hit_vel_out = estimator.head(hit_ctx, x_mid, t_cond_in, backend);
            if (!hit_vel_out) return false;
            ggml_set_output(hit_vel_out);
            struct ggml_cgraph* gf_hit = ggml_new_graph_custom(ctx_hit, 4096, false);
            ggml_build_forward_expand(gf_hit, hit_vel_out);
            gf_hit->uid = next_graph_uid.fetch_add(1, std::memory_order_relaxed);
            nn::Executor hit_exec(backend, nullptr, compute_policy);
            hit_exec.prepare(hit_ctx, gf_hit);
            hit_ctx.materialize();

            nn::Context euler_ctx(4 * 1024 * 1024);
            euler_ctx.set_compute_policy(compute_policy);
            ggml_context* ctx_euler = euler_ctx.native_handle();
            ggml_tensor* v_final = use_cfg
                ? ggml_add(ctx_euler, v_pos_in, ggml_scale(ctx_euler, ggml_sub(ctx_euler, v_pos_in, v_neg_in), cfg_rate))
                : v_pos_in;
            ggml_tensor* x_next = ggml_add(ctx_euler, x_in, ggml_scale(ctx_euler, v_final, dt));
            x_next = ggml_mul(ctx_euler, x_next, ggml_repeat(ctx_euler, prompt_mask_in, x_next));
            ggml_set_output(x_next);
            struct ggml_cgraph* gf_euler = ggml_new_graph_custom(ctx_euler, 4096, false);
            ggml_build_forward_expand(gf_euler, x_next);
            gf_euler->uid = next_graph_uid.fetch_add(1, std::memory_order_relaxed);
            nn::Executor euler_exec(backend, nullptr, compute_policy);
            euler_exec.prepare(euler_ctx, gf_euler);
            euler_ctx.materialize();

            DBCacheBranchState branches[2];
            {
                OpsHookGuard hook_guard;
                ggml_ops_ext::ops_backend_lane_guard lane_guard(backend);
                ggml_tensor* cond_src[2] = {prompt_x_in, zeros_mel_buf};
                ggml_tensor* vel_dst[2] = {v_pos_in, v_neg_in};

                for (int j = 0; j < n_timesteps; ++j) {
                    set_tensor(t_cond_in, t_cond_hosts[j].data(), t_cond_hosts[j].size() * sizeof(float));

                    for (int b = 0; b < n_branches; ++b) {
                        copy_tensor(cond_src[b], cond_mel_in);
                        copy_tensor(r_prev_buf[b], r_prev_in);
                        if (!run_graph(gf_front)) return false;

                        float num_val = 0.0f;
                        float den_val = 0.0f;
                        get_tensor(num_out, &num_val, sizeof(float));
                        get_tensor(den_out, &den_val, sizeof(float));
                        if (!is_cpu) ggml_backend_synchronize(backend);

                        const float fd = branches[b].valid ? (num_val / (den_val + 1e-6f)) : -1.0f;
                        copy_tensor(x_f, x_f_in);

                        if (branches[b].can_cache(j, fd, eff_dbcache)) {
                            copy_tensor(m_res_buf[b], m_res_in);
                            if (!run_graph(gf_hit)) return false;
                            copy_tensor(hit_vel_out, vel_dst[b]);
                        } else {
                            copy_tensor(r_sub, r_prev_buf[b]);
                            if (!run_graph(gf_mid)) return false;
                            copy_tensor(m_res_out, m_res_buf[b]);
                            copy_tensor(mid_vel_out, vel_dst[b]);
                            branches[b].record_miss();
                        }
                    }

                    if (!run_graph(gf_euler)) return false;
                    copy_tensor(x_next, x_in);
                }
                get_tensor(x_in, x_chunk_host.data(), x_chunk_host.size() * sizeof(float));
                if (!is_cpu) ggml_backend_synchronize(backend);
            }

            if (eff_dbcache.trace) {
                std::cout << "[VITS-DBCache] chunk=" << chunk_idx
                          << " steps=" << n_timesteps
                          << " fn=" << dbcache_fn
                          << " ds=" << ds
                          << " pos=" << branches[0].hits << "/" << (branches[0].hits + branches[0].misses);
                if (use_cfg) {
                    std::cout << " neg=" << branches[1].hits << "/" << (branches[1].hits + branches[1].misses);
                }
                std::cout << std::endl;
            }
        }

        const size_t offset = static_cast<size_t>(cur_prompt_len * mel_channels);
        const size_t copy_elems = static_cast<size_t>(cur_len * mel_channels);
        all_chunks_host.insert(
            all_chunks_host.end(),
            x_chunk_host.begin() + offset,
            x_chunk_host.begin() + offset + copy_elems);

        if (idx + cur_len < target_len && prompt_len > 0) {
            const int next_prompt_len = std::min(prompt_len, static_cast<int>(cur_len));
            const size_t mel_tail = static_cast<size_t>((cur_len - next_prompt_len) * mel_channels);
            rolling_mel_host.assign(
                x_chunk_host.begin() + offset + mel_tail,
                x_chunk_host.begin() + offset + copy_elems);
            const size_t fea_tail = static_cast<size_t>((idx + cur_len - next_prompt_len) * 512);
            const size_t fea_end = static_cast<size_t>((idx + cur_len) * 512);
            rolling_fea_host.assign(
                cond_text_host.begin() + fea_tail,
                cond_text_host.begin() + fea_end);
        }
    }

    // Stage 3: Denormalize target Mel and run BigVGAN / HiFi-GAN vocoder.
    {
        nn::Context stage3_ctx(32 * 1024 * 1024);
        stage3_ctx.set_compute_policy(compute_policy);
        ggml_context* ctx3 = stage3_ctx.native_handle();
        auto* chunks_in = stage3_ctx.input<float>(
            "vits.cfm.all_chunks", {mel_channels, target_len}, nn::data::borrow(all_chunks_host));
        auto* ge_in = stage3_ctx.input<float>(
            "vits.cfm.ge", {ge_ne0, ge_ne1}, nn::data::borrow(ge_host));
        struct ggml_tensor* target_mel = nn::F::add_scalar(
            ctx3, ggml_scale(ctx3, nn::F::add_scalar(ctx3, chunks_in, 1.0f), 7.0f), -12.0f);
        struct ggml_tensor* synth_audio = generator->forward(stage3_ctx, target_mel, ge_in, backend);
        if (!synth_audio) return false;

        struct ggml_cgraph* gf3 = ggml_new_graph_custom(ctx3, 65536, false);
        ggml_build_forward_expand(gf3, synth_audio);

        nn::Executor exec3(backend, workspace, compute_policy);
        exec3.prepare(stage3_ctx, gf3);
        exec3.compute(stage3_ctx, gf3);

        const int64_t out_samples = ggml_nelements(synth_audio);
        out_audio.resize(static_cast<size_t>(out_samples));
        ggml_backend_tensor_get(synth_audio, out_audio.data(), 0, out_audio.size() * sizeof(float));
    }
    return true;
}

} // namespace gpt_sovits
