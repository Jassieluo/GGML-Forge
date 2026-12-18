#include "providers/gpt_sovits/models/vits/vits.h"
#include "ops/ops.h"
#include "runtime/executor.h"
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

tensor::Tensor conv1d_tc(nn::Conv1d& conv, tensor::Context& context, const tensor::Tensor& x_tc) {
    return conv.forward(context, x_tc.transpose(0, 1).contiguous()).transpose(0, 1).contiguous();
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

tensor::Tensor VITSModelCFM::forward_from_latent(
    tensor::Context& context,
    const tensor::Tensor& latent,
    const tensor::Tensor& speaker_embedding,
    VITSRunState& state
) {
    (void)state;
    return generator->forward(context, latent, speaker_embedding);
}

tensor::Tensor VITSModelCFM::condition_features(
    tensor::Context& context,
    const tensor::Tensor& semantic_features,
    const tensor::Tensor& speaker_embedding
) {
    if (!semantic_features.defined()) return {};
    ggml_context* ctx = context.native_handle();
    tensor::Tensor features = conv1d_tc(bridge_projection, context, semantic_features);
    ggml_tensor* lrelu = ggml_leaky_relu(ctx, features.as_ggml_2d(), 0.01f, false);
    features = tensor::Tensor::from_ggml(context, lrelu, features.shape());
    const double scale = profile.feature_rate_scale;
    const int64_t target_length = static_cast<int64_t>(semantic_features.size(0) * scale);
    features = nn::F::interpolate_nearest(context, features, target_length, scale);
    return wns1.forward(context, features, speaker_embedding);
}

FlowMatchingInputs VITSModelCFM::prepare_inputs(
    tensor::Context& context,
    int T_mel,
    int cur_len,
    int prompt_len,
    const tensor::Tensor& prompt_mel_tensor,
    std::mt19937& gen
) {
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
    tensor::Tensor x = context.constant<float>(
        "vits.cfm.noise", {T_mel, mel_channels}, x_host);

    // Construct prompt_x
    tensor::Tensor prompt_x;
    if (prompt_len > 0 && prompt_mel_tensor.defined()) {
        tensor::Tensor tail = context.zeros<float>("vits.cfm.prompt_tail", {cur_len, mel_channels});
        prompt_x = tensor::Tensor::cat({prompt_mel_tensor, tail}, 0);
    } else {
        prompt_x = context.zeros<float>("vits.cfm.prompt", {T_mel, mel_channels});
    }

    // Construct prompt_mask
    std::vector<float> mask_host(static_cast<size_t>(T_mel), 1.0f);
    for (int t = 0; t < prompt_len; ++t) {
        mask_host[static_cast<size_t>(t)] = 0.0f;
    }
    tensor::Tensor prompt_mask = context.constant<float>(
        "vits.cfm.prompt_mask", {T_mel, 1}, mask_host);

    // Construct pos_tensor for RoPE
    std::vector<int32_t> pos_host(static_cast<size_t>(T_mel));
    for (int i = 0; i < T_mel; ++i) pos_host[static_cast<size_t>(i)] = i;
    tensor::Tensor pos_tensor = context.constant<int32_t>(
        "vits.cfm.position", {T_mel}, pos_host);

    FlowMatchingInputs inputs;
    inputs.x = x;
    inputs.prompt_x = prompt_x;
    inputs.prompt_mask = prompt_mask;
    inputs.pos_tensor = pos_tensor;
    return inputs;
}

tensor::Tensor VITSModelCFM::integrate(
    tensor::Context& context,
    const FlowMatchingInputs& inputs,
    const tensor::Tensor& text_embed
) {
    int n_timesteps = this->cfm_steps;
    if (n_timesteps < 1) {
        n_timesteps = profile.default_inference_steps > 0 ? profile.default_inference_steps : 8;
    }
    const float dt = 1.0f / n_timesteps;
    const float cfg_rate = (this->cfm_cfg_rate >= 0.0f) ? this->cfm_cfg_rate : profile.default_cfg_rate;
    const bool use_cfg = cfg_rate > 1e-5f;
    tensor::Tensor x = inputs.x;

    // Precompute static timestep embeddings (TS optimization)
    tensor::Tensor d_emb = estimator.has_step_embedding()
        ? estimator.embed_delta(context, dt)
        : tensor::Tensor{};
    std::vector<tensor::Tensor> t_cond_list(static_cast<size_t>(n_timesteps));
    for (int j = 0; j < n_timesteps; ++j) {
        const float t_val = std::max(0.0f, std::min(1.0f, static_cast<float>(j) * dt));
        tensor::Tensor t_emb = estimator.embed_time(context, t_val);
        t_cond_list[static_cast<size_t>(j)] = d_emb.defined() ? (t_emb + d_emb) : t_emb;
    }

    tensor::Tensor zero_prompt;
    if (use_cfg) {
        zero_prompt = context.zeros<float>("vits.cfm.zero_prompt", {x.size(0), x.size(1)});
    }

    for (int j = 0; j < n_timesteps; ++j) {
        tensor::Tensor v_pred = estimator.velocity(
            context, x, inputs.prompt_x, t_cond_list[static_cast<size_t>(j)],
            text_embed, inputs.pos_tensor);
        if (use_cfg) {
            tensor::Tensor v_neg = estimator.velocity(
                context, x, zero_prompt, t_cond_list[static_cast<size_t>(j)],
                text_embed, inputs.pos_tensor);
            v_pred = v_pred + (v_pred - v_neg) * cfg_rate;
        }
        x = (x + v_pred * dt) * inputs.prompt_mask;
    }
    if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-CFM Debug] Completed ODE Euler loop" << std::endl;
    return x;
}

tensor::Tensor VITSModelCFM::forward(
    tensor::Context& context,
    const tensor::Tensor& phone_ids,
    const tensor::Tensor& phone_lengths,
    const tensor::Tensor& word2ph,
    const tensor::Tensor& bert_features,
    const tensor::Tensor& prompt_semantics,
    const tensor::Tensor& refer_audio,
    VITSRunState& state,
    float speed
) {
    (void)phone_lengths;
    (void)word2ph;
    (void)bert_features;
    EncodeResult res = encode_semantic_base(context, phone_ids, prompt_semantics, refer_audio);
    tensor::Tensor y2 = res.y2;
    tensor::Tensor ge = res.ge;
    int T_y = res.T_y;

    if (!y2.defined()) {
        return {};
    }

    // Bridge projection: 192 -> 512
    if (speed > 0.0f && speed != 1.0f) {
        const int64_t speed_adjusted_len = static_cast<int64_t>(T_y / speed) + 1;
        y2 = nn::F::interpolate_linear(context, y2, speed_adjusted_len);
        if (!y2.defined()) {
            return {};
        }
        T_y = static_cast<int>(speed_adjusted_len);
    }

    tensor::Tensor cond_text = condition_features(context, y2, ge);
    if (!cond_text.defined()) return {};
    const int64_t target_len = cond_text.size(0);

    int prompt_len = 0;
    int prompt_start = 0;
    const int mel_channels = profile.prompt_mel_channels > 0 ? profile.prompt_mel_channels : 100;
    int mel_frames = !state.prompt_mel.empty()
        ? static_cast<int>(state.prompt_mel.size() / mel_channels) : 0;
    int fea_ref_frames = !state.prompt_features.empty() ? static_cast<int>(state.prompt_features.size() / 512) : 0;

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

    tensor::Tensor orig_fea_ref;
    tensor::Tensor orig_prompt_mel;
    tensor::Tensor rolling_fea_ref;
    tensor::Tensor rolling_prompt_mel;
    if (prompt_len > 0) {
        const float* sliced_fea_ptr = state.prompt_features.data() + prompt_start * 512;
        orig_fea_ref = context.constant<float>(
            "vits.cfm.prompt_features", {prompt_len, 512},
            sliced_fea_ptr, static_cast<size_t>(512 * prompt_len));
        const float* sliced_mel_ptr = state.prompt_mel.data() + prompt_start * mel_channels;
        orig_prompt_mel = context.constant<float>(
            "vits.cfm.prompt_init", {prompt_len, mel_channels},
            sliced_mel_ptr, static_cast<size_t>(mel_channels * prompt_len));
        rolling_fea_ref = orig_fea_ref;
        rolling_prompt_mel = orig_prompt_mel;
    }

    tensor::Tensor all_chunks;
    for (int64_t idx = 0; idx < target_len; idx += chunk_len) {
        const int64_t cur_len = std::min<int64_t>(chunk_len, target_len - idx);
        tensor::Tensor cond_chunk = (idx == 0 && cur_len == target_len)
            ? cond_text
            : cond_text.slice(0, idx, idx + cur_len).contiguous();

        tensor::Tensor chunk_fea_ref = rolling_fea_ref;
        tensor::Tensor chunk_prompt_mel = rolling_prompt_mel;
        if (is_v5 && idx > 0 && prompt_len > 0 && orig_fea_ref.defined() && orig_prompt_mel.defined() &&
            rolling_fea_ref.defined() && rolling_prompt_mel.defined()) {
            const int tail = std::min({
                32, prompt_len,
                static_cast<int>(rolling_prompt_mel.size(0)),
                static_cast<int>(rolling_fea_ref.size(0))
            });
            const int prefix = prompt_len - tail;
            if (prefix > 0 && tail > 0) {
                tensor::Tensor mel_prefix = orig_prompt_mel.slice(0, 0, prefix).contiguous();
                const int64_t roll_mel_len = rolling_prompt_mel.size(0);
                tensor::Tensor mel_tail = rolling_prompt_mel.slice(0, roll_mel_len - tail, roll_mel_len).contiguous();
                chunk_prompt_mel = tensor::Tensor::cat({mel_prefix, mel_tail}, 0);

                tensor::Tensor fea_prefix = orig_fea_ref.slice(0, 0, prefix).contiguous();
                const int64_t roll_fea_len = rolling_fea_ref.size(0);
                tensor::Tensor fea_tail = rolling_fea_ref.slice(0, roll_fea_len - tail, roll_fea_len).contiguous();
                chunk_fea_ref = tensor::Tensor::cat({fea_prefix, fea_tail}, 0);
            } else if (prefix == 0 && tail > 0) {
                chunk_prompt_mel = rolling_prompt_mel;
                chunk_fea_ref = rolling_fea_ref;
            } else {
                chunk_prompt_mel = orig_prompt_mel;
                chunk_fea_ref = orig_fea_ref;
            }
        }

        const int cur_prompt_len = chunk_fea_ref.defined() ? static_cast<int>(chunk_fea_ref.size(0)) : 0;
        const int T_mel = cur_prompt_len + static_cast<int>(cur_len);

        tensor::Tensor cond_padded = cur_prompt_len > 0
            ? tensor::Tensor::cat({chunk_fea_ref, cond_chunk}, 0)
            : cond_chunk;
        tensor::Tensor text_embed = estimator.encode_text(context, cond_padded, T_mel);
        FlowMatchingInputs inputs = prepare_inputs(
            context, T_mel, static_cast<int>(cur_len), cur_prompt_len, chunk_prompt_mel, gen);
        tensor::Tensor x_chunk = integrate(context, inputs, text_embed);
        tensor::Tensor res_chunk = cur_prompt_len > 0
            ? x_chunk.slice(0, cur_prompt_len, cur_prompt_len + cur_len).contiguous()
            : x_chunk;

        all_chunks = all_chunks.defined() ? tensor::Tensor::cat({all_chunks, res_chunk}, 0) : res_chunk;

        if (idx + cur_len < target_len && prompt_len > 0) {
            const int next_prompt_len = std::min(prompt_len, static_cast<int>(cur_len));
            rolling_prompt_mel = res_chunk.slice(0, cur_len - next_prompt_len, cur_len).contiguous();
            rolling_fea_ref = cond_chunk.slice(0, cur_len - next_prompt_len, cur_len).contiguous();
        }
    }

    // Denormalize Mel spectrogram back to linear range: (x + 1)/2 * 14 - 12
    tensor::Tensor target_mel = (all_chunks + 1.0f) * 7.0f - 12.0f;

    // Feed to final BigVGAN / HiFi-GAN generator vocoder
    if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-CFM Debug] Running Final Generator Vocoder" << std::endl;
    return generator->forward(context, target_mel, ge);
}

bool VITSModelCFM::synthesize_staged(
    const std::vector<int32_t>& target_phone_ids,
    const std::vector<int32_t>& pred_semantics,
    const std::vector<float>& speaker_embedding,
    VITSRunState& state,
    float speed,
    ggml_backend_t backend,
    runtime::Workspace* workspace,
    std::vector<float>& out_audio
) {
    if (!backend || target_phone_ids.empty() || pred_semantics.empty() || speaker_embedding.empty()) {
        return false;
    }

    const runtime::ComputePolicy compute_policy = runtime::ComputePolicy::for_backend(backend);

    // Stage 1: Semantic encoding, optional speed resampling, and wns1 conditioning.
    std::vector<float> cond_text_host;
    std::vector<float> ge_host;
    int64_t cond_dim = 0;
    int64_t target_len = 0;
    int64_t ge_ne0 = 0;
    int64_t ge_ne1 = 0;
    {
        tensor::Context stage1_ctx(backend, compute_policy);
        tensor::Tensor phone_tensor = stage1_ctx.input<int32_t>(
            "target_phone_ids", {static_cast<int64_t>(target_phone_ids.size())});
        tensor::Tensor sem_tensor = stage1_ctx.input<int32_t>(
            "pred_semantics", {static_cast<int64_t>(pred_semantics.size())});
        tensor::Tensor ge_in_tensor = stage1_ctx.input<float>(
            "speaker_embedding", {1, static_cast<int64_t>(speaker_embedding.size())});

        EncodeResult res = encode_semantic_base(stage1_ctx, phone_tensor, sem_tensor, ge_in_tensor);
        tensor::Tensor y2 = res.y2;
        tensor::Tensor ge = res.ge;
        if (!y2.defined() || !ge.defined()) return false;

        if (speed > 0.0f && speed != 1.0f) {
            const int64_t speed_adjusted_len = static_cast<int64_t>(res.T_y / speed) + 1;
            y2 = nn::F::interpolate_linear(stage1_ctx, y2, speed_adjusted_len);
            if (!y2.defined()) return false;
        }

        tensor::Tensor cond_text = condition_features(stage1_ctx, y2, ge);
        if (!cond_text.defined()) return false;

        runtime::Executor exec1(backend, workspace, compute_policy);
        runtime::Graph gf1 = exec1.build(
            stage1_ctx, std::vector<tensor::Tensor>{cond_text, ge});
        gf1.set_input<int32_t>(phone_tensor, target_phone_ids);
        gf1.set_input<int32_t>(sem_tensor, pred_semantics);
        gf1.set_input<float>(ge_in_tensor, speaker_embedding);
        gf1.run();

        target_len = cond_text.size(0);
        cond_dim = cond_text.size(1);
        ge_ne1 = ge.size(0);
        ge_ne0 = ge.size(1);
        cond_text_host.resize(static_cast<size_t>(cond_dim * target_len));
        ge_host.resize(static_cast<size_t>(ge_ne0 * ge_ne1));
        gf1.read_output<float>(cond_text, cond_text_host.data(), cond_text_host.size());
        gf1.read_output<float>(ge, ge_host.data(), ge_host.size());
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
        std::vector<std::vector<float>> t_cond_hosts(static_cast<size_t>(n_timesteps));
        int64_t tc_ne0 = 0;
        {
            tensor::Context prep_ctx(backend, compute_policy);
            tensor::Tensor cond_in = prep_ctx.input<float>(
                "vits.cfm.cond_padded", {T_mel, cond_dim});
            tensor::Tensor text_embed = estimator.encode_text(prep_ctx, cond_in, T_mel);
            tensor::Tensor d_emb = estimator.has_step_embedding()
                ? estimator.embed_delta(prep_ctx, dt)
                : tensor::Tensor{};
            std::vector<tensor::Tensor> t_cond_list(static_cast<size_t>(n_timesteps));
            for (int j = 0; j < n_timesteps; ++j) {
                const float t_val = std::max(0.0f, std::min(1.0f, static_cast<float>(j) * dt));
                tensor::Tensor t_emb = estimator.embed_time(prep_ctx, t_val);
                t_cond_list[static_cast<size_t>(j)] = d_emb.defined() ? (t_emb + d_emb) : t_emb;
            }

            std::vector<tensor::Tensor> prep_outputs;
            prep_outputs.reserve(static_cast<size_t>(n_timesteps) + 1);
            prep_outputs.push_back(text_embed);
            for (const tensor::Tensor& tc : t_cond_list) {
                prep_outputs.push_back(tc);
            }

            runtime::Executor prep_exec(backend, workspace, compute_policy);
            runtime::Graph gf_prep = prep_exec.build(prep_ctx, prep_outputs);
            gf_prep.set_input<float>(cond_in, cond_padded_host);
            gf_prep.run();

            te_ne1 = text_embed.size(0);
            te_ne0 = text_embed.size(1);
            text_embed_host.resize(static_cast<size_t>(te_ne0 * te_ne1));
            gf_prep.read_output<float>(text_embed, text_embed_host.data(), text_embed_host.size());

            tc_ne0 = t_cond_list[0].numel();
            for (int j = 0; j < n_timesteps; ++j) {
                t_cond_hosts[static_cast<size_t>(j)].resize(static_cast<size_t>(tc_ne0));
                gf_prep.read_output<float>(
                    t_cond_list[static_cast<size_t>(j)],
                    t_cond_hosts[static_cast<size_t>(j)].data(),
                    t_cond_hosts[static_cast<size_t>(j)].size());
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
        ggml_tensor* t_cond_in = ggml_new_tensor_1d(input_ctx.get(), GGML_TYPE_F32, tc_ne0);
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

        const runtime::BuildOptions persistent_opts{.persistent = true, .enable_pinned_staging = false};

        if (dbcache_fn == 0 && !use_cfg) {
            // Fast path A: 1-step graph replayed across all steps.
            tensor::Context step_ctx(backend, compute_policy);
            tensor::Tensor v_pred = estimator.velocity(
                step_ctx,
                step_ctx.wrap(x_in, {T_mel, mel_channels}),
                step_ctx.wrap(prompt_x_in, {T_mel, mel_channels}),
                step_ctx.wrap(t_cond_in, {tc_ne0}),
                step_ctx.wrap(text_embed_in, {T_mel, te_ne0}),
                step_ctx.wrap(pos_in, {T_mel}));
            if (!v_pred.defined()) return false;
            tensor::Tensor x_next = ((step_ctx.wrap(x_in, {T_mel, mel_channels}) + v_pred * dt) *
                step_ctx.wrap(prompt_mask_in, {T_mel, 1})).contiguous();

            runtime::Executor step_exec(backend, nullptr, compute_policy);
            runtime::Graph gf_step = step_exec.build(step_ctx, x_next, persistent_opts);

            {
                ggml_ops_ext::ops_backend_lane_guard lane_guard(backend);
                for (int j = 0; j < n_timesteps; ++j) {
                    set_tensor(
                        t_cond_in,
                        t_cond_hosts[static_cast<size_t>(j)].data(),
                        t_cond_hosts[static_cast<size_t>(j)].size() * sizeof(float));
                    if (!run_graph(gf_step.raw_graph())) return false;
                    copy_tensor(x_next.raw(), x_in);
                }
                get_tensor(x_in, x_chunk_host.data(), x_chunk_host.size() * sizeof(float));
                if (!is_cpu) ggml_backend_synchronize(backend);
            }
        } else if (dbcache_fn == 0 && use_cfg) {
            // Path B: CFG velocity graph + Euler update graph (disjoint allocators for CUDA Graph reuse).
            tensor::Context vel_ctx(backend, compute_policy);
            tensor::Tensor vel_out = estimator.velocity(
                vel_ctx,
                vel_ctx.wrap(x_in, {T_mel, mel_channels}),
                vel_ctx.wrap(cond_mel_in, {T_mel, mel_channels}),
                vel_ctx.wrap(t_cond_in, {tc_ne0}),
                vel_ctx.wrap(text_embed_in, {T_mel, te_ne0}),
                vel_ctx.wrap(pos_in, {T_mel}));
            if (!vel_out.defined()) return false;
            runtime::Executor vel_exec(backend, nullptr, compute_policy);
            runtime::Graph gf_vel = vel_exec.build(vel_ctx, vel_out, persistent_opts);

            tensor::Context euler_ctx(backend, compute_policy);
            tensor::Tensor v_pos_t = euler_ctx.wrap(v_pos_in, {T_mel, mel_channels});
            tensor::Tensor v_neg_t = euler_ctx.wrap(v_neg_in, {T_mel, mel_channels});
            tensor::Tensor x_in_t = euler_ctx.wrap(x_in, {T_mel, mel_channels});
            tensor::Tensor mask_t = euler_ctx.wrap(prompt_mask_in, {T_mel, 1});
            tensor::Tensor v_cfg = v_pos_t + (v_pos_t - v_neg_t) * cfg_rate;
            tensor::Tensor x_next = ((x_in_t + v_cfg * dt) * mask_t).contiguous();
            runtime::Executor euler_exec(backend, nullptr, compute_policy);
            runtime::Graph gf_euler = euler_exec.build(euler_ctx, x_next, persistent_opts);

            {
                ggml_ops_ext::ops_backend_lane_guard lane_guard(backend);
                for (int j = 0; j < n_timesteps; ++j) {
                    set_tensor(
                        t_cond_in,
                        t_cond_hosts[static_cast<size_t>(j)].data(),
                        t_cond_hosts[static_cast<size_t>(j)].size() * sizeof(float));

                    copy_tensor(prompt_x_in, cond_mel_in);
                    if (!run_graph(gf_vel.raw_graph())) return false;
                    copy_tensor(vel_out.raw(), v_pos_in);

                    copy_tensor(zeros_mel_buf, cond_mel_in);
                    if (!run_graph(gf_vel.raw_graph())) return false;
                    copy_tensor(vel_out.raw(), v_neg_in);

                    if (!run_graph(gf_euler.raw_graph())) return false;
                    copy_tensor(x_next.raw(), x_in);
                }
                get_tensor(x_in, x_chunk_host.data(), x_chunk_host.size() * sizeof(float));
                if (!is_cpu) ggml_backend_synchronize(backend);
            }
        } else {
            // Path C: cache-dit (DBCache) 3-segment DiT graphs with separate CFG branch states.
            const int depth = estimator.num_blocks();

            tensor::Context front_ctx(backend, compute_policy);
            ggml_context* ctx_front = front_ctx.native_handle();
            tensor::Tensor trunk_out = estimator.trunk(
                front_ctx,
                front_ctx.wrap(x_in, {T_mel, mel_channels}),
                front_ctx.wrap(cond_mel_in, {T_mel, mel_channels}),
                front_ctx.wrap(text_embed_in, {T_mel, te_ne0}));
            tensor::Tensor x_f = estimator.run_blocks(
                front_ctx,
                trunk_out,
                front_ctx.wrap(t_cond_in, {tc_ne0}),
                front_ctx.wrap(pos_in, {T_mel}),
                0, dbcache_fn);
            if (!trunk_out.defined() || !x_f.defined()) return false;
            tensor::Tensor r_full = x_f - trunk_out;
            ggml_tensor* r_full_raw = r_full.as_ggml_2d();
            ggml_tensor* r_sub_raw = (ds > 1)
                ? ggml_cont(ctx_front, ggml_view_2d(
                      ctx_front, r_full_raw, 1024, n_fd_frames,
                      r_full_raw->nb[1] * static_cast<size_t>(ds), 0))
                : r_full_raw;
            ggml_tensor* diff = ggml_abs(ctx_front, ggml_sub(ctx_front, r_sub_raw, r_prev_in));
            ggml_tensor* prev_abs = ggml_abs(ctx_front, r_prev_in);
            if (fd_mask_in) {
                diff = ggml_mul(ctx_front, diff, ggml_repeat(ctx_front, fd_mask_in, diff));
                prev_abs = ggml_mul(ctx_front, prev_abs, ggml_repeat(ctx_front, fd_mask_in, prev_abs));
            }
            ggml_tensor* num_out = ggml_sum(ctx_front, diff);
            ggml_tensor* den_out = ggml_sum(ctx_front, prev_abs);
            tensor::Tensor r_sub_t = tensor::Tensor::from_ggml(front_ctx, r_sub_raw, {n_fd_frames, 1024});
            tensor::Tensor num_out_t = tensor::Tensor::from_ggml(front_ctx, num_out, {1});
            tensor::Tensor den_out_t = tensor::Tensor::from_ggml(front_ctx, den_out, {1});
            runtime::Executor front_exec(backend, nullptr, compute_policy);
            runtime::Graph gf_front = front_exec.build(
                front_ctx,
                std::vector<tensor::Tensor>{x_f, r_sub_t, num_out_t, den_out_t},
                persistent_opts);

            tensor::Context mid_ctx(backend, compute_policy);
            tensor::Tensor mid_x_f_t = mid_ctx.wrap(x_f_in, {T_mel, 1024});
            tensor::Tensor mid_t_cond_t = mid_ctx.wrap(t_cond_in, {tc_ne0});
            tensor::Tensor x_m = estimator.run_blocks(
                mid_ctx, mid_x_f_t, mid_t_cond_t, mid_ctx.wrap(pos_in, {T_mel}), dbcache_fn, depth);
            if (!x_m.defined()) return false;
            tensor::Tensor m_res_out = (x_m - mid_x_f_t).contiguous();
            tensor::Tensor mid_vel_out = estimator.head(mid_ctx, x_m, mid_t_cond_t);
            if (!mid_vel_out.defined()) return false;
            runtime::Executor mid_exec(backend, nullptr, compute_policy);
            runtime::Graph gf_mid = mid_exec.build(
                mid_ctx,
                std::vector<tensor::Tensor>{m_res_out, mid_vel_out},
                persistent_opts);

            tensor::Context hit_ctx(backend, compute_policy);
            tensor::Tensor x_mid = hit_ctx.wrap(x_f_in, {T_mel, 1024}) + hit_ctx.wrap(m_res_in, {T_mel, 1024});
            tensor::Tensor hit_vel_out = estimator.head(
                hit_ctx, x_mid, hit_ctx.wrap(t_cond_in, {tc_ne0}));
            if (!hit_vel_out.defined()) return false;
            runtime::Executor hit_exec(backend, nullptr, compute_policy);
            runtime::Graph gf_hit = hit_exec.build(hit_ctx, hit_vel_out, persistent_opts);

            tensor::Context euler_ctx(backend, compute_policy);
            tensor::Tensor v_pos_t = euler_ctx.wrap(v_pos_in, {T_mel, mel_channels});
            tensor::Tensor v_final = use_cfg
                ? (v_pos_t + (v_pos_t - euler_ctx.wrap(v_neg_in, {T_mel, mel_channels})) * cfg_rate)
                : v_pos_t;
            tensor::Tensor x_next = ((euler_ctx.wrap(x_in, {T_mel, mel_channels}) + v_final * dt) *
                euler_ctx.wrap(prompt_mask_in, {T_mel, 1})).contiguous();
            runtime::Executor euler_exec(backend, nullptr, compute_policy);
            runtime::Graph gf_euler = euler_exec.build(euler_ctx, x_next, persistent_opts);

            DBCacheBranchState branches[2];
            {
                ggml_ops_ext::ops_backend_lane_guard lane_guard(backend);
                ggml_tensor* cond_src[2] = {prompt_x_in, zeros_mel_buf};
                ggml_tensor* vel_dst[2] = {v_pos_in, v_neg_in};

                for (int j = 0; j < n_timesteps; ++j) {
                    set_tensor(
                        t_cond_in,
                        t_cond_hosts[static_cast<size_t>(j)].data(),
                        t_cond_hosts[static_cast<size_t>(j)].size() * sizeof(float));

                    for (int b = 0; b < n_branches; ++b) {
                        copy_tensor(cond_src[b], cond_mel_in);
                        copy_tensor(r_prev_buf[b], r_prev_in);
                        if (!run_graph(gf_front.raw_graph())) return false;

                        float num_val = 0.0f;
                        float den_val = 0.0f;
                        get_tensor(num_out, &num_val, sizeof(float));
                        get_tensor(den_out, &den_val, sizeof(float));
                        if (!is_cpu) ggml_backend_synchronize(backend);

                        const float fd = branches[b].valid ? (num_val / (den_val + 1e-6f)) : -1.0f;
                        copy_tensor(x_f.raw(), x_f_in);

                        if (branches[b].can_cache(j, fd, eff_dbcache)) {
                            copy_tensor(m_res_buf[b], m_res_in);
                            if (!run_graph(gf_hit.raw_graph())) return false;
                            copy_tensor(hit_vel_out.raw(), vel_dst[b]);
                        } else {
                            copy_tensor(r_sub_raw, r_prev_buf[b]);
                            if (!run_graph(gf_mid.raw_graph())) return false;
                            copy_tensor(m_res_out.raw(), m_res_buf[b]);
                            copy_tensor(mid_vel_out.raw(), vel_dst[b]);
                            branches[b].record_miss();
                        }
                    }

                    if (!run_graph(gf_euler.raw_graph())) return false;
                    copy_tensor(x_next.raw(), x_in);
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
        tensor::Context stage3_ctx(backend, compute_policy);
        tensor::Tensor chunks_in = stage3_ctx.input<float>(
            "vits.cfm.all_chunks", {target_len, mel_channels});
        tensor::Tensor ge_in = stage3_ctx.input<float>(
            "vits.cfm.ge", {1, ge_ne0});
        tensor::Tensor target_mel = (chunks_in + 1.0f) * 7.0f - 12.0f;
        tensor::Tensor synth_audio = generator->forward(stage3_ctx, target_mel, ge_in);
        if (!synth_audio.defined()) return false;

        runtime::Executor exec3(backend, workspace, compute_policy);
        runtime::Graph gf3 = exec3.build(stage3_ctx, synth_audio);
        gf3.set_input<float>(chunks_in, all_chunks_host);
        gf3.set_input<float>(ge_in, ge_host);
        gf3.run();

        const int64_t out_samples = synth_audio.numel();
        out_audio.resize(static_cast<size_t>(out_samples));
        gf3.read_output<float>(synth_audio, out_audio.data(), out_audio.size());
    }
    return true;
}

} // namespace gpt_sovits
