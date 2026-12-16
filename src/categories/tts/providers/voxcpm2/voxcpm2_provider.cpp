#include "providers/voxcpm2/provider.h"

#include "audio/resample.h"
#include "providers/voxcpm2/frontend/spm_bpe_tokenizer.h"
#include "providers/voxcpm2/models/audio_vae_v2.h"
#include "providers/voxcpm2/models/voxcpm2_lm.h"
#include "ops/cpu.h"
#include "ops/ops.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace tts::voxcpm2_provider {
namespace {

ggml_backend_t init_backend_for_device(const std::string& requested, uint32_t n_threads) {
    std::string name = requested.empty() ? "auto" : requested;
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });

    ggml_backend_dev_t dev = nullptr;
    const size_t n_devs = ggml_backend_dev_count();
    if (lower == "cpu") {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    } else if (lower == "auto") {
        for (size_t i = 0; i < n_devs; ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                dev = d;
                break;
            }
        }
        if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    } else {
        dev = ggml_backend_dev_by_name(name.c_str());
        if (!dev) {
            for (size_t i = 0; i < n_devs; ++i) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                if (!d) continue;
                std::string dname = ggml_backend_dev_name(d);
                std::string dlower = dname;
                std::transform(dlower.begin(), dlower.end(), dlower.begin(), [](unsigned char c) {
                    return static_cast<char>(std::tolower(c));
                });
                if (dlower.find(lower) != std::string::npos || lower.find(dlower) != std::string::npos) {
                    dev = d;
                    break;
                }
            }
        }
    }

    if (!dev) return nullptr;
    ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
    if (!b) return nullptr;

    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        auto* reg = ggml_backend_dev_backend_reg(dev);
        auto* set_threads = reinterpret_cast<void (*)(ggml_backend_t, int)>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_n_threads"));
        if (set_threads) set_threads(b, static_cast<int>(std::max(1u, n_threads)));
        ggml_ops_ext_cpu_set_n_threads(b, static_cast<int>(std::max(1u, n_threads)));
    }
    return b;
}

std::string resolve_component_device(const RuntimeContext& runtime, const std::string& component) {
    const auto it = runtime.components.find(component);
    if (it != runtime.components.end() && !it->second.device.empty()) {
        return it->second.device;
    }
    return runtime.device_name.empty() ? "auto" : runtime.device_name;
}

std::string collapse_whitespace(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool prev_ws = false;
    for (unsigned char c : s) {
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            if (!prev_ws) {
                out.push_back(' ');
                prev_ws = true;
            }
        } else {
            out.push_back(static_cast<char>(c));
            prev_ws = false;
        }
    }
    return out;
}

uint64_t fnv1a_hash(const float* audio, size_t n, const std::string& extra) {
    uint64_t h = 14695981039346656037ULL;
    const auto* bytes = reinterpret_cast<const uint8_t*>(audio);
    for (size_t i = 0; i < n * sizeof(float); ++i) {
        h ^= bytes[i];
        h *= 1099511628211ULL;
    }
    for (unsigned char c : extra) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

struct VoxCPM2SharedState {
    voxcpm2::SpmBpeTokenizer tokenizer;
    voxcpm2::VoxCPM2LMModel lm;
    voxcpm2::AudioVAEV2 audio_vae;
    ggml_backend_t lm_backend = nullptr;
    ggml_backend_t vae_backend = nullptr;
    std::unique_ptr<nn::Workspace> lm_workspace;
    std::unique_ptr<nn::Workspace> vae_workspace;
    TTSCapabilities caps{};
    std::mutex mutex;

    VoxCPM2SharedState() {
        ggml_ops_ext::acquire_ops_hook();
    }

    ~VoxCPM2SharedState() {
        lm_workspace.reset();
        vae_workspace.reset();
        if (vae_backend && vae_backend != lm_backend) {
            ggml_backend_free(vae_backend);
        }
        if (lm_backend) {
            ggml_backend_free(lm_backend);
        }
        ggml_ops_ext::release_ops_hook();
    }
};

class VoxCPM2Session final : public ITTSSession {
public:
    explicit VoxCPM2Session(std::shared_ptr<VoxCPM2SharedState> shared)
        : shared_(std::move(shared)), rng_(std::random_device{}()) {}

    bool set_reference(const VoiceReference& reference) override {
        if (reference.audio.empty() || reference.sample_rate <= 0) return false;
        std::lock_guard<std::mutex> lock(shared_->mutex);
        const int target_sr = shared_->audio_vae.config.sample_rate;
        if (reference.sample_rate == target_sr) {
            ref_audio_16k_ = reference.audio;
        } else {
            ref_audio_16k_ = forge::media::resample_mono(
                reference.audio.data(), reference.audio.size(), reference.sample_rate, target_sr);
        }
        ref_text_ = reference.text;
        ref_prepared_ = false;
        ref_feat_right_.clear();
        ref_patches_right_ = 0;
        ref_feat_left_.clear();
        ref_patches_left_ = 0;
        return !ref_audio_16k_.empty();
    }

    bool prepare_reference(const std::string& cache_directory) override {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        return ensure_reference_prepared(cache_directory, true, !ref_text_.empty());
    }

    std::vector<float> synthesize(const SynthesisRequest& request) override {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        voxcpm2::VoxCPM2Prompt prompt;
        voxcpm2::VoxCPM2GenerationParams gen_params;
        int target_text_len = 0;
        bool retry_badcase = true;
        int retry_max_times = 3;
        float retry_ratio = 6.0f;
        uint64_t seed = rng_();

        if (!prepare_inputs_locked(
                request, prompt, gen_params, target_text_len,
                retry_badcase, retry_max_times, retry_ratio, seed)) {
            return {};
        }
        if (!gen_params.dump_dir.empty()) {
            retry_badcase = false;
        }

        voxcpm2::VoxCPM2GenerateResult gen_res;
        const int attempts = retry_badcase ? std::max(1, retry_max_times) : 1;
        for (int attempt = 0; attempt < attempts; ++attempt) {
            rng_.seed(seed + static_cast<uint64_t>(attempt));
            if (request.progress) request.progress(0.05f);
            gen_res = shared_->lm.generate(
                prompt, gen_params, shared_->lm_backend, rng_, shared_->lm_workspace.get(), nullptr);
            if (gen_res.latents.empty() || gen_res.out_frames <= 0) return {};

            if (retry_badcase && target_text_len > 0 &&
                static_cast<double>(gen_res.generated_patches) >=
                    static_cast<double>(target_text_len) * static_cast<double>(retry_ratio) &&
                attempt + 1 < attempts) {
                continue;
            }
            break;
        }

        if (request.progress) request.progress(0.85f);
        std::vector<float> wav = shared_->audio_vae.decode(
            gen_res.latents.data(),
            gen_res.out_frames,
            shared_->audio_vae.config.out_sample_rate,
            shared_->vae_backend,
            shared_->vae_workspace.get());

        const size_t patch_samples = static_cast<size_t>(shared_->lm.config.patch_size) *
                                     static_cast<size_t>(shared_->audio_vae.config.decode_hop_length);
        const size_t cut = static_cast<size_t>(gen_res.context_patches) * patch_samples;
        if (cut > 0) {
            if (cut < wav.size()) {
                wav.erase(wav.begin(), wav.begin() + static_cast<ptrdiff_t>(cut));
            } else {
                wav.clear();
            }
        }
        if (request.progress) request.progress(1.0f);
        return wav;
    }

    bool synthesize_streaming(
        const SynthesisRequest& request,
        AudioChunkCallback callback
    ) override {
        if (!callback) return false;
        std::lock_guard<std::mutex> lock(shared_->mutex);
        voxcpm2::VoxCPM2Prompt prompt;
        voxcpm2::VoxCPM2GenerationParams gen_params;
        int target_text_len = 0;
        bool retry_badcase = false;
        int retry_max_times = 1;
        float retry_ratio = 6.0f;
        uint64_t seed = rng_();

        if (!prepare_inputs_locked(
                request, prompt, gen_params, target_text_len,
                retry_badcase, retry_max_times, retry_ratio, seed)) {
            return false;
        }
        rng_.seed(seed);

        const int P = shared_->lm.config.patch_size;
        const int D = shared_->lm.config.feat_dim;
        const int patch_elems = P * D;
        const int hop = shared_->audio_vae.config.decode_hop_length;
        const int out_sr = shared_->audio_vae.config.out_sample_rate;
        constexpr int kLeftCtxFrames = 24;

        std::vector<float> all_latents;
        int decoded_frames = 0;

        // Pre-seed continuation context frames before streaming new patches
        const bool has_cont = !prompt.audio_mask.empty() && prompt.audio_mask.back() > 0.5f;
        if (has_cont) {
            std::vector<int> audio_indices;
            for (int t = 0; t < prompt.seq_len; ++t) {
                if (prompt.audio_mask[static_cast<size_t>(t)] > 0.5f) audio_indices.push_back(t);
            }
            const int ctx_patches = std::min(
                std::max(0, gen_params.streaming_prefix_len - 1),
                static_cast<int>(audio_indices.size()));
            const size_t start_idx = audio_indices.size() - static_cast<size_t>(ctx_patches);
            for (size_t j = start_idx; j < audio_indices.size(); ++j) {
                const float* src = prompt.audio_feats.data() + static_cast<size_t>(audio_indices[j]) * patch_elems;
                all_latents.insert(all_latents.end(), src, src + patch_elems);
            }
            decoded_frames = ctx_patches * P;
        }

        const auto gen_res = shared_->lm.generate(
            prompt,
            gen_params,
            shared_->lm_backend,
            rng_,
            shared_->lm_workspace.get(),
            [&](const float* patch_data, int patch_idx, int) {
                all_latents.insert(all_latents.end(), patch_data, patch_data + patch_elems);
                const int total_frames = static_cast<int>(all_latents.size()) / D;
                const int ctx_frames = std::min(decoded_frames, kLeftCtxFrames);
                const int start_frame = decoded_frames - ctx_frames;
                const int slice_frames = total_frames - start_frame;

                std::vector<float> chunk_wav = shared_->audio_vae.decode(
                    all_latents.data() + static_cast<size_t>(start_frame) * D,
                    slice_frames,
                    out_sr,
                    shared_->vae_backend,
                    shared_->vae_workspace.get(),
                    slice_frames + 1,
                    0);
                const size_t skip = static_cast<size_t>(ctx_frames) * hop;
                if (chunk_wav.size() > skip) {
                    callback(chunk_wav.data() + skip, chunk_wav.size() - skip);
                }
                decoded_frames = total_frames;

                if (request.progress) {
                    const float est = std::min(0.95f, static_cast<float>(patch_idx + 1) / 80.0f);
                    request.progress(est);
                }
            });

        if (request.progress) request.progress(1.0f);
        return gen_res.generated_patches > 0;
    }

    int32_t output_sample_rate() const override {
        return shared_->audio_vae.config.out_sample_rate;
    }

private:
    std::shared_ptr<VoxCPM2SharedState> shared_;
    std::vector<float> ref_audio_16k_;
    std::string ref_text_;
    bool ref_prepared_ = false;
    std::vector<float> ref_feat_right_;
    int ref_patches_right_ = 0;
    std::vector<float> ref_feat_left_;
    int ref_patches_left_ = 0;
    std::mt19937_64 rng_;

    bool encode_padded_audio(
        const std::string& padding_mode,
        std::vector<float>& out_feat,
        int& out_patches
    ) {
        const int P = shared_->lm.config.patch_size;
        const int hop = shared_->audio_vae.config.encode_hop_length;
        const size_t patch_len = static_cast<size_t>(P) * static_cast<size_t>(hop);
        const size_t rem = ref_audio_16k_.size() % patch_len;
        const size_t pad_sz = (rem == 0) ? 0 : (patch_len - rem);

        std::vector<float> padded(ref_audio_16k_.size() + pad_sz, 0.0f);
        if (padding_mode == "left") {
            std::memcpy(padded.data() + pad_sz, ref_audio_16k_.data(), ref_audio_16k_.size() * sizeof(float));
        } else {
            std::memcpy(padded.data(), ref_audio_16k_.data(), ref_audio_16k_.size() * sizeof(float));
        }

        int n_frames = 0;
        out_feat = shared_->audio_vae.encode(
            padded.data(), padded.size(), n_frames, static_cast<int>(patch_len),
            shared_->vae_backend, shared_->vae_workspace.get());
        out_patches = n_frames / P;
        return !out_feat.empty() && out_patches > 0;
    }

    bool ensure_reference_prepared(
        const std::string& cache_dir,
        bool need_right,
        bool need_left
    ) {
        if (ref_audio_16k_.empty()) return false;
        const int P = shared_->lm.config.patch_size;
        const int D = shared_->lm.config.feat_dim;

        if (!cache_dir.empty() && !ref_prepared_) {
            const uint64_t h = fnv1a_hash(ref_audio_16k_.data(), ref_audio_16k_.size(), ref_text_);
            const auto path = std::filesystem::u8path(cache_dir) / ("voxcpm2_ref_" + std::to_string(h) + ".bin");
            if (std::filesystem::is_regular_file(path)) {
                std::ifstream in(path, std::ios::binary);
                int32_t rp = 0, lp = 0;
                if (in.read(reinterpret_cast<char*>(&rp), sizeof(rp)) &&
                    in.read(reinterpret_cast<char*>(&lp), sizeof(lp))) {
                    bool ok = true;
                    if (rp > 0) {
                        ref_patches_right_ = rp;
                        ref_feat_right_.resize(static_cast<size_t>(rp) * P * D);
                        ok = ok && static_cast<bool>(in.read(
                            reinterpret_cast<char*>(ref_feat_right_.data()),
                            static_cast<std::streamsize>(ref_feat_right_.size() * sizeof(float))));
                    }
                    if (lp > 0) {
                        ref_patches_left_ = lp;
                        ref_feat_left_.resize(static_cast<size_t>(lp) * P * D);
                        ok = ok && static_cast<bool>(in.read(
                            reinterpret_cast<char*>(ref_feat_left_.data()),
                            static_cast<std::streamsize>(ref_feat_left_.size() * sizeof(float))));
                    }
                    if (ok && (!need_right || ref_patches_right_ > 0) && (!need_left || ref_patches_left_ > 0)) {
                        ref_prepared_ = true;
                        return true;
                    }
                }
            }
        }

        if (need_right && ref_patches_right_ == 0) {
            if (!encode_padded_audio("right", ref_feat_right_, ref_patches_right_)) return false;
        }
        if (need_left && ref_patches_left_ == 0) {
            if (!encode_padded_audio("left", ref_feat_left_, ref_patches_left_)) return false;
        }

        if (!cache_dir.empty()) {
            const uint64_t h = fnv1a_hash(ref_audio_16k_.data(), ref_audio_16k_.size(), ref_text_);
            const auto path = std::filesystem::u8path(cache_dir) / ("voxcpm2_ref_" + std::to_string(h) + ".bin");
            std::filesystem::create_directories(path.parent_path());
            std::ofstream out(path, std::ios::binary);
            if (out) {
                const int32_t rp = static_cast<int32_t>(ref_patches_right_);
                const int32_t lp = static_cast<int32_t>(ref_patches_left_);
                out.write(reinterpret_cast<const char*>(&rp), sizeof(rp));
                out.write(reinterpret_cast<const char*>(&lp), sizeof(lp));
                if (rp > 0) {
                    out.write(reinterpret_cast<const char*>(ref_feat_right_.data()),
                              static_cast<std::streamsize>(ref_feat_right_.size() * sizeof(float)));
                }
                if (lp > 0) {
                    out.write(reinterpret_cast<const char*>(ref_feat_left_.data()),
                              static_cast<std::streamsize>(ref_feat_left_.size() * sizeof(float)));
                }
            }
        }

        ref_prepared_ = true;
        return true;
    }

    bool prepare_inputs_locked(
        const SynthesisRequest& request,
        voxcpm2::VoxCPM2Prompt& prompt,
        voxcpm2::VoxCPM2GenerationParams& gen_params,
        int& out_target_text_len,
        bool& retry_badcase,
        int& retry_max_times,
        float& retry_ratio,
        uint64_t& seed
    ) {
        if (request.text.empty()) return false;

        const auto get_str = [&](const char* key) -> std::string {
            const auto it = request.string_params.find(key);
            return it != request.string_params.end() ? it->second : "";
        };
        const auto get_flt = [&](const char* key, float def) -> float {
            const auto it = request.float_params.find(key);
            return it != request.float_params.end() ? it->second : def;
        };

        std::string target_text = collapse_whitespace(request.text);
        std::string control = get_str("control");
        if (control.empty()) control = get_str("instruct");
        if (!control.empty() && ref_audio_16k_.empty()) {
            target_text = "(" + collapse_whitespace(control) + ")" + target_text;
        }

        const std::vector<int32_t> target_tokens = shared_->tokenizer.encode(target_text);
        if (target_tokens.empty()) return false;
        out_target_text_len = static_cast<int>(target_tokens.size());

        const int P = shared_->lm.config.patch_size;
        const int D = shared_->lm.config.feat_dim;
        const int patch_elems = P * D;

        const std::string clone_mode = get_str("clone_mode");
        const bool has_ref_audio = !ref_audio_16k_.empty();
        bool use_ref = false;
        bool use_cont = false;
        if (has_ref_audio) {
            if (clone_mode == "reference") {
                use_ref = true;
            } else if (clone_mode == "continuation" && !ref_text_.empty()) {
                use_cont = true;
            } else if (clone_mode == "ref_continuation" && !ref_text_.empty()) {
                use_ref = true;
                use_cont = true;
            } else if (!ref_text_.empty()) {
                // Default when transcript is supplied: ref_continuation gives best VoxCPM2 fidelity
                use_ref = true;
                use_cont = true;
            } else {
                // Without transcript, VoxCPM2 uses isolated reference mode
                use_ref = true;
            }
        }

        if (has_ref_audio && !ensure_reference_prepared("", use_ref, use_cont)) {
            return false;
        }

        prompt = voxcpm2::VoxCPM2Prompt{};
        auto append_zero_patch = [&]() {
            prompt.audio_feats.insert(prompt.audio_feats.end(), static_cast<size_t>(patch_elems), 0.0f);
        };

        // Optional isolated reference prefix: [<|ref_audio_start|>, ref_patches..., <|ref_audio_end|>]
        if (use_ref) {
            prompt.text_tokens.push_back(voxcpm2::SpmBpeTokenizer::kRefAudioStartId);
            prompt.text_mask.push_back(1.0f);
            prompt.audio_mask.push_back(0.0f);
            append_zero_patch();

            for (int i = 0; i < ref_patches_right_; ++i) {
                prompt.text_tokens.push_back(0);
                prompt.text_mask.push_back(0.0f);
                prompt.audio_mask.push_back(1.0f);
            }
            prompt.audio_feats.insert(prompt.audio_feats.end(), ref_feat_right_.begin(), ref_feat_right_.end());

            prompt.text_tokens.push_back(voxcpm2::SpmBpeTokenizer::kRefAudioEndId);
            prompt.text_mask.push_back(1.0f);
            prompt.audio_mask.push_back(0.0f);
            append_zero_patch();
        }

        // Text segment: (prompt_text if use_cont else "") + target_text + <|audio_start|>
        std::vector<int32_t> body_tokens;
        if (use_cont) {
            const std::string full_text = collapse_whitespace(ref_text_) + target_text;
            body_tokens = shared_->tokenizer.encode(full_text);
        } else {
            body_tokens = target_tokens;
        }
        body_tokens.push_back(voxcpm2::SpmBpeTokenizer::kAudioStartId);

        for (int32_t tid : body_tokens) {
            prompt.text_tokens.push_back(tid);
            prompt.text_mask.push_back(1.0f);
            prompt.audio_mask.push_back(0.0f);
            append_zero_patch();
        }

        // Optional continuation audio suffix
        if (use_cont) {
            for (int i = 0; i < ref_patches_left_; ++i) {
                prompt.text_tokens.push_back(0);
                prompt.text_mask.push_back(0.0f);
                prompt.audio_mask.push_back(1.0f);
            }
            prompt.audio_feats.insert(prompt.audio_feats.end(), ref_feat_left_.begin(), ref_feat_left_.end());
        }

        prompt.seq_len = static_cast<int>(prompt.text_tokens.size());

        // Sampling / generation hyperparameters
        const int cfg_max_len = static_cast<int>(get_flt("max_len", 2000.0f));
        retry_ratio = get_flt("retry_badcase_ratio_threshold", 6.0f);
        retry_max_times = static_cast<int>(get_flt("retry_badcase_max_times", 3.0f));
        if (const auto it = request.float_params.find("retry_badcase"); it != request.float_params.end()) {
            retry_badcase = (it->second > 0.5f);
        } else if (get_str("retry_badcase") == "0" || get_str("retry_badcase") == "false") {
            retry_badcase = false;
        } else {
            retry_badcase = true;
        }

        gen_params.min_len = static_cast<int>(get_flt("min_len", 2.0f));
        const int ratio_bound = static_cast<int>(static_cast<float>(out_target_text_len) * retry_ratio + 10.0f);
        gen_params.max_len = std::max(gen_params.min_len + 1, std::min(ratio_bound, cfg_max_len));
        gen_params.inference_timesteps = std::max(1, static_cast<int>(get_flt("inference_timesteps", 10.0f)));
        gen_params.cfg_value = get_flt("cfg_value", shared_->lm.config.cfm_inference_cfg_rate);
        gen_params.temperature = get_flt("temperature", 1.0f);
        gen_params.sway_sampling_coef = get_flt("sway_sampling_coef", 1.0f);
        gen_params.use_cfg_zero_star = (get_flt("use_cfg_zero_star", 1.0f) > 0.5f);
        gen_params.streaming_prefix_len = static_cast<int>(get_flt("streaming_prefix_len", 4.0f));
        gen_params.dump_dir = get_str("dump_dir");

        const float seed_opt = get_flt("seed", -1.0f);
        if (seed_opt >= 0.0f) {
            seed = static_cast<uint64_t>(seed_opt);
        } else if (const char* env_s = std::getenv("VOXCPM2_SEED")) {
            seed = static_cast<uint64_t>(std::strtoull(env_s, nullptr, 10));
        } else {
            seed = std::random_device{}();
        }

        return true;
    }
};

class VoxCPM2Model final : public ITTSModel {
public:
    explicit VoxCPM2Model(std::shared_ptr<VoxCPM2SharedState> shared)
        : shared_(std::move(shared)) {}

    const TTSCapabilities& capabilities() const override {
        return shared_->caps;
    }

    std::unique_ptr<ITTSSession> create_session() override {
        return std::make_unique<VoxCPM2Session>(shared_);
    }

private:
    std::shared_ptr<VoxCPM2SharedState> shared_;
};

} // namespace

std::shared_ptr<ITTSModel> load_model(
    const ModelConfig& config,
    const RuntimeContext& runtime
) {
    auto shared = std::make_shared<VoxCPM2SharedState>();

    const std::string tok_path = config.resolve_path(config.models.at("tokenizer")).u8string();
    const std::string lm_path = config.resolve_path(config.models.at("lm")).u8string();
    const std::string vae_path = config.resolve_path(config.models.at("audio_vae")).u8string();

    std::string tok_error;
    if (!shared->tokenizer.load_from_path(tok_path, tok_error)) {
        std::cerr << "[VoxCPM2] Tokenizer init failed: " << tok_error << "\n";
        return nullptr;
    }

    const std::string lm_dev = resolve_component_device(runtime, "lm");
    const std::string vae_dev = resolve_component_device(runtime, "audio_vae");

    shared->lm_backend = init_backend_for_device(lm_dev, runtime.n_threads);
    if (!shared->lm_backend) {
        std::cerr << "[VoxCPM2] Failed to initialize LM backend: " << lm_dev << "\n";
        return nullptr;
    }

    if (vae_dev == lm_dev) {
        shared->vae_backend = shared->lm_backend;
    } else {
        shared->vae_backend = init_backend_for_device(vae_dev, runtime.n_threads);
        if (!shared->vae_backend) {
            std::cerr << "[VoxCPM2] Failed to initialize audio_vae backend: " << vae_dev << "\n";
            return nullptr;
        }
    }

    if (!shared->lm.load(lm_path, shared->lm_backend)) {
        return nullptr;
    }
    if (!shared->audio_vae.load(vae_path, shared->vae_backend)) {
        return nullptr;
    }

    shared->lm_workspace = std::make_unique<nn::Workspace>(shared->lm_backend);
    shared->vae_workspace = std::make_unique<nn::Workspace>(shared->vae_backend);

    shared->caps.streaming = true;
    shared->caps.voice_cloning = true;
    shared->caps.speaker_id = false;
    shared->caps.speaker_embedding = false;
    shared->caps.emotion = true;
    shared->caps.deterministic_seed = true;
    shared->caps.speed_control = false;

    return std::make_shared<VoxCPM2Model>(std::move(shared));
}

} // namespace tts::voxcpm2_provider
