#include "providers/indextts/provider.h"

#include "audio/audio_io.h"
#include "audio/resample.h"
#include "ops/cpu.h"
#include "ops/ops.h"
#include "providers/indextts/frontend/audio_features.h"
#include "providers/indextts/frontend/tiktoken_tokenizer.h"
#include "providers/indextts/models/bigvgan.h"
#include "providers/indextts/models/campplus.h"
#include "providers/indextts/models/s2mel.h"
#include "providers/indextts/models/semantic_codec.h"
#include "providers/indextts/models/unified_voice.h"
#include "providers/indextts/models/w2v_bert.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace tts::indextts_provider {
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

std::vector<int32_t> remove_long_silence(const std::vector<int32_t>& raw_codes, int stop_token = 8193) {
    std::vector<int32_t> trimmed;
    for (int32_t c : raw_codes) {
        if (c == stop_token) break;
        trimmed.push_back(c);
    }
    int silent_count = 0;
    for (int32_t c : trimmed) {
        if (c == 52) ++silent_count;
    }
    if (silent_count <= 30) return trimmed;

    std::vector<int32_t> clean;
    clean.reserve(trimmed.size());
    int consecutive = 0;
    for (int32_t c : trimmed) {
        if (c != 52) {
            clean.push_back(c);
            consecutive = 0;
        } else if (consecutive < 10) {
            clean.push_back(c);
            ++consecutive;
        }
    }
    return clean;
}

std::vector<float> parse_emo_vector(const std::string& s) {
    if (s.empty()) return {};
    std::vector<float> vals;
    std::istringstream iss(s);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        try {
            vals.push_back(std::stof(tok));
        } catch (...) {
            return {};
        }
    }
    return vals.size() == 8 ? vals : std::vector<float>{};
}

struct IndexTTSSharedState {
    indextts::TiktokenTokenizer tokenizer;
    indextts::IndexW2VBertModel w2v_bert;
    indextts::IndexCAMPPlusModel campplus;
    indextts::IndexUnifiedVoiceModel gpt;
    indextts::IndexSemanticCodecModel codec;
    indextts::IndexS2MelModel s2mel;
    indextts::IndexBigVGANModel bigvgan;

    std::vector<ggml_backend_t> owned_backends;
    ggml_backend_t w2v_backend = nullptr;
    ggml_backend_t camp_backend = nullptr;
    ggml_backend_t gpt_backend = nullptr;
    ggml_backend_t codec_backend = nullptr;
    ggml_backend_t s2mel_backend = nullptr;
    ggml_backend_t bigvgan_backend = nullptr;

    std::unique_ptr<nn::Workspace> workspace;
    TTSCapabilities caps{};
    std::mutex mutex;

    IndexTTSSharedState() {
        ggml_ops_ext::acquire_ops_hook();
    }

    ~IndexTTSSharedState() {
        workspace.reset();
        for (ggml_backend_t b : owned_backends) {
            if (b) ggml_backend_free(b);
        }
        ggml_ops_ext::release_ops_hook();
    }
};

class IndexTTSSession final : public ITTSSession {
public:
    explicit IndexTTSSession(std::shared_ptr<IndexTTSSharedState> shared)
        : shared_(std::move(shared)), rng_(std::random_device{}()) {}

    bool set_reference(const VoiceReference& reference) override {
        if (reference.audio.empty() || reference.sample_rate <= 0) return false;
        std::lock_guard<std::mutex> lock(shared_->mutex);
        return set_reference_locked(reference.audio, reference.sample_rate);
    }

    bool prepare_reference(const std::string&) override {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        return ensure_spk_prepared();
    }

    std::vector<float> synthesize(const SynthesisRequest& request) override {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        std::vector<float> out;
        if (!run_synthesis(request, nullptr, &out)) return {};
        return out;
    }

    bool synthesize_streaming(
        const SynthesisRequest& request,
        AudioChunkCallback callback
    ) override {
        if (!callback) return false;
        std::lock_guard<std::mutex> lock(shared_->mutex);
        return run_synthesis(request, &callback, nullptr);
    }

    int32_t output_sample_rate() const override { return 22050; }

private:
    std::shared_ptr<IndexTTSSharedState> shared_;
    std::mt19937_64 rng_;

    // Cached speaker features
    std::vector<float> ref_audio_16k_;
    std::vector<float> ref_audio_22k_;
    bool spk_prepared_ = false;
    std::vector<float> spk_cond_emb_;  // [T_w2v * 1024]
    int spk_cond_frames_ = 0;
    std::vector<float> style_192_;     // [192]
    std::vector<float> ref_mel_;       // [80 * prompt_frames]
    int prompt_mel_frames_ = 0;
    std::vector<float> prompt_cond_;   // [prompt_frames * 512]

    // Cached emotion audio features
    std::string cached_emo_path_;
    std::vector<float> emo_cond_emb_;
    int emo_cond_frames_ = 0;

    static std::vector<float> clamp_15s(const std::vector<float>& wav, int sr) {
        const size_t max_s = static_cast<size_t>(15) * static_cast<size_t>(sr);
        if (wav.size() <= max_s) return wav;
        return std::vector<float>(wav.begin(), wav.begin() + static_cast<std::ptrdiff_t>(max_s));
    }

    bool set_reference_locked(const std::vector<float>& audio, int32_t sr) {
        if (audio.empty() || sr <= 0) return false;
        auto cut_22k = (sr == 22050)
            ? audio
            : forge::media::resample_mono(audio.data(), audio.size(), sr, 22050);
        auto cut_16k = (sr == 16000)
            ? audio
            : forge::media::resample_mono(audio.data(), audio.size(), sr, 16000);
        ref_audio_22k_ = clamp_15s(cut_22k, 22050);
        ref_audio_16k_ = clamp_15s(cut_16k, 16000);
        spk_prepared_ = false;
        return !ref_audio_16k_.empty() && !ref_audio_22k_.empty();
    }

    bool ensure_spk_prepared() {
        if (spk_prepared_) return true;
        if (ref_audio_16k_.empty() || ref_audio_22k_.empty()) {
            std::cerr << "[IndexTTS] No speaker reference audio set.\n";
            return false;
        }

        int w2v_in_frames = 0;
        const auto w2v_feats = indextts::dsp::extract_seamless_fbank(
            ref_audio_16k_.data(), ref_audio_16k_.size(), w2v_in_frames);
        if (w2v_feats.empty() || w2v_in_frames <= 0) return false;

        spk_cond_emb_ = shared_->w2v_bert.encode(
            w2v_feats.data(), w2v_in_frames, shared_->w2v_backend, shared_->workspace.get());
        spk_cond_frames_ = w2v_in_frames;
        if (spk_cond_emb_.empty()) return false;

        ref_mel_ = indextts::dsp::extract_bigvgan_mel(
            ref_audio_22k_.data(), ref_audio_22k_.size(), prompt_mel_frames_);
        if (ref_mel_.empty() || prompt_mel_frames_ <= 0) return false;

        int kaldi_frames = 0;
        const auto kaldi = indextts::dsp::extract_kaldi_fbank(
            ref_audio_16k_.data(), ref_audio_16k_.size(), kaldi_frames);
        if (kaldi.empty() || kaldi_frames <= 0) return false;

        style_192_ = shared_->campplus.encode(
            kaldi.data(), kaldi_frames, shared_->camp_backend, shared_->workspace.get());
        if (style_192_.size() != 192) return false;

        prompt_cond_ = shared_->s2mel.regulate_length(
            spk_cond_emb_.data(), spk_cond_frames_, prompt_mel_frames_,
            shared_->s2mel_backend, shared_->workspace.get());
        if (prompt_cond_.empty()) return false;

        spk_prepared_ = true;
        return true;
    }

    bool ensure_emo_audio_prepared(const std::string& emo_path) {
        if (emo_path.empty()) return false;
        if (cached_emo_path_ == emo_path && !emo_cond_emb_.empty()) return true;

        std::vector<float> emo_wav;
        uint32_t emo_sr = 0;
        std::string err;
        if (!forge::media::load_wav_mono(std::filesystem::u8path(emo_path), emo_wav, emo_sr, err)) {
            std::cerr << "[IndexTTS] Failed to load emo_audio '" << emo_path << "': " << err << '\n';
            return false;
        }
        auto emo_16k = (emo_sr == 16000)
            ? emo_wav
            : forge::media::resample_mono(emo_wav.data(), emo_wav.size(), static_cast<int32_t>(emo_sr), 16000);
        emo_16k = clamp_15s(emo_16k, 16000);

        int n_frames = 0;
        const auto f = indextts::dsp::extract_seamless_fbank(emo_16k.data(), emo_16k.size(), n_frames);
        if (f.empty() || n_frames <= 0) return false;
        emo_cond_emb_ = shared_->w2v_bert.encode(
            f.data(), n_frames, shared_->w2v_backend, shared_->workspace.get());
        emo_cond_frames_ = n_frames;
        cached_emo_path_ = emo_path;
        return !emo_cond_emb_.empty();
    }

    bool run_synthesis(
        const SynthesisRequest& request,
        AudioChunkCallback* stream_cb,
        std::vector<float>* full_out
    ) {
        if (request.text.empty()) return false;

        if (!request.ref_audio.empty() && ref_audio_16k_.empty()) {
            set_reference_locked(request.ref_audio, 22050);
        }
        if (!ensure_spk_prepared()) return false;

        // Parse request options
        auto get_f = [&](const char* key, float def_v) {
            const auto it = request.float_params.find(key);
            return it != request.float_params.end() ? it->second : def_v;
        };
        auto get_s = [&](const char* key) -> std::string {
            const auto it = request.string_params.find(key);
            return it != request.string_params.end() ? it->second : std::string{};
        };

        indextts::GPTGenerationParams gpt_params;
        gpt_params.temperature = get_f("temperature", 0.8f);
        gpt_params.top_p = get_f("top_p", 0.8f);
        gpt_params.top_k = std::max(1, static_cast<int>(get_f("top_k", 30.0f)));
        gpt_params.repetition_penalty = get_f("repetition_penalty", 10.0f);
        gpt_params.max_new_tokens = std::max(1, static_cast<int>(get_f("max_new_tokens", 1500.0f)));
        gpt_params.dump_dir = get_s("dump_dir");

        const int diffusion_steps = std::max(1, static_cast<int>(get_f("diffusion_steps", 25.0f)));
        const float cfg_rate = get_f("cfg_rate", 0.7f);
        const float duration_factor = std::max(0.25f, get_f("duration_factor", 1.0f));
        const float emo_alpha = get_f("emo_alpha", 1.0f);
        const int max_text_tokens = std::max(16, static_cast<int>(get_f("max_text_tokens", 120.0f)));
        const int interval_silence_ms = std::max(0, static_cast<int>(get_f("interval_silence_ms", 200.0f)));
        const std::vector<float> emo_vec_w = parse_emo_vector(get_s("emo_vector"));
        std::string emo_audio_path = get_s("emo_audio");

        const auto seed_it = request.float_params.find("seed");
        const uint64_t base_seed = (seed_it != request.float_params.end())
            ? static_cast<uint64_t>(std::max(0.0f, seed_it->second))
            : static_cast<uint64_t>(rng_());

        // Emotion conditioning vector
        std::vector<float> base_emovec = shared_->gpt.compute_emovec(
            spk_cond_emb_.data(), spk_cond_frames_, shared_->gpt_backend, shared_->workspace.get());
        if (base_emovec.empty()) return false;

        std::vector<float> emovec = base_emovec;
        if (!emo_vec_w.empty()) {
            emovec = shared_->gpt.blend_emo_vector(
                style_192_, base_emovec, emo_vec_w, emo_alpha, true, false, &rng_);
        } else if (!emo_audio_path.empty() && ensure_emo_audio_prepared(emo_audio_path)) {
            std::vector<float> ext_emovec = shared_->gpt.compute_emovec(
                emo_cond_emb_.data(), emo_cond_frames_, shared_->gpt_backend, shared_->workspace.get());
            if (ext_emovec.size() == base_emovec.size()) {
                for (size_t i = 0; i < emovec.size(); ++i) {
                    emovec[i] = base_emovec[i] + emo_alpha * (ext_emovec[i] - base_emovec[i]);
                }
            }
        }

        // Language & text preprocessing + segmentation
        std::string lang = request.language.empty() || request.language == "auto" ? "zh" : request.language;
        std::string lang_low = lang;
        std::transform(lang_low.begin(), lang_low.end(), lang_low.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        const std::string lang_prefix = "<|" + lang_low + "|> ";
        const int lang_id = indextts::TiktokenTokenizer::lang_to_token(lang_low);
        const std::string prep = indextts::TiktokenTokenizer::preprocess_text(request.text, lang_low);
        const auto segments = shared_->tokenizer.split_text_by_tokens(prep, max_text_tokens, lang_prefix);

        if (request.progress) request.progress(0.1f);

        std::vector<float> assembled;
        const size_t sil_samples = static_cast<size_t>(22050.0 * interval_silence_ms / 1000.0);
        std::vector<float> silence(sil_samples, 0.0f);

        for (size_t si = 0; si < segments.size(); ++si) {
            rng_.seed(base_seed + static_cast<uint64_t>(si));
            const auto seg_ids = shared_->tokenizer.encode(lang_prefix + segments[si]);

            auto seg_gpt_params = gpt_params;
            if (segments.size() > 1 && !gpt_params.dump_dir.empty()) {
                seg_gpt_params.dump_dir = gpt_params.dump_dir + "/seg_" + std::to_string(si);
            }
            const auto gpt_res = shared_->gpt.generate(
                style_192_, emovec, seg_ids, lang_id, seg_gpt_params,
                shared_->gpt_backend, rng_, shared_->workspace.get());
            if (gpt_res.mel_codes.empty()) return false;

            const auto clean_codes = remove_long_silence(gpt_res.mel_codes, shared_->gpt.config().stop_mel_token);
            if (clean_codes.empty()) continue;

            // SemanticCodec decode -> [2*T, 1024]
            const int n_codes = static_cast<int>(clean_codes.size());
            const auto s_infer = shared_->codec.decode(
                clean_codes.data(), n_codes, shared_->codec_backend, shared_->workspace.get());
            if (s_infer.empty()) return false;
            const int s_frames = n_codes * 2;
            const int target_len = std::max(1, static_cast<int>(static_cast<double>(s_frames) * 1.72 * duration_factor));

            // S2Mel LengthRegulator + CFM
            const auto gen_cond = shared_->s2mel.regulate_length(
                s_infer.data(), s_frames, target_len, shared_->s2mel_backend, shared_->workspace.get());
            if (gen_cond.empty()) return false;

            const auto mel_gen = shared_->s2mel.infer_cfm(
                prompt_cond_.data(), prompt_mel_frames_,
                gen_cond.data(), target_len,
                ref_mel_.data(), style_192_,
                diffusion_steps, cfg_rate, rng_,
                shared_->s2mel_backend, shared_->workspace.get(),
                seg_gpt_params.dump_dir);
            if (mel_gen.empty()) return false;

            // BigVGAN vocoder -> 22.05 kHz waveform
            std::vector<float> wav = shared_->bigvgan.decode(
                mel_gen.data(), target_len, shared_->bigvgan_backend, shared_->workspace.get());
            if (wav.empty()) return false;

            // Clamp matching PCM16_MAX range behavior
            for (float& s : wav) s = std::clamp(s, -1.0f, 1.0f);

            if (stream_cb && *stream_cb) {
                (*stream_cb)(wav.data(), wav.size());
                if (si + 1 < segments.size() && !silence.empty()) {
                    (*stream_cb)(silence.data(), silence.size());
                }
            }
            if (full_out) {
                assembled.insert(assembled.end(), wav.begin(), wav.end());
                if (si + 1 < segments.size() && !silence.empty()) {
                    assembled.insert(assembled.end(), silence.begin(), silence.end());
                }
            }

            if (request.progress) {
                request.progress(0.1f + 0.85f * static_cast<float>(si + 1) / static_cast<float>(segments.size()));
            }
        }

        if (full_out) {
            indextts::dsp::fade_out_tail(assembled, 22050, 20.0f);
            *full_out = std::move(assembled);
        }
        if (request.progress) request.progress(1.0f);
        return true;
    }
};

class IndexTTSModel final : public ITTSModel {
public:
    explicit IndexTTSModel(std::shared_ptr<IndexTTSSharedState> shared)
        : shared_(std::move(shared)) {}

    const TTSCapabilities& capabilities() const override { return shared_->caps; }
    std::unique_ptr<ITTSSession> create_session() override {
        return std::make_unique<IndexTTSSession>(shared_);
    }

private:
    std::shared_ptr<IndexTTSSharedState> shared_;
};

} // namespace

std::shared_ptr<ITTSModel> load_model(const ModelConfig& config, const RuntimeContext& runtime) {
    auto shared = std::make_shared<IndexTTSSharedState>();

    std::unordered_map<std::string, ggml_backend_t> by_dev;
    auto get_backend = [&](const std::string& comp) -> ggml_backend_t {
        const std::string dev = resolve_component_device(runtime, comp);
        if (auto it = by_dev.find(dev); it != by_dev.end()) return it->second;
        ggml_backend_t b = init_backend_for_device(dev, runtime.n_threads);
        if (b) {
            by_dev[dev] = b;
            shared->owned_backends.push_back(b);
        }
        return b;
    };

    shared->w2v_backend = get_backend("w2v_bert");
    shared->camp_backend = get_backend("campplus");
    shared->gpt_backend = get_backend("gpt");
    shared->codec_backend = get_backend("codec");
    shared->s2mel_backend = get_backend("s2mel");
    shared->bigvgan_backend = get_backend("bigvgan");

    if (!shared->gpt_backend || !shared->w2v_backend || !shared->camp_backend ||
        !shared->codec_backend || !shared->s2mel_backend || !shared->bigvgan_backend) {
        std::cerr << "[IndexTTS] Failed to initialize backends\n";
        return nullptr;
    }

    auto resolve = [&](const char* key) { return config.resolve_path(config.models.at(key)).string(); };

    std::string tok_err;
    if (!shared->tokenizer.load_from_path(resolve("tokenizer"), tok_err)) {
        std::cerr << "[IndexTTS] Tokenizer load error: " << tok_err << '\n';
        return nullptr;
    }
    if (!shared->w2v_bert.load(resolve("w2v_bert"), shared->w2v_backend) ||
        !shared->campplus.load(resolve("campplus"), shared->camp_backend) ||
        !shared->gpt.load(resolve("gpt"), shared->gpt_backend) ||
        !shared->codec.load(resolve("codec"), shared->codec_backend) ||
        !shared->s2mel.load(resolve("s2mel"), shared->s2mel_backend) ||
        !shared->bigvgan.load(resolve("bigvgan"), shared->bigvgan_backend)) {
        return nullptr;
    }

    shared->workspace = std::make_unique<nn::Workspace>(shared->gpt_backend);
    shared->caps.streaming = true;
    shared->caps.voice_cloning = true;
    shared->caps.emotion = true;
    shared->caps.deterministic_seed = true;
    shared->caps.speed_control = true;

    return std::make_shared<IndexTTSModel>(std::move(shared));
}

} // namespace tts::indextts_provider
