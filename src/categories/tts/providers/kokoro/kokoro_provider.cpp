#include "providers/kokoro/provider.h"
#include "io/fs.h"

#include "categories/tts/shared/provider_utils.h"
#include "providers/kokoro/frontend/kokoro_g2p.h"
#include "providers/kokoro/models/kokoro_model.h"
#include "runtime/runtime_internal.h"
#include "runtime/workspace.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace tts::kokoro_provider {
namespace {

struct KokoroSharedState {
    tts::shared::BackendPool backends;
    kokoro::KokoroModel model;
    kokoro::KokoroVoiceBank voices;
    kokoro::KokoroG2P g2p;
    ggml_backend_t model_backend = nullptr;
    runtime::WorkspacePool workspaces;
    TTSCapabilities caps{};
    std::mutex mutex;

    KokoroSharedState() {
        ::runtime::initialize_ops();
    }

    ~KokoroSharedState() {
        workspaces.clear();
    }
};

class KokoroSession final : public ITTSSession {
public:
    explicit KokoroSession(std::shared_ptr<KokoroSharedState> shared)
        : shared_(std::move(shared)), rng_(std::random_device{}()) {}

    bool set_reference(const VoiceReference&) override {
        return false; // Kokoro uses speaker packs rather than zero-shot cloning
    }

    std::vector<float> synthesize(const SynthesisRequest& request) override {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        std::vector<float> full_wav;
        synthesize_impl(request, [&](const float* samples, size_t count) {
            full_wav.insert(full_wav.end(), samples, samples + count);
        });
        return full_wav;
    }

    bool synthesize_streaming(
        const SynthesisRequest& request,
        AudioChunkCallback callback
    ) override {
        if (!callback) return false;
        std::lock_guard<std::mutex> lock(shared_->mutex);
        return synthesize_impl(request, [&](const float* samples, size_t count) {
            callback(samples, count);
        });
    }

    int32_t output_sample_rate() const override {
        return shared_->model.config.sample_rate;
    }

private:
    std::shared_ptr<KokoroSharedState> shared_;
    std::mt19937_64 rng_;

    template <typename EmitFn>
    bool synthesize_impl(const SynthesisRequest& request, EmitFn&& emit) {
        const auto get_str = [&](const char* k, const std::string& def = {}) -> std::string {
            const auto it = request.string_params.find(k);
            return (it != request.string_params.end() && !it->second.empty()) ? it->second : def;
        };
        const auto get_flt = [&](const char* k, float def) -> float {
            const auto it = request.float_params.find(k);
            return it != request.float_params.end() ? it->second : def;
        };

        std::string speaker = get_str("speaker", shared_->model.default_speaker());
        if (speaker.empty()) {
            speaker = shared_->g2p.has_zh_bopomofo() ? "zf_001" : "af_heart";
        }
        const std::string eff_lang = kokoro::KokoroG2P::normalize_lang(
            request.language.empty() ? get_str("lang", "auto") : request.language, speaker);
        const float speed = std::max(0.25f, get_flt("speed", 1.0f));
        const std::string raw_phonemes = get_str("phonemes");
        const std::string dump_dir = get_str("dump_dir");
        const bool det_zero = get_flt("deterministic_zero_noise", 0.0f) >= 0.5f;

        uint64_t seed = 0;
        const float seed_opt = get_flt("seed", -1.0f);
        if (seed_opt >= 0.0f) {
            seed = static_cast<uint64_t>(seed_opt);
        } else if (const char* env_s = std::getenv("KOKORO_SEED")) {
            seed = static_cast<uint64_t>(std::strtoull(env_s, nullptr, 10));
        } else {
            seed = std::random_device{}();
        }
        rng_.seed(seed);

        std::vector<std::string> chunks;
        if (!raw_phonemes.empty()) {
            chunks.push_back(raw_phonemes);
        } else {
            if (request.text.empty()) return false;
            chunks = shared_->g2p.text_to_phoneme_chunks(request.text, eff_lang, 510);
        }
        if (chunks.empty()) return false;

        bool produced_any = false;
        const int sr = shared_->model.config.sample_rate;
        const std::vector<float> pause(static_cast<size_t>(std::lround(0.12 * static_cast<double>(sr))), 0.0f);

        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            if (request.progress) {
                request.progress(std::min(0.95f, static_cast<float>(ci) / static_cast<float>(chunks.size())));
            }
            int ph_cnt = 0;
            const auto ids = shared_->g2p.phonemes_to_ids(chunks[ci], ph_cnt);
            if (ph_cnt <= 0) continue;

            std::vector<float> style_256;
            if (!shared_->voices.resolve_style(speaker, ph_cnt, style_256)) {
                return false;
            }

            std::string cdump;
            if (!dump_dir.empty()) {
                cdump = (chunks.size() > 1) ? (dump_dir + "/chunk_" + std::to_string(ci)) : dump_dir;
            }
            auto wav = shared_->model.synthesize_tokens(
                ids,
                style_256,
                speed,
                shared_->model_backend,
                rng_,
                shared_->workspaces.get(shared_->model_backend),
                det_zero,
                cdump);
            if (!wav.empty()) {
                if (produced_any && !pause.empty()) {
                    emit(pause.data(), pause.size());
                }
                emit(wav.data(), wav.size());
                produced_any = true;
            }
        }
        if (request.progress) request.progress(1.0f);
        return produced_any;
    }
};

class KokoroModelWrapper final : public ITTSModel {
public:
    explicit KokoroModelWrapper(std::shared_ptr<KokoroSharedState> shared)
        : shared_(std::move(shared)) {}

    const TTSCapabilities& capabilities() const override {
        return shared_->caps;
    }

    std::unique_ptr<ITTSSession> create_session() override {
        return std::make_unique<KokoroSession>(shared_);
    }

private:
    std::shared_ptr<KokoroSharedState> shared_;
};

} // namespace

std::shared_ptr<ITTSModel> load_model(
    const ModelConfig& config,
    const ::runtime::RuntimeConfig& rt
) {
    auto shared = std::make_shared<KokoroSharedState>();

    const std::string model_path = io::path_to_utf8(config.resolve_path(config.models.at("model")));
    const std::string voices_path = io::path_to_utf8(config.resolve_path(config.models.at("voices")));
    std::string lex_dir;
    if (const auto it = config.models.find("lexicon_dir"); it != config.models.end() && !it->second.empty()) {
        lex_dir = io::path_to_utf8(config.resolve_path(it->second));
    } else {
        lex_dir = io::path_to_utf8(io::utf8_to_path(model_path).parent_path().parent_path() / "resources");
    }

    const std::string dev = rt.resolve_device("model");
    shared->model_backend = shared->backends.get(dev, rt.n_threads);
    if (!shared->model_backend) {
        std::cerr << "[Kokoro] Failed to initialize backend: " << dev << "\n";
        return nullptr;
    }

    if (!shared->model.load(model_path, shared->model_backend)) {
        return nullptr;
    }

    std::string v_err;
    if (!shared->voices.load(voices_path, v_err)) {
        std::cerr << "[Kokoro] Voices load failed: " << v_err << "\n";
        return nullptr;
    }

    shared->g2p.set_vocab(shared->model.vocab());
    std::string g_err;
    if (!shared->g2p.load_resources(lex_dir, g_err)) {
        std::cerr << "[Kokoro] Lexicon warning: " << g_err << "\n";
    }

    shared->caps.streaming = true;
    shared->caps.voice_cloning = false;
    shared->caps.speaker_id = true;
    shared->caps.speaker_embedding = false;
    shared->caps.emotion = false;
    shared->caps.deterministic_seed = true;
    shared->caps.speed_control = true;

    return std::make_shared<KokoroModelWrapper>(std::move(shared));
}

} // namespace tts::kokoro_provider
