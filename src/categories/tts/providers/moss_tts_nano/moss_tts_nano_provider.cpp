#include "providers/moss_tts_nano/provider.h"
#include "io/fs.h"

#include "domains/audio/transforms/resample.h"
#include "categories/tts/shared/provider_utils.h"
#include "providers/moss_tts_nano/frontend/spm_tokenizer.h"
#include "providers/moss_tts_nano/models/audio_tokenizer.h"
#include "providers/moss_tts_nano/models/moss_lm.h"
#include "runtime/runtime_internal.h"
#include "runtime/workspace.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace tts::moss_tts_nano_provider {
namespace {

struct MossTTSNanoSharedState {
    tts::shared::BackendPool backends;
    moss_tts_nano::SpmTokenizer tokenizer;
    moss_tts_nano::MossTTSNanoLM lm;
    moss_tts_nano::MossAudioTokenizerModel audio_tokenizer;
    ggml_backend_t lm_backend = nullptr;
    ggml_backend_t codec_backend = nullptr;
    ggml_backend_t codec_enc_backend = nullptr;
    runtime::WorkspacePool workspaces;
    TTSCapabilities caps{};
    std::mutex mutex;

    MossTTSNanoSharedState() {
        ::runtime::initialize_ops();
    }

    ~MossTTSNanoSharedState() {
        workspaces.clear();
    }
};

class MossTTSNanoSession final : public ITTSSession {
public:
    explicit MossTTSNanoSession(std::shared_ptr<MossTTSNanoSharedState> shared)
        : shared_(std::move(shared)), rng_(std::random_device{}()) {}

    bool set_reference(const VoiceReference& reference) override {
        if (reference.audio.empty() || reference.sample_rate <= 0) return false;
        std::lock_guard<std::mutex> lock(shared_->mutex);
        const int target_sr = shared_->audio_tokenizer.config.sample_rate;
        if (reference.sample_rate == target_sr) {
            ref_audio_48k_ = reference.audio;
        } else {
            ref_audio_48k_ = domains::audio::resample_mono(
                reference.audio.data(), reference.audio.size(), reference.sample_rate, target_sr);
        }
        ref_text_ = reference.text;
        ref_prepared_ = false;
        ref_codes_.clear();
        ref_frames_ = 0;
        return !ref_audio_48k_.empty();
    }

    bool prepare_reference(const std::string& cache_directory) override {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        return ensure_reference_prepared(cache_directory);
    }

    std::vector<float> synthesize(const SynthesisRequest& request) override {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        if (request.text.empty()) return {};

        moss_tts_nano::MossLMGenerationParams params;
        uint64_t seed = 0;
        int chunk_max_tokens = 75;
        parse_options(request, params, seed, chunk_max_tokens);

        const bool has_ref = !ref_audio_48k_.empty();
        if (has_ref && !ensure_reference_prepared("")) {
            return {};
        }

        auto chunks = shared_->tokenizer.split_text_for_voice_clone(request.text, chunk_max_tokens);
        if (chunks.empty()) chunks.push_back(request.text);

        const int sr = shared_->audio_tokenizer.config.sample_rate;
        const size_t pause_samples = static_cast<size_t>(std::lround(0.24 * static_cast<double>(sr)));
        std::vector<float> full_wav;

        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            std::vector<int32_t> prompt_mat;
            int prompt_len = 0;
            build_chunk_prompt(has_ref, chunks[ci], params.nq, prompt_mat, prompt_len);
            if (prompt_len <= 0) return {};

            rng_.seed(seed + static_cast<uint64_t>(ci));
            if (request.progress) request.progress(std::min(0.9f, static_cast<float>(ci) / static_cast<float>(chunks.size())));

            moss_tts_nano::MossLMGenerationParams cparams = params;
            if (chunks.size() > 1 && !params.dump_dir.empty()) {
                cparams.dump_dir = params.dump_dir + "/chunk_" + std::to_string(ci);
            }

            const auto gen = shared_->lm.generate(
                prompt_mat, prompt_len, cparams, shared_->lm_backend, rng_,
                shared_->workspaces.get(shared_->lm_backend), nullptr);
            if (gen.generated_frames <= 0 || gen.audio_tokens.empty()) {
                if (ci == 0) return {};
                break;
            }

            std::vector<float> chunk_wav = shared_->audio_tokenizer.decode_codes(
                gen.audio_tokens.data(),
                gen.generated_frames,
                shared_->lm.config.n_vq,
                params.nq,
                true,
                shared_->codec_backend,
                shared_->workspaces.get(shared_->codec_backend),
                cparams.dump_dir);
            if (!chunk_wav.empty()) {
                if (!full_wav.empty() && pause_samples > 0) {
                    full_wav.insert(full_wav.end(), pause_samples, 0.0f);
                }
                full_wav.insert(full_wav.end(), chunk_wav.begin(), chunk_wav.end());
            }
        }

        if (request.progress) request.progress(1.0f);
        return full_wav;
    }

    bool synthesize_streaming(
        const SynthesisRequest& request,
        AudioChunkCallback callback
    ) override {
        if (!callback || request.text.empty()) return false;
        std::lock_guard<std::mutex> lock(shared_->mutex);

        moss_tts_nano::MossLMGenerationParams params;
        uint64_t seed = 0;
        int chunk_max_tokens = 75;
        parse_options(request, params, seed, chunk_max_tokens);

        const bool has_ref = !ref_audio_48k_.empty();
        if (has_ref && !ensure_reference_prepared("")) {
            return false;
        }

        auto chunks = shared_->tokenizer.split_text_for_voice_clone(request.text, chunk_max_tokens);
        if (chunks.empty()) chunks.push_back(request.text);

        const int n_vq = shared_->lm.config.n_vq;
        const int ds_mono = shared_->audio_tokenizer.config.downsample_rate; // 3840 samples/frame @ 48 kHz (12.5 Hz)
        const int stream_step = 8; // 8 frames = 640 ms @ 12.5 Hz
        const int kLeftCtxFrames = 16;
        const int sr = shared_->audio_tokenizer.config.sample_rate;
        const std::vector<float> pause_buf(static_cast<size_t>(std::lround(0.24 * static_cast<double>(sr))), 0.0f);
        int total_generated = 0;

        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            std::vector<int32_t> prompt_mat;
            int prompt_len = 0;
            build_chunk_prompt(has_ref, chunks[ci], params.nq, prompt_mat, prompt_len);
            if (prompt_len <= 0) return false;

            if (ci > 0 && !pause_buf.empty()) {
                callback(pause_buf.data(), pause_buf.size());
            }

            rng_.seed(seed + static_cast<uint64_t>(ci));
            std::vector<int32_t> chunk_codes;
            int decoded_frames = 0;

            auto flush_slice = [&]() {
                const int tot = static_cast<int>(chunk_codes.size()) / n_vq;
                if (tot <= decoded_frames) return;
                const int ctx_frames = std::min(decoded_frames, kLeftCtxFrames);
                const int start_frame = decoded_frames - ctx_frames;
                const int slice_frames = tot - start_frame;

                std::vector<float> slice_wav = shared_->audio_tokenizer.decode_codes(
                    chunk_codes.data() + static_cast<size_t>(start_frame) * n_vq,
                    slice_frames,
                    n_vq,
                    params.nq,
                    true,
                    shared_->codec_backend,
                    shared_->workspaces.get(shared_->codec_backend));
                const size_t skip = static_cast<size_t>(ctx_frames) * ds_mono;
                if (slice_wav.size() > skip) {
                    callback(slice_wav.data() + skip, slice_wav.size() - skip);
                }
                decoded_frames = tot;
            };

            const auto gen = shared_->lm.generate(
                prompt_mat,
                prompt_len,
                params,
                shared_->lm_backend,
                rng_,
                shared_->workspaces.get(shared_->lm_backend),
                [&](const int32_t* frame_codes, int nq, int frame_idx) {
                    chunk_codes.resize(chunk_codes.size() + static_cast<size_t>(n_vq),
                                       shared_->lm.config.audio_pad_token_id);
                    const size_t off = chunk_codes.size() - static_cast<size_t>(n_vq);
                    for (int q = 0; q < nq && q < n_vq; ++q) {
                        chunk_codes[off + q] = frame_codes[q];
                    }
                    if ((frame_idx + 1) % stream_step == 0) {
                        flush_slice();
                    }
                    if (request.progress) {
                        request.progress(std::min(0.95f, static_cast<float>(frame_idx + 1) / 200.0f));
                    }
                });
            flush_slice();
            total_generated += gen.generated_frames;
        }

        if (request.progress) request.progress(1.0f);
        return total_generated > 0;
    }

    int32_t output_sample_rate() const override {
        return shared_->audio_tokenizer.config.sample_rate;
    }

private:
    std::shared_ptr<MossTTSNanoSharedState> shared_;
    std::mt19937_64 rng_;
    std::vector<float> ref_audio_48k_;
    std::string ref_text_;
    std::vector<int32_t> ref_codes_;
    int ref_frames_ = 0;
    bool ref_prepared_ = false;

    bool ensure_reference_prepared(const std::string& cache_dir) {
        if (ref_prepared_ && ref_frames_ > 0) return true;
        if (ref_audio_48k_.empty()) return false;

        const int n_vq = shared_->audio_tokenizer.config.n_vq;
        std::filesystem::path cache_file;
        if (!cache_dir.empty()) {
            const uint64_t key = tts::shared::fnv1a_hash(ref_audio_48k_.data(), ref_audio_48k_.size(), ref_text_);
            cache_file = io::utf8_to_path(cache_dir) / ("moss_nano_ref_" + std::to_string(key) + ".bin");
            if (std::filesystem::is_regular_file(cache_file)) {
                std::ifstream in(cache_file, std::ios::binary | std::ios::ate);
                if (in) {
                    const size_t bytes = static_cast<size_t>(in.tellg());
                    if (bytes > 0 && bytes % (sizeof(int32_t) * static_cast<size_t>(n_vq)) == 0) {
                        in.seekg(0);
                        ref_codes_.resize(bytes / sizeof(int32_t));
                        in.read(reinterpret_cast<char*>(ref_codes_.data()), static_cast<std::streamsize>(bytes));
                        ref_frames_ = static_cast<int>(ref_codes_.size()) / n_vq;
                        ref_prepared_ = true;
                        return true;
                    }
                }
            }
        }

        ref_codes_ = shared_->audio_tokenizer.encode_pcm(
            ref_audio_48k_.data(),
            ref_audio_48k_.size(),
            1,
            ref_frames_,
            n_vq,
            shared_->codec_enc_backend,
            shared_->workspaces.get(shared_->codec_enc_backend));
        if (ref_codes_.empty() || ref_frames_ <= 0) return false;
        ref_prepared_ = true;

        if (!cache_file.empty()) {
            std::filesystem::create_directories(cache_file.parent_path());
            std::ofstream out(cache_file, std::ios::binary);
            if (out) {
                out.write(
                    reinterpret_cast<const char*>(ref_codes_.data()),
                    static_cast<std::streamsize>(ref_codes_.size() * sizeof(int32_t)));
            }
        }
        return true;
    }

    void build_chunk_prompt(
        bool has_ref,
        const std::string& text,
        int n_vq,
        std::vector<int32_t>& out_mat,
        int& out_len
    ) const {
        if (has_ref && ref_frames_ > 0) {
            if (!ref_text_.empty()) {
                out_mat = shared_->tokenizer.build_continuation_prompt(
                    text, ref_text_, ref_codes_.data(), ref_frames_, n_vq, out_len);
            } else {
                out_mat = shared_->tokenizer.build_voice_clone_prompt(
                    text, ref_codes_.data(), ref_frames_, n_vq, out_len);
            }
        } else {
            out_mat = shared_->tokenizer.build_continuation_prompt(
                text, "", nullptr, 0, n_vq, out_len);
        }
    }

    void parse_options(
        const SynthesisRequest& request,
        moss_tts_nano::MossLMGenerationParams& params,
        uint64_t& seed,
        int& chunk_max_tokens
    ) {
        const auto get_flt = [&](const char* k, float def) -> float {
            const auto it = request.float_params.find(k);
            return it != request.float_params.end() ? it->second : def;
        };
        const auto get_str = [&](const char* k) -> std::string {
            const auto it = request.string_params.find(k);
            return it != request.string_params.end() ? it->second : std::string{};
        };

        params.nq = std::clamp(static_cast<int>(get_flt("nq", static_cast<float>(shared_->lm.config.n_vq))), 1, shared_->lm.config.n_vq);
        params.max_new_frames = std::max(1, static_cast<int>(get_flt("max_new_frames", get_flt("max_len", 375.0f))));
        params.do_sample = get_flt("do_sample", 1.0f) >= 0.5f;
        params.text_temperature = std::max(1e-4f, get_flt("text_temperature", 1.0f));
        params.text_top_p = std::clamp(get_flt("text_top_p", 1.0f), 1e-3f, 1.0f);
        params.text_top_k = std::max(1, static_cast<int>(get_flt("text_top_k", 50.0f)));
        params.audio_temperature = std::max(1e-4f, get_flt("audio_temperature", get_flt("temperature", 0.8f)));
        params.audio_top_p = std::clamp(get_flt("audio_top_p", get_flt("top_p", 0.95f)), 1e-3f, 1.0f);
        params.audio_top_k = std::max(1, static_cast<int>(get_flt("audio_top_k", get_flt("top_k", 25.0f))));
        params.audio_repetition_penalty = std::max(0.1f, get_flt("audio_repetition_penalty", get_flt("repetition_penalty", 1.2f)));
        params.dump_dir = get_str("dump_dir");
        chunk_max_tokens = std::max(16, static_cast<int>(get_flt("voice_clone_max_text_tokens", 75.0f)));

        const float seed_opt = get_flt("seed", -1.0f);
        if (seed_opt >= 0.0f) {
            seed = static_cast<uint64_t>(seed_opt);
        } else if (const char* env_s = std::getenv("MOSS_TTS_NANO_SEED")) {
            seed = static_cast<uint64_t>(std::strtoull(env_s, nullptr, 10));
        } else {
            seed = std::random_device{}();
        }
    }
};

class MossTTSNanoModel final : public ITTSModel {
public:
    explicit MossTTSNanoModel(std::shared_ptr<MossTTSNanoSharedState> shared)
        : shared_(std::move(shared)) {}

    const TTSCapabilities& capabilities() const override {
        return shared_->caps;
    }

    std::unique_ptr<ITTSSession> create_session() override {
        return std::make_unique<MossTTSNanoSession>(shared_);
    }

private:
    std::shared_ptr<MossTTSNanoSharedState> shared_;
};

} // namespace

std::shared_ptr<ITTSModel> load_model(
    const ModelConfig& config,
    const ::runtime::RuntimeConfig& rt
) {
    auto shared = std::make_shared<MossTTSNanoSharedState>();

    const std::string tok_path = io::path_to_utf8(config.resolve_path(config.models.at("tokenizer")));
    const std::string lm_path = io::path_to_utf8(config.resolve_path(config.models.at("lm")));
    const std::string codec_path = io::path_to_utf8(config.resolve_path(config.models.at("audio_tokenizer")));

    std::string tok_err;
    if (!shared->tokenizer.load_from_path(tok_path, tok_err)) {
        std::cerr << "[MOSS-TTS-Nano] Tokenizer load failed: " << tok_err << "\n";
        return nullptr;
    }

    const std::string lm_dev = rt.resolve_device("lm");
    const std::string codec_dev = rt.resolve_device("audio_tokenizer");
    const std::string codec_enc_dev = rt.components.count("audio_tokenizer_encoder")
        ? rt.resolve_device("audio_tokenizer_encoder")
        : codec_dev;

    shared->lm_backend = shared->backends.get(lm_dev, rt.n_threads);
    if (!shared->lm_backend) {
        std::cerr << "[MOSS-TTS-Nano] Failed to initialize LM backend: " << lm_dev << "\n";
        return nullptr;
    }
    shared->codec_backend = shared->backends.get(codec_dev, rt.n_threads);
    if (!shared->codec_backend) {
        std::cerr << "[MOSS-TTS-Nano] Failed to initialize audio_tokenizer backend: " << codec_dev << "\n";
        return nullptr;
    }
    shared->codec_enc_backend = (codec_enc_dev == codec_dev)
        ? shared->codec_backend
        : shared->backends.get(codec_enc_dev, rt.n_threads);
    if (!shared->codec_enc_backend) {
        std::cerr << "[MOSS-TTS-Nano] Failed to initialize audio_tokenizer encoder backend: " << codec_enc_dev << "\n";
        return nullptr;
    }

    if (!shared->lm.load(lm_path, shared->lm_backend)) {
        return nullptr;
    }
    if (!shared->audio_tokenizer.load(codec_path, shared->codec_backend, shared->codec_enc_backend)) {
        return nullptr;
    }

    shared->caps.streaming = true;
    shared->caps.voice_cloning = true;
    shared->caps.speaker_id = false;
    shared->caps.speaker_embedding = false;
    shared->caps.emotion = false;
    shared->caps.deterministic_seed = true;
    shared->caps.speed_control = false;

    return std::make_shared<MossTTSNanoModel>(std::move(shared));
}

} // namespace tts::moss_tts_nano_provider
