#include "provider.h"

#include "audio/resample.h"
#include "frontend/bpe_tokenizer.h"
#include "models/speech_tokenizer.h"
#include "models/talker.h"
#include "ops/cpu.h"
#include "ops/ops.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace tts::qwen3_tts_provider {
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

uint64_t fnv1a_hash(const float* audio, size_t n, const std::string& ref_text) {
    uint64_t h = 14695981039346656037ULL;
    const auto* bytes = reinterpret_cast<const uint8_t*>(audio);
    for (size_t i = 0; i < n * sizeof(float); ++i) {
        h ^= bytes[i];
        h *= 1099511628211ULL;
    }
    for (unsigned char c : ref_text) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

std::string normalize_language_name(const std::string& lang) {
    std::string l = lang;
    std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (l.empty() || l == "auto" || l == "all_zh" || l == "all_ja" || l == "all_ko") {
        if (l == "all_zh") return "chinese";
        if (l == "all_ja") return "japanese";
        if (l == "all_ko") return "korean";
        return "auto";
    }
    if (l == "zh" || l == "cn" || l == "zh-cn") return "chinese";
    if (l == "en" || l == "en-us" || l == "en-gb") return "english";
    if (l == "ja" || l == "jp") return "japanese";
    if (l == "ko" || l == "kr") return "korean";
    if (l == "de") return "german";
    if (l == "fr") return "french";
    if (l == "ru") return "russian";
    if (l == "pt") return "portuguese";
    if (l == "es") return "spanish";
    if (l == "it") return "italian";
    return l;
}

std::vector<std::string> split_long_sentences(const std::string& text) {
    if (text.size() <= 140) return {text};

    auto trim = [](std::string_view sv) -> std::string {
        size_t a = 0;
        while (a < sv.size() && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
        size_t b = sv.size();
        while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
        return std::string(sv.substr(a, b - a));
    };

    std::vector<std::string> raw;
    size_t start = 0;
    const size_t n = text.size();
    for (size_t i = 0; i < n;) {
        // UTF-8 CJK sentence-ending punctuation: 。(E3 80 82), ！(EF BC 81), ？(EF BC 9F)
        if (i + 3 <= n &&
            ((static_cast<unsigned char>(text[i]) == 0xE3 && static_cast<unsigned char>(text[i + 1]) == 0x80 &&
              static_cast<unsigned char>(text[i + 2]) == 0x82) ||
             (static_cast<unsigned char>(text[i]) == 0xEF && static_cast<unsigned char>(text[i + 1]) == 0xBC &&
              (static_cast<unsigned char>(text[i + 2]) == 0x81 || static_cast<unsigned char>(text[i + 2]) == 0x9F)))) {
            std::string seg = trim(std::string_view(text).substr(start, i + 3 - start));
            if (!seg.empty()) raw.push_back(std::move(seg));
            i += 3;
            start = i;
            continue;
        }
        const unsigned char ch = static_cast<unsigned char>(text[i]);
        if (ch == '\n') {
            std::string seg = trim(std::string_view(text).substr(start, i - start));
            if (!seg.empty()) raw.push_back(std::move(seg));
            ++i;
            start = i;
            continue;
        }
        if (ch == '.' || ch == '!' || ch == '?') {
            const bool next_ok = (i + 1 == n) || std::isspace(static_cast<unsigned char>(text[i + 1]));
            const bool prev_digit = (i > 0) && std::isdigit(static_cast<unsigned char>(text[i - 1]));
            const bool next_digit = (i + 1 < n) && std::isdigit(static_cast<unsigned char>(text[i + 1]));
            if (next_ok && !(ch == '.' && prev_digit && next_digit)) {
                std::string seg = trim(std::string_view(text).substr(start, i + 1 - start));
                if (!seg.empty()) raw.push_back(std::move(seg));
                ++i;
                start = i;
                continue;
            }
        }
        ++i;
    }
    if (start < n) {
        std::string tail = trim(std::string_view(text).substr(start));
        if (!tail.empty()) raw.push_back(std::move(tail));
    }
    if (raw.size() <= 1) return {text};

    std::vector<std::string> merged;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (!merged.empty() && raw[i].size() < 24) {
            merged.back() += " ";
            merged.back() += raw[i];
        } else if (!merged.empty() && merged.back().size() < 24) {
            merged.back() += " ";
            merged.back() += raw[i];
        } else {
            merged.push_back(std::move(raw[i]));
        }
    }
    return merged.empty() ? std::vector<std::string>{text} : merged;
}

struct Qwen3SharedState {
    qwen3_tts::ByteLevelBPETokenizer tokenizer;
    qwen3_tts::Qwen3TTSTalkerModel talker;
    qwen3_tts::Qwen3TTSSpeechTokenizer12Hz speech_tokenizer;

    ggml_backend_t talker_backend = nullptr;
    ggml_backend_t speech_backend = nullptr;
    std::unique_ptr<nn::Workspace> talker_workspace;
    std::unique_ptr<nn::Workspace> speech_workspace;
    std::mutex mutex;
    TTSCapabilities caps;

    Qwen3SharedState() {
        ggml_ops_ext::acquire_ops_hook();
    }

    ~Qwen3SharedState() {
        talker_workspace.reset();
        speech_workspace.reset();
        if (speech_backend && speech_backend != talker_backend) {
            ggml_backend_free(speech_backend);
        }
        if (talker_backend) {
            ggml_backend_free(talker_backend);
        }
        ggml_ops_ext::release_ops_hook();
    }
};

class Qwen3TTSSession final : public ITTSSession {
public:
    explicit Qwen3TTSSession(std::shared_ptr<Qwen3SharedState> shared)
        : shared_(std::move(shared)) {
        rng_.seed(42);
    }

    bool set_reference(const VoiceReference& ref) override {
        if (ref.audio.empty() || ref.sample_rate <= 0) return false;
        if (ref.sample_rate == 24000) {
            ref_audio_24k_ = ref.audio;
        } else {
            ref_audio_24k_ = forge::media::resample_mono(
                ref.audio.data(), ref.audio.size(), ref.sample_rate, 24000);
        }
        ref_text_ = ref.text;
        ref_language_ = ref.language;
        ref_prepared_ = false;
        ref_speaker_emb_.clear();
        ref_codes_.clear();
        ref_code_frames_ = 0;
        return !ref_audio_24k_.empty();
    }

    bool prepare_reference(const std::string& cache_directory) override {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        return ensure_reference_prepared(cache_directory);
    }

    std::vector<float> synthesize(const SynthesisRequest& request) override {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        if (!shared_->talker.config.tts_model_type.empty() && !ref_audio_24k_.empty()) {
            ensure_reference_prepared("");
        }

        if (should_auto_split(request)) {
            const std::vector<std::string> segs = split_long_sentences(request.text);
            if (segs.size() > 1) {
                std::vector<float> combined;
                const std::vector<float> sil(1920, 0.0f);
                for (size_t i = 0; i < segs.size(); ++i) {
                    SynthesisRequest sub = request;
                    sub.text = segs[i];
                    sub.progress = nullptr;
                    std::vector<float> part = synthesize_single_locked(sub);
                    if (part.empty()) return {};
                    if (i > 0) combined.insert(combined.end(), sil.begin(), sil.end());
                    combined.insert(combined.end(), part.begin(), part.end());
                    if (request.progress) {
                        request.progress(static_cast<float>(i + 1) / static_cast<float>(segs.size()));
                    }
                }
                return combined;
            }
        }
        return synthesize_single_locked(request);
    }

    bool synthesize_streaming(
        const SynthesisRequest& request,
        AudioChunkCallback callback
    ) override {
        if (!callback) return false;
        std::lock_guard<std::mutex> lock(shared_->mutex);
        if (!ref_audio_24k_.empty()) {
            ensure_reference_prepared("");
        }

        if (should_auto_split(request)) {
            const std::vector<std::string> segs = split_long_sentences(request.text);
            if (segs.size() > 1) {
                const std::vector<float> sil(1920, 0.0f);
                for (size_t i = 0; i < segs.size(); ++i) {
                    if (i > 0) callback(sil.data(), sil.size());
                    SynthesisRequest sub = request;
                    sub.text = segs[i];
                    sub.progress = nullptr;
                    if (!synthesize_streaming_single_locked(sub, callback)) return false;
                    if (request.progress) {
                        request.progress(static_cast<float>(i + 1) / static_cast<float>(segs.size()));
                    }
                }
                return true;
            }
        }
        return synthesize_streaming_single_locked(request, callback);
    }

private:
    bool should_auto_split(const SynthesisRequest& request) const {
        if (const auto it = request.string_params.find("dump_dir");
            it != request.string_params.end() && !it->second.empty()) {
            return false;
        }
        if (const auto it = request.float_params.find("auto_split"); it != request.float_params.end()) {
            return it->second > 0.5f;
        }
        if (const auto it = request.string_params.find("auto_split"); it != request.string_params.end()) {
            if (it->second == "0" || it->second == "false") return false;
        }
        return true;
    }

    std::vector<float> synthesize_single_locked(const SynthesisRequest& request) {
        qwen3_tts::Qwen3TTSTalkerPrompt prompt;
        qwen3_tts::Qwen3TTSSamplingParams sampling;
        if (!build_prompt_and_sampling(request, prompt, sampling)) return {};

        if (request.progress) request.progress(0.05f);
        const std::vector<int32_t> codes = shared_->talker.generate(
            prompt, sampling, shared_->talker_backend, rng_, shared_->talker_workspace.get(), nullptr);
        if (codes.empty()) return {};

        if (request.progress) request.progress(0.85f);
        const int G = shared_->talker.config.num_code_groups;
        const int n_frames = static_cast<int>(codes.size()) / G;
        const bool prepend_ref = (!prompt.x_vector_only && prompt.ref_code_frames > 0 &&
                                  static_cast<int>(prompt.ref_codes.size()) >= prompt.ref_code_frames * G);
        std::vector<float> wav;
        if (prepend_ref) {
            const size_t ref_elems = static_cast<size_t>(prompt.ref_code_frames) * G;
            std::vector<int32_t> codes_for_decode;
            codes_for_decode.reserve(ref_elems + codes.size());
            codes_for_decode.insert(codes_for_decode.end(), prompt.ref_codes.begin(), prompt.ref_codes.begin() + ref_elems);
            codes_for_decode.insert(codes_for_decode.end(), codes.begin(), codes.end());
            const int total_frames = prompt.ref_code_frames + n_frames;
            wav = shared_->speech_tokenizer.decode(
                codes_for_decode.data(), total_frames, shared_->speech_backend, shared_->speech_workspace.get());
            const size_t cut = static_cast<size_t>(
                static_cast<double>(prompt.ref_code_frames) /
                static_cast<double>(std::max(total_frames, 1)) *
                static_cast<double>(wav.size()));
            if (cut < wav.size()) {
                wav.erase(wav.begin(), wav.begin() + static_cast<ptrdiff_t>(cut));
            } else {
                wav.clear();
            }
        } else {
            wav = shared_->speech_tokenizer.decode(
                codes.data(), n_frames, shared_->speech_backend, shared_->speech_workspace.get());
        }
        if (request.progress) request.progress(1.0f);
        return wav;
    }

    bool synthesize_streaming_single_locked(
        const SynthesisRequest& request,
        const AudioChunkCallback& callback
    ) {
        qwen3_tts::Qwen3TTSTalkerPrompt prompt;
        qwen3_tts::Qwen3TTSSamplingParams sampling;
        if (!build_prompt_and_sampling(request, prompt, sampling)) return false;

        const int G = shared_->talker.config.num_code_groups;
        const int upsample_rate = shared_->speech_tokenizer.config.decode_upsample_rate;
        constexpr int kChunkFrames = 25;
        constexpr int kLeftContext = 25;

        const bool prepend_ref = (!prompt.x_vector_only && prompt.ref_code_frames > 0 &&
                                  static_cast<int>(prompt.ref_codes.size()) >= prompt.ref_code_frames * G);
        std::vector<int32_t> all_codes;
        int decoded_frames = 0;
        if (prepend_ref) {
            const size_t ref_elems = static_cast<size_t>(prompt.ref_code_frames) * G;
            all_codes.assign(prompt.ref_codes.begin(), prompt.ref_codes.begin() + ref_elems);
            decoded_frames = prompt.ref_code_frames;
        }

        auto flush_chunk = [&](int total_frames) {
            if (total_frames <= decoded_frames) return;
            const int ctx_frames = std::min(decoded_frames, kLeftContext);
            const int start_frame = decoded_frames - ctx_frames;
            const int slice_frames = total_frames - start_frame;
            std::vector<float> chunk_wav = shared_->speech_tokenizer.decode(
                all_codes.data() + static_cast<size_t>(start_frame) * G,
                slice_frames,
                shared_->speech_backend,
                shared_->speech_workspace.get(),
                slice_frames + 1,
                0);
            const size_t skip = static_cast<size_t>(ctx_frames) * upsample_rate;
            if (chunk_wav.size() > skip) {
                callback(chunk_wav.data() + skip, chunk_wav.size() - skip);
            }
            decoded_frames = total_frames;
        };

        const std::vector<int32_t> codes = shared_->talker.generate(
            prompt,
            sampling,
            shared_->talker_backend,
            rng_,
            shared_->talker_workspace.get(),
            [&](const int32_t* frame_codes, int frame_idx) {
                all_codes.insert(all_codes.end(), frame_codes, frame_codes + G);
                const int total_frames = static_cast<int>(all_codes.size()) / G;
                if (total_frames - decoded_frames >= kChunkFrames) {
                    flush_chunk(total_frames);
                }
                if (request.progress) {
                    const float est = std::min(0.95f, static_cast<float>(frame_idx + 1) / 250.0f);
                    request.progress(est);
                }
            });

        const int final_frames = static_cast<int>(all_codes.size()) / G;
        if (final_frames > decoded_frames) {
            flush_chunk(final_frames);
        }
        if (request.progress) request.progress(1.0f);
        return !codes.empty();
    }

public:

    int32_t output_sample_rate() const override {
        return shared_->speech_tokenizer.config.output_sample_rate;
    }

private:
    std::shared_ptr<Qwen3SharedState> shared_;
    std::vector<float> ref_audio_24k_;
    std::string ref_text_;
    std::string ref_language_;
    bool ref_prepared_ = false;
    std::vector<float> ref_speaker_emb_;
    std::vector<int32_t> ref_codes_;
    int ref_code_frames_ = 0;
    std::mt19937_64 rng_;

    bool ensure_reference_prepared(const std::string& cache_dir) {
        if (ref_prepared_) return true;
        if (ref_audio_24k_.empty()) return false;

        std::filesystem::path cache_file;
        if (!cache_dir.empty()) {
            const uint64_t h = fnv1a_hash(ref_audio_24k_.data(), ref_audio_24k_.size(), ref_text_);
            cache_file = std::filesystem::u8path(cache_dir) / ("qwen3_ref_" + std::to_string(h) + ".bin");
            if (std::filesystem::is_regular_file(cache_file)) {
                std::ifstream in(cache_file, std::ios::binary);
                int32_t emb_dim = 0, n_frames = 0, n_groups = 0;
                if (in.read(reinterpret_cast<char*>(&emb_dim), sizeof(emb_dim)) &&
                    in.read(reinterpret_cast<char*>(&n_frames), sizeof(n_frames)) &&
                    in.read(reinterpret_cast<char*>(&n_groups), sizeof(n_groups)) &&
                    emb_dim == shared_->talker.config.speaker_enc_dim) {
                    ref_speaker_emb_.resize(static_cast<size_t>(emb_dim));
                    in.read(reinterpret_cast<char*>(ref_speaker_emb_.data()), static_cast<std::streamsize>(emb_dim * sizeof(float)));
                    if (n_frames > 0 && n_groups > 0) {
                        ref_code_frames_ = n_frames;
                        ref_codes_.resize(static_cast<size_t>(n_frames) * n_groups);
                        in.read(reinterpret_cast<char*>(ref_codes_.data()), static_cast<std::streamsize>(ref_codes_.size() * sizeof(int32_t)));
                    }
                    if (in) {
                        ref_prepared_ = true;
                        return true;
                    }
                }
            }
        }

        if (shared_->talker.config.has_speaker_encoder) {
            if (!shared_->talker.extract_speaker_embedding(
                    ref_audio_24k_.data(), ref_audio_24k_.size(),
                    shared_->talker_backend, shared_->talker_workspace.get(), ref_speaker_emb_)) {
                return false;
            }
        }

        if (!ref_text_.empty()) {
            ref_codes_ = shared_->speech_tokenizer.encode(
                ref_audio_24k_.data(), ref_audio_24k_.size(),
                ref_code_frames_, shared_->speech_backend, shared_->speech_workspace.get());
            if (ref_codes_.empty() || ref_code_frames_ <= 0) return false;
        }

        if (!cache_file.empty()) {
            std::filesystem::create_directories(cache_file.parent_path());
            std::ofstream out(cache_file, std::ios::binary);
            if (out) {
                const int32_t emb_dim = static_cast<int32_t>(ref_speaker_emb_.size());
                const int32_t n_frames = static_cast<int32_t>(ref_code_frames_);
                const int32_t n_groups = shared_->talker.config.num_code_groups;
                out.write(reinterpret_cast<const char*>(&emb_dim), sizeof(emb_dim));
                out.write(reinterpret_cast<const char*>(&n_frames), sizeof(n_frames));
                out.write(reinterpret_cast<const char*>(&n_groups), sizeof(n_groups));
                if (!ref_speaker_emb_.empty()) {
                    out.write(reinterpret_cast<const char*>(ref_speaker_emb_.data()), static_cast<std::streamsize>(emb_dim * sizeof(float)));
                }
                if (!ref_codes_.empty()) {
                    out.write(reinterpret_cast<const char*>(ref_codes_.data()), static_cast<std::streamsize>(ref_codes_.size() * sizeof(int32_t)));
                }
            }
        }

        ref_prepared_ = true;
        return true;
    }

    bool build_prompt_and_sampling(
        const SynthesisRequest& request,
        qwen3_tts::Qwen3TTSTalkerPrompt& prompt,
        qwen3_tts::Qwen3TTSSamplingParams& sampling
    ) {
        if (request.text.empty()) return false;

        prompt.role_prefix_ids = shared_->tokenizer.encode_role_prefix();
        prompt.target_text_body = shared_->tokenizer.encode(request.text);
        if (prompt.target_text_body.empty()) return false;

        prompt.language = normalize_language_name(request.language);

        const auto get_str = [&](const char* key) -> std::string {
            const auto it = request.string_params.find(key);
            return it != request.string_params.end() ? it->second : "";
        };
        const auto get_flt = [&](const char* key, float def) -> float {
            const auto it = request.float_params.find(key);
            return it != request.float_params.end() ? it->second : def;
        };

        prompt.speaker = get_str("speaker");
        const std::string instruct = get_str("instruct");
        if (!instruct.empty()) {
            prompt.instruct_ids = shared_->tokenizer.encode_instruct_text(instruct);
        }

        bool x_vec_only = (get_flt("x_vector_only", 0.0f) > 0.5f) ||
                          (get_str("x_vector_only") == "true") ||
                          (get_str("x_vector_only") == "1");
        if (ref_text_.empty() && shared_->talker.config.tts_model_type == "base") {
            x_vec_only = true;
        }
        prompt.x_vector_only = x_vec_only;

        bool non_streaming = (shared_->talker.config.tts_model_type != "base");
        if (const auto it = request.float_params.find("non_streaming_mode"); it != request.float_params.end()) {
            non_streaming = (it->second > 0.5f);
        } else {
            const std::string ns_str = get_str("non_streaming_mode");
            if (ns_str == "true" || ns_str == "1") non_streaming = true;
            else if (ns_str == "false" || ns_str == "0") non_streaming = false;
        }
        prompt.non_streaming_mode = non_streaming;

        if (!request.speaker_embedding.empty()) {
            prompt.speaker_embedding = request.speaker_embedding;
        } else if (!ref_speaker_emb_.empty()) {
            prompt.speaker_embedding = ref_speaker_emb_;
        }

        if (!x_vec_only && !ref_text_.empty() && ref_code_frames_ > 0) {
            prompt.ref_text_body = shared_->tokenizer.encode(ref_text_);
            prompt.ref_codes = ref_codes_;
            prompt.ref_code_frames = ref_code_frames_;
        }

        sampling.temperature = get_flt("temperature", 0.9f);
        sampling.top_k = static_cast<int>(get_flt("top_k", 50.0f));
        sampling.top_p = get_flt("top_p", 1.0f);
        sampling.repetition_penalty = get_flt("repetition_penalty", 1.05f);
        sampling.subtalker_temperature = get_flt("subtalker_temperature", 0.9f);
        sampling.subtalker_top_k = static_cast<int>(get_flt("subtalker_top_k", 50.0f));
        sampling.subtalker_top_p = get_flt("subtalker_top_p", 1.0f);
        const float explicit_max = get_flt("max_new_tokens", 0.0f);
        if (explicit_max > 0.0f) {
            sampling.max_new_tokens = std::max(4, static_cast<int>(explicit_max));
        } else {
            const int n_toks = static_cast<int>(prompt.target_text_body.size());
            sampling.max_new_tokens = std::clamp(n_toks * 12 + 80, 128, 2048);
        }
        sampling.greedy_override = (get_flt("greedy", 0.0f) > 0.5f) || (get_str("greedy") == "1");
        sampling.dump_dir = get_str("dump_dir");

        const float seed_val = get_flt("seed", -1.0f);
        if (seed_val >= 0.0f) {
            rng_.seed(static_cast<uint64_t>(seed_val));
        } else if (const char* env_s = std::getenv("QWEN3_TTS_SEED")) {
            rng_.seed(static_cast<uint64_t>(std::strtoull(env_s, nullptr, 10)));
        }

        return true;
    }
};

class Qwen3TTSModel final : public ITTSModel {
public:
    explicit Qwen3TTSModel(std::shared_ptr<Qwen3SharedState> shared)
        : shared_(std::move(shared)) {}

    const TTSCapabilities& capabilities() const override {
        return shared_->caps;
    }

    std::unique_ptr<ITTSSession> create_session() override {
        return std::make_unique<Qwen3TTSSession>(shared_);
    }

private:
    std::shared_ptr<Qwen3SharedState> shared_;
};

} // namespace

std::shared_ptr<ITTSModel> load_model(
    const ModelConfig& config,
    const RuntimeContext& runtime
) {
    auto shared = std::make_shared<Qwen3SharedState>();

    const std::string tok_dir = config.resolve_path(config.models.at("tokenizer")).u8string();
    const std::string talker_path = config.resolve_path(config.models.at("talker")).u8string();
    const std::string st_path = config.resolve_path(config.models.at("speech_tokenizer")).u8string();

    std::string tok_error;
    if (!shared->tokenizer.load_from_dir(tok_dir, tok_error)) {
        std::cerr << "[Qwen3TTS] Tokenizer init failed: " << tok_error << "\n";
        return nullptr;
    }

    const std::string talker_dev = resolve_component_device(runtime, "talker");
    const std::string st_dev = resolve_component_device(runtime, "speech_tokenizer");

    shared->talker_backend = init_backend_for_device(talker_dev, runtime.n_threads);
    if (!shared->talker_backend) {
        std::cerr << "[Qwen3TTS] Failed to initialize talker backend: " << talker_dev << "\n";
        return nullptr;
    }

    if (st_dev == talker_dev) {
        shared->speech_backend = shared->talker_backend;
    } else {
        shared->speech_backend = init_backend_for_device(st_dev, runtime.n_threads);
        if (!shared->speech_backend) {
            std::cerr << "[Qwen3TTS] Failed to initialize speech_tokenizer backend: " << st_dev << "\n";
            return nullptr;
        }
    }

    if (!shared->talker.load(talker_path, shared->talker_backend)) {
        return nullptr;
    }
    if (!shared->speech_tokenizer.load(st_path, shared->speech_backend)) {
        return nullptr;
    }

    shared->talker_workspace = std::make_unique<nn::Workspace>(shared->talker_backend);
    shared->speech_workspace = std::make_unique<nn::Workspace>(shared->speech_backend);

    shared->caps.streaming = true;
    shared->caps.voice_cloning = shared->talker.config.has_speaker_encoder;
    shared->caps.speaker_id = !shared->talker.config.speaker_ids.empty();
    shared->caps.speaker_embedding = shared->talker.config.has_speaker_encoder;
    shared->caps.emotion = true;
    shared->caps.deterministic_seed = true;
    shared->caps.speed_control = false;

    return std::make_shared<Qwen3TTSModel>(std::move(shared));
}

} // namespace tts::qwen3_tts_provider
