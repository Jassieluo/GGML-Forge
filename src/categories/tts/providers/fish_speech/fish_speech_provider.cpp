#include "providers/fish_speech/provider.h"

#include "audio/resample.h"
#include "providers/fish_speech/frontend/fish_tokenizer.h"
#include "providers/fish_speech/models/dac_codec.h"
#include "providers/fish_speech/models/dual_ar.h"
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
#include <regex>
#include <string>
#include <vector>

namespace tts::fish_speech_provider {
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

std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::vector<std::string> split_and_batch_speakers(const std::string& text, size_t max_bytes = 200) {
    static const std::regex kSpkRe(R"(<\|speaker:\d+\|>)");
    std::sregex_token_iterator it(text.begin(), text.end(), kSpkRe, {-1, 0});
    std::sregex_token_iterator end;

    std::vector<std::string> parts;
    for (; it != end; ++it) {
        parts.push_back(it->str());
    }

    std::vector<std::string> turns;
    for (size_t i = 0; i < parts.size();) {
        const std::string p = trim_copy(parts[i]);
        if (!p.empty() && std::regex_match(p, kSpkRe)) {
            if (i + 1 < parts.size()) {
                turns.push_back(trim_copy(p + parts[i + 1]));
                i += 2;
            } else {
                turns.push_back(p);
                ++i;
            }
        } else {
            ++i;
        }
    }

    if (turns.empty()) {
        return {text};
    }

    std::vector<std::string> batches;
    std::string cur;
    size_t cur_turns = 0;
    for (const auto& turn : turns) {
        const bool exceed_cnt = (cur_turns >= 5);
        const bool exceed_bytes = (!cur.empty() && cur.size() + 1 + turn.size() > max_bytes);
        if (exceed_cnt || exceed_bytes) {
            batches.push_back(cur);
            cur = turn;
            cur_turns = 1;
        } else {
            if (!cur.empty()) cur.push_back('\n');
            cur += turn;
            ++cur_turns;
        }
    }
    if (!cur.empty()) batches.push_back(cur);
    return batches;
}

void append_text_tokens(
    const fish_speech::FishTokenizer& tok,
    const std::string& text,
    int num_codebooks,
    std::vector<int32_t>& prompt_matrix,
    int& prompt_len
) {
    const auto ids = tok.encode(text);
    const int stride = num_codebooks + 1;
    const size_t old_sz = prompt_matrix.size();
    prompt_matrix.resize(old_sz + ids.size() * static_cast<size_t>(stride), 0);
    for (size_t i = 0; i < ids.size(); ++i) {
        prompt_matrix[old_sz + i * static_cast<size_t>(stride)] = ids[i];
    }
    prompt_len += static_cast<int>(ids.size());
}

void append_vq_tokens(
    int semantic_begin_id,
    const int32_t* frame_major_codes,
    int n_frames,
    int num_codebooks,
    std::vector<int32_t>& prompt_matrix,
    int& prompt_len
) {
    const int stride = num_codebooks + 1;
    const size_t old_sz = prompt_matrix.size();
    prompt_matrix.resize(old_sz + static_cast<size_t>(n_frames) * stride, 0);
    for (int t = 0; t < n_frames; ++t) {
        const int32_t* src = frame_major_codes + static_cast<size_t>(t) * num_codebooks;
        int32_t* dst = prompt_matrix.data() + old_sz + static_cast<size_t>(t) * stride;
        dst[0] = src[0] + semantic_begin_id;
        for (int c = 0; c < num_codebooks; ++c) {
            dst[1 + c] = src[c];
        }
    }
    prompt_len += n_frames;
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

struct FishSpeechSharedState {
    fish_speech::FishTokenizer tokenizer;
    fish_speech::DualARModel lm;
    fish_speech::DACCodec dac;
    ggml_backend_t lm_backend = nullptr;
    ggml_backend_t dac_backend = nullptr;
    std::unique_ptr<nn::Workspace> lm_workspace;
    std::unique_ptr<nn::Workspace> dac_workspace;
    TTSCapabilities caps{};
    std::mutex mutex;

    FishSpeechSharedState() {
        ggml_ops_ext::acquire_ops_hook();
    }

    ~FishSpeechSharedState() {
        lm_workspace.reset();
        dac_workspace.reset();
        if (dac_backend && dac_backend != lm_backend) {
            ggml_backend_free(dac_backend);
        }
        if (lm_backend) {
            ggml_backend_free(lm_backend);
        }
        ggml_ops_ext::release_ops_hook();
    }
};

class FishSpeechSession final : public ITTSSession {
public:
    explicit FishSpeechSession(std::shared_ptr<FishSpeechSharedState> shared)
        : shared_(std::move(shared)), rng_(std::random_device{}()) {}

    bool set_reference(const VoiceReference& reference) override {
        if (reference.audio.empty() || reference.sample_rate <= 0) return false;
        std::lock_guard<std::mutex> lock(shared_->mutex);
        const int target_sr = shared_->dac.config.sample_rate;
        if (reference.sample_rate == target_sr) {
            ref_audio_44k_ = reference.audio;
        } else {
            ref_audio_44k_ = forge::media::resample_mono(
                reference.audio.data(), reference.audio.size(), reference.sample_rate, target_sr);
        }
        ref_text_ = reference.text;
        ref_prepared_ = false;
        ref_codes_.clear();
        ref_frames_ = 0;
        return !ref_audio_44k_.empty();
    }

    bool prepare_reference(const std::string& cache_directory) override {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        return ensure_reference_prepared(cache_directory);
    }

    std::vector<float> synthesize(const SynthesisRequest& request) override {
        std::lock_guard<std::mutex> lock(shared_->mutex);
        if (request.text.empty()) return {};

        fish_speech::DualARGenerationParams params;
        uint64_t seed = 0;
        int chunk_bytes = 200;
        parse_options(request, params, seed, chunk_bytes);

        const bool has_ref = !ref_audio_44k_.empty();
        if (has_ref && !ensure_reference_prepared("")) {
            return {};
        }

        const int C = shared_->lm.config.num_codebooks;
        const auto batches = split_and_batch_speakers(request.text, static_cast<size_t>(std::max(32, chunk_bytes)));

        std::vector<int32_t> all_codes;
        int total_frames = 0;
        const bool multi_batch = batches.size() > 1;

        for (size_t bi = 0; bi < batches.size(); ++bi) {
            std::vector<int32_t> prompt_mat;
            int prompt_len = 0;
            build_batch_prompt(has_ref, batches[bi], prompt_mat, prompt_len);
            if (prompt_len <= 0) return {};

            rng_.seed(seed + static_cast<uint64_t>(bi));
            if (request.progress) request.progress(0.05f);

            fish_speech::DualARGenerationParams batch_params = params;
            if (multi_batch && !params.dump_dir.empty()) {
                batch_params.dump_dir = params.dump_dir + "/batch_" + std::to_string(bi);
            }

            const auto gen = shared_->lm.generate(
                prompt_mat, prompt_len, batch_params, shared_->lm_backend, rng_,
                shared_->lm_workspace.get(), nullptr);
            if (gen.generated_frames <= 0 || gen.codes.empty()) return {};

            all_codes.insert(all_codes.end(), gen.codes.begin(), gen.codes.end());
            total_frames += gen.generated_frames;
        }

        if (request.progress) request.progress(0.85f);
        std::vector<float> wav = shared_->dac.decode(
            all_codes.data(), total_frames, shared_->dac_backend, shared_->dac_workspace.get());
        (void)C;
        if (request.progress) request.progress(1.0f);
        return wav;
    }

    bool synthesize_streaming(
        const SynthesisRequest& request,
        AudioChunkCallback callback
    ) override {
        if (!callback || request.text.empty()) return false;
        std::lock_guard<std::mutex> lock(shared_->mutex);

        fish_speech::DualARGenerationParams params;
        uint64_t seed = 0;
        int chunk_bytes = 200;
        parse_options(request, params, seed, chunk_bytes);

        const bool has_ref = !ref_audio_44k_.empty();
        if (has_ref && !ensure_reference_prepared("")) {
            return false;
        }

        const int C = shared_->lm.config.num_codebooks;
        const int flen = shared_->dac.config.frame_length;
        const int stream_step = std::max(1, params.chunk_frames > 0 ? params.chunk_frames : 8);
        constexpr int kLeftCtxFrames = 32;

        const auto batches = split_and_batch_speakers(request.text, static_cast<size_t>(std::max(32, chunk_bytes)));
        int total_generated = 0;

        for (size_t bi = 0; bi < batches.size(); ++bi) {
            std::vector<int32_t> prompt_mat;
            int prompt_len = 0;
            build_batch_prompt(has_ref, batches[bi], prompt_mat, prompt_len);
            if (prompt_len <= 0) return false;

            rng_.seed(seed + static_cast<uint64_t>(bi));
            std::vector<int32_t> batch_codes;
            int decoded_frames = 0;

            auto flush_chunk = [&]() {
                const int total_frames = static_cast<int>(batch_codes.size()) / C;
                if (total_frames <= decoded_frames) return;
                const int ctx_frames = std::min(decoded_frames, kLeftCtxFrames);
                const int start_frame = decoded_frames - ctx_frames;
                const int slice_frames = total_frames - start_frame;

                std::vector<float> chunk_wav = shared_->dac.decode(
                    batch_codes.data() + static_cast<size_t>(start_frame) * C,
                    slice_frames,
                    shared_->dac_backend,
                    shared_->dac_workspace.get(),
                    slice_frames + 1,
                    0);
                const size_t skip = static_cast<size_t>(ctx_frames) * flen;
                if (chunk_wav.size() > skip) {
                    callback(chunk_wav.data() + skip, chunk_wav.size() - skip);
                }
                decoded_frames = total_frames;
            };

            const auto gen = shared_->lm.generate(
                prompt_mat,
                prompt_len,
                params,
                shared_->lm_backend,
                rng_,
                shared_->lm_workspace.get(),
                [&](const int32_t* frame_codes, int num_codebooks, int frame_idx) {
                    batch_codes.insert(batch_codes.end(), frame_codes, frame_codes + num_codebooks);
                    if ((frame_idx + 1) % stream_step == 0) {
                        flush_chunk();
                    }
                    if (request.progress) {
                        request.progress(std::min(0.95f, static_cast<float>(frame_idx + 1) / 200.0f));
                    }
                });
            flush_chunk();
            total_generated += gen.generated_frames;
        }

        if (request.progress) request.progress(1.0f);
        return total_generated > 0;
    }

    int32_t output_sample_rate() const override {
        return shared_->dac.config.sample_rate;
    }

private:
    std::shared_ptr<FishSpeechSharedState> shared_;
    std::mt19937_64 rng_;
    std::vector<float> ref_audio_44k_;
    std::string ref_text_;
    std::vector<int32_t> ref_codes_;
    int ref_frames_ = 0;
    bool ref_prepared_ = false;

    bool ensure_reference_prepared(const std::string& cache_dir) {
        if (ref_prepared_ && ref_frames_ > 0) return true;
        if (ref_audio_44k_.empty()) return false;

        std::filesystem::path cache_file;
        if (!cache_dir.empty()) {
            const uint64_t key = fnv1a_hash(ref_audio_44k_.data(), ref_audio_44k_.size(), ref_text_);
            cache_file = std::filesystem::u8path(cache_dir) / ("fish_ref_" + std::to_string(key) + ".bin");
            if (std::filesystem::is_regular_file(cache_file)) {
                std::ifstream in(cache_file, std::ios::binary | std::ios::ate);
                if (in) {
                    const size_t bytes = static_cast<size_t>(in.tellg());
                    const int C = 1 + shared_->dac.config.n_codebooks;
                    if (bytes > 0 && bytes % (sizeof(int32_t) * static_cast<size_t>(C)) == 0) {
                        in.seekg(0);
                        ref_codes_.resize(bytes / sizeof(int32_t));
                        in.read(reinterpret_cast<char*>(ref_codes_.data()), static_cast<std::streamsize>(bytes));
                        ref_frames_ = static_cast<int>(ref_codes_.size()) / C;
                        ref_prepared_ = true;
                        return true;
                    }
                }
            }
        }

        ref_codes_ = shared_->dac.encode(
            ref_audio_44k_.data(), ref_audio_44k_.size(), ref_frames_,
            shared_->dac_backend, shared_->dac_workspace.get());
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

    void build_batch_prompt(
        bool has_ref,
        const std::string& batch_text,
        std::vector<int32_t>& prompt_matrix,
        int& prompt_len
    ) const {
        prompt_matrix.clear();
        prompt_len = 0;
        const auto& tok = shared_->tokenizer;
        const int C = shared_->lm.config.num_codebooks;

        if (has_ref && ref_frames_ > 0) {
            static const std::regex kHasSpk(R"(<\|speaker:\d+\|>)");
            std::string ref_prompt_txt = ref_text_;
            if (!std::regex_search(ref_prompt_txt, kHasSpk)) {
                ref_prompt_txt = "<|speaker:0|>" + ref_prompt_txt;
            }
            const std::string sys_pre =
                "<|im_start|>system\n"
                "convert the provided text to speech reference to the following:\n\nText:\n" +
                ref_prompt_txt +
                "\n\nSpeech:\n";
            append_text_tokens(tok, sys_pre, C, prompt_matrix, prompt_len);
            append_vq_tokens(
                shared_->lm.config.semantic_begin_id,
                ref_codes_.data(), ref_frames_, C, prompt_matrix, prompt_len);
            append_text_tokens(tok, "<|im_end|>\n", C, prompt_matrix, prompt_len);
        } else {
            append_text_tokens(
                tok,
                "<|im_start|>system\nconvert the provided text to speech<|im_end|>\n",
                C, prompt_matrix, prompt_len);
        }

        append_text_tokens(
            tok,
            "<|im_start|>user\n" + batch_text + "<|im_end|>\n",
            C, prompt_matrix, prompt_len);
        append_text_tokens(
            tok,
            "<|im_start|>assistant\n<|voice|>",
            C, prompt_matrix, prompt_len);
    }

    void parse_options(
        const SynthesisRequest& request,
        fish_speech::DualARGenerationParams& params,
        uint64_t& seed,
        int& chunk_bytes
    ) {
        const auto get_flt = [&](const char* k, float def) -> float {
            const auto it = request.float_params.find(k);
            return it != request.float_params.end() ? it->second : def;
        };
        const auto get_str = [&](const char* k) -> std::string {
            const auto it = request.string_params.find(k);
            return it != request.string_params.end() ? it->second : std::string{};
        };

        params.max_new_tokens = std::max(1, static_cast<int>(get_flt("max_new_tokens", get_flt("max_len", 1024.0f))));
        params.temperature = std::clamp(get_flt("temperature", 0.7f), 1e-4f, 1.99f);
        params.top_p = std::clamp(get_flt("top_p", 0.7f), 1e-3f, 1.0f);
        params.top_k = std::max(1, static_cast<int>(get_flt("top_k", 30.0f)));
        params.ras_win_size = std::max(1, static_cast<int>(get_flt("ras_win_size", 10.0f)));
        params.chunk_frames = static_cast<int>(get_flt("stream_chunk_frames", 8.0f));
        params.dump_dir = get_str("dump_dir");
        chunk_bytes = static_cast<int>(get_flt("chunk_length", 200.0f));

        const float seed_opt = get_flt("seed", -1.0f);
        if (seed_opt >= 0.0f) {
            seed = static_cast<uint64_t>(seed_opt);
        } else if (const char* env_s = std::getenv("FISH_SPEECH_SEED")) {
            seed = static_cast<uint64_t>(std::strtoull(env_s, nullptr, 10));
        } else {
            seed = std::random_device{}();
        }
    }
};

class FishSpeechModel final : public ITTSModel {
public:
    explicit FishSpeechModel(std::shared_ptr<FishSpeechSharedState> shared)
        : shared_(std::move(shared)) {}

    const TTSCapabilities& capabilities() const override {
        return shared_->caps;
    }

    std::unique_ptr<ITTSSession> create_session() override {
        return std::make_unique<FishSpeechSession>(shared_);
    }

private:
    std::shared_ptr<FishSpeechSharedState> shared_;
};

} // namespace

std::shared_ptr<ITTSModel> load_model(
    const ModelConfig& config,
    const RuntimeContext& runtime
) {
    auto shared = std::make_shared<FishSpeechSharedState>();

    const std::string tok_path = config.resolve_path(config.models.at("tokenizer")).u8string();
    const std::string lm_path = config.resolve_path(config.models.at("lm")).u8string();
    const std::string dac_path = config.resolve_path(config.models.at("dac")).u8string();

    std::string tok_err;
    if (!shared->tokenizer.load_from_path(tok_path, tok_err)) {
        std::cerr << "[FishSpeech] Tokenizer load failed: " << tok_err << std::endl;
        return nullptr;
    }

    const std::string lm_dev = resolve_component_device(runtime, "lm");
    const std::string dac_dev = resolve_component_device(runtime, "dac");

    shared->lm_backend = init_backend_for_device(lm_dev, runtime.n_threads);
    if (!shared->lm_backend) {
        std::cerr << "[FishSpeech] Failed to initialize LM backend: " << lm_dev << std::endl;
        return nullptr;
    }
    if (dac_dev == lm_dev) {
        shared->dac_backend = shared->lm_backend;
    } else {
        shared->dac_backend = init_backend_for_device(dac_dev, runtime.n_threads);
        if (!shared->dac_backend) {
            std::cerr << "[FishSpeech] Failed to initialize DAC backend: " << dac_dev << std::endl;
            return nullptr;
        }
    }

    if (!shared->lm.load(lm_path, shared->lm_backend)) {
        return nullptr;
    }
    if (!shared->dac.load(dac_path, shared->dac_backend)) {
        return nullptr;
    }

    shared->lm_workspace = std::make_unique<nn::Workspace>(shared->lm_backend);
    shared->dac_workspace = std::make_unique<nn::Workspace>(shared->dac_backend);

    shared->caps.streaming = true;
    shared->caps.voice_cloning = true;
    shared->caps.speaker_id = false;
    shared->caps.speaker_embedding = false;
    shared->caps.emotion = true;
    shared->caps.deterministic_seed = true;
    shared->caps.speed_control = false;

    return std::make_shared<FishSpeechModel>(std::move(shared));
}

} // namespace tts::fish_speech_provider
