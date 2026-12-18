#include "categories/tts/tts.h"
#include "domains/audio/io/audio_io.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include "io/fs.h"
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>

static std::string utf16_to_utf8(const std::wstring& value) {
    if (value.empty()) return {};
    const int size = WideCharToMultiByte(CP_UTF8, 0, value.data(), static_cast<int>(value.size()), nullptr, 0, nullptr, nullptr);
    std::string result(static_cast<size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, value.data(), static_cast<int>(value.size()), result.data(), size, nullptr, nullptr);
    return result;
}
#endif

namespace {

struct RuntimeDeleter { void operator()(ggml_runtime_ptr value) const { ggml_runtime_free(value); } };
struct ModelDeleter { void operator()(tts_model_ptr value) const { tts_free_model(value); } };
struct SessionDeleter { void operator()(tts_session_ptr value) const { tts_free_session(value); } };

using Runtime = std::unique_ptr<ggml_runtime, RuntimeDeleter>;
using Model = std::unique_ptr<tts_model, ModelDeleter>;
using Session = std::unique_ptr<tts_session, SessionDeleter>;

void print_usage(const char* executable) {
    std::cout
        << "Usage: " << executable << " [options]\n"
        << "  --model-config <json>         Portable IndexTTS-2.5 model JSON\n"
        << "  --text <text>                 Text to synthesize\n"
        << "  --ref-audio <wav>             Speaker reference WAV (required)\n"
        << "  --lang <code>                 Language code (zh, en, ja, yue, es, ...; default: zh)\n"
        << "  --emo-audio <wav>             Optional emotion reference WAV\n"
        << "  --emo-alpha <float>           Emotion blending alpha (default: 1.0)\n"
        << "  --emo-vector <csv8>           8-dim emotion weights (h,a,s,f,d,m,su,c)\n"
        << "  --diffusion-steps <int>       CFM Euler steps (default: 25)\n"
        << "  --cfg-rate <float>            CFG guidance rate (default: 0.7)\n"
        << "  --duration-factor <float>     Duration scaling factor (default: 1.0)\n"
        << "  --temp <float>                GPT sampling temperature (default: 0.8)\n"
        << "  --top-p <float>               Top-p nucleus sampling (default: 0.8)\n"
        << "  --top-k <int>                 Top-k sampling (default: 30)\n"
        << "  --max-tokens <int>            Max mel tokens per segment (default: 1500)\n"
        << "  --device <name>               auto, cpu, CUDA0, ... (default: auto)\n"
        << "  --threads <count>             CPU worker threads (default: 4)\n"
        << "  --stream                      Use streaming synthesis (22.05 kHz chunks)\n"
        << "  --seed <uint64>               Deterministic RNG seed\n"
        << "  --dump-dir <dir>              Optional directory for parity tensor dumps\n"
        << "  --output <wav>                Output WAV path (default: scratch/indextts_out.wav)\n";
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args;
#ifdef _WIN32
    int wide_argc = 0;
    wchar_t** wide_argv = CommandLineToArgvW(GetCommandLineW(), &wide_argc);
    if (wide_argv) {
        for (int i = 0; i < wide_argc; ++i) args.push_back(utf16_to_utf8(wide_argv[i]));
        LocalFree(wide_argv);
    }
#else
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
#endif

    std::string model_config = "models/tts/indextts/configs/indextts-2.5-q4.json";
    std::string text = "你好，欢迎体验基于 GGML-Forge 运行的 IndexTTS 2.5 情感语音合成。";
    std::string ref_audio_path = "models/tts/gpt_sovits/voices/doubao/audios/平静.wav";
    std::string lang = "zh";
    std::string emo_audio;
    float emo_alpha = 1.0f;
    std::string emo_vector;
    int diffusion_steps = 25;
    float cfg_rate = 0.7f;
    float duration_factor = 1.0f;
    float temperature = 0.8f;
    float top_p = 0.8f;
    int top_k = 30;
    int max_tokens = 1500;
    std::string device = "auto";
    uint32_t threads = 4;
    bool stream = false;
    int64_t seed = -1;
    std::string dump_dir;
    std::string output_path = "scratch/indextts_out.wav";

    for (size_t i = 1; i < args.size(); ++i) {
        const auto take = [&](std::string& out) -> bool {
            if (i + 1 >= args.size()) return false;
            out = args[++i];
            return true;
        };
        if (args[i] == "--model-config" || args[i] == "--model") { if (!take(model_config)) return 2; }
        else if (args[i] == "--text") { if (!take(text)) return 2; }
        else if (args[i] == "--ref-audio") { if (!take(ref_audio_path)) return 2; }
        else if (args[i] == "--lang") { if (!take(lang)) return 2; }
        else if (args[i] == "--emo-audio") { if (!take(emo_audio)) return 2; }
        else if (args[i] == "--emo-vector") { if (!take(emo_vector)) return 2; }
        else if (args[i] == "--output" || args[i] == "--out") { if (!take(output_path)) return 2; }
        else if (args[i] == "--device") { if (!take(device)) return 2; }
        else if (args[i] == "--dump-dir") { if (!take(dump_dir)) return 2; }
        else if (args[i] == "--emo-alpha" && i + 1 < args.size()) emo_alpha = std::stof(args[++i]);
        else if (args[i] == "--diffusion-steps" && i + 1 < args.size()) diffusion_steps = std::stoi(args[++i]);
        else if (args[i] == "--cfg-rate" && i + 1 < args.size()) cfg_rate = std::stof(args[++i]);
        else if (args[i] == "--duration-factor" && i + 1 < args.size()) duration_factor = std::stof(args[++i]);
        else if (args[i] == "--temp" && i + 1 < args.size()) temperature = std::stof(args[++i]);
        else if (args[i] == "--top-p" && i + 1 < args.size()) top_p = std::stof(args[++i]);
        else if (args[i] == "--top-k" && i + 1 < args.size()) top_k = std::stoi(args[++i]);
        else if ((args[i] == "--max-tokens" || args[i] == "--max-len") && i + 1 < args.size()) max_tokens = std::stoi(args[++i]);
        else if (args[i] == "--threads" && i + 1 < args.size()) threads = static_cast<uint32_t>(std::stoul(args[++i]));
        else if (args[i] == "--stream") stream = true;
        else if (args[i] == "--cpu") device = "cpu";
        else if (args[i] == "--seed" && i + 1 < args.size()) seed = std::stoll(args[++i]);
        else if (args[i] == "--help" || args[i] == "-h") { print_usage(args[0].c_str()); return 0; }
        else { std::cerr << "Unknown or incomplete option: " << args[i] << '\n'; return 2; }
    }

    ggml_runtime_params params = ggml_runtime_default_params();
    params.device = device.c_str();
    params.n_threads = threads;
    Runtime runtime(ggml_runtime_create(params));
    if (!runtime) return 1;

    Model model(tts_load_model(runtime.get(), model_config.c_str()));
    if (!model) return 1;
    std::cout << "Loaded " << tts_model_get_name(model.get())
              << " (" << tts_model_get_provider(model.get())
              << ") on " << ggml_runtime_get_device(runtime.get()) << std::endl;

    Session session(tts_create_session(model.get()));
    if (!session) return 1;

    std::vector<float> ref_wav;
    uint32_t ref_sr = 0;
    std::string media_err;
    if (!domains::audio::load_wav_mono(
            io::utf8_to_path(ref_audio_path), ref_wav, ref_sr, media_err)) {
        std::cerr << "Failed to load reference WAV: " << media_err << '\n';
        return 1;
    }
    if (!tts_session_set_reference(
            session.get(), ref_wav.data(), ref_wav.size(), static_cast<int32_t>(ref_sr),
            "", lang.c_str())) {
        std::cerr << "Failed to set voice reference.\n";
        return 1;
    }

    tts_session_set_float_option(session.get(), "temperature", temperature);
    tts_session_set_float_option(session.get(), "top_p", top_p);
    tts_session_set_float_option(session.get(), "top_k", static_cast<float>(top_k));
    tts_session_set_float_option(session.get(), "max_new_tokens", static_cast<float>(max_tokens));
    tts_session_set_float_option(session.get(), "diffusion_steps", static_cast<float>(diffusion_steps));
    tts_session_set_float_option(session.get(), "cfg_rate", cfg_rate);
    tts_session_set_float_option(session.get(), "duration_factor", duration_factor);
    tts_session_set_float_option(session.get(), "emo_alpha", emo_alpha);
    if (!emo_audio.empty()) tts_session_set_string_option(session.get(), "emo_audio", emo_audio.c_str());
    if (!emo_vector.empty()) tts_session_set_string_option(session.get(), "emo_vector", emo_vector.c_str());
    if (seed >= 0) tts_session_set_float_option(session.get(), "seed", static_cast<float>(seed));
    if (!dump_dir.empty()) tts_session_set_string_option(session.get(), "dump_dir", dump_dir.c_str());

    const auto start = std::chrono::steady_clock::now();
    std::vector<float> audio_vec;
    const int32_t sample_rate = tts_session_get_output_sample_rate(session.get());

    if (stream) {
        auto cb = [](const float* samples, size_t count, void* user_data) {
            auto* out = static_cast<std::vector<float>*>(user_data);
            out->insert(out->end(), samples, samples + count);
        };
        if (!tts_synthesize_streaming(session.get(), text.c_str(), lang.c_str(), 1.0f, cb, &audio_vec)) {
            std::cerr << "Streaming synthesis failed.\n";
            return 1;
        }
    } else {
        int32_t sample_count = 0;
        const float* audio = tts_synthesize(session.get(), text.c_str(), lang.c_str(), 1.0f, &sample_count);
        if (!audio || sample_count <= 0) {
            std::cerr << "Synthesis failed.\n";
            return 1;
        }
        audio_vec.assign(audio, audio + sample_count);
    }

    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double dur = static_cast<double>(audio_vec.size()) / static_cast<double>(sample_rate);
    double sum_sq = 0.0;
    float peak = 0.0f;
    for (float s : audio_vec) {
        sum_sq += static_cast<double>(s) * s;
        peak = std::max(peak, std::abs(s));
    }
    const double rms = std::sqrt(sum_sq / std::max<size_t>(1, audio_vec.size()));

    const std::filesystem::path out_p = io::utf8_to_path(output_path);
    if (out_p.has_parent_path()) std::filesystem::create_directories(out_p.parent_path());
    std::string io_err;
    if (!domains::audio::save_wav_pcm16_mono(out_p, audio_vec.data(), audio_vec.size(), static_cast<uint32_t>(sample_rate), io_err)) {
        std::cerr << "Failed to save WAV: " << io_err << '\n';
        return 1;
    }

    std::cout << "Saved " << out_p.string()
              << " (" << audio_vec.size() << " samples @ " << sample_rate << " Hz, dur=" << dur
              << "s, elapsed=" << elapsed << "s, RTF=" << (dur > 0.0 ? elapsed / dur : 0.0)
              << ", RMS=" << rms << ", peak=" << peak << ")" << std::endl;
    return 0;
}
