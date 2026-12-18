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
        << "  --model-config <json>         Portable MOSS-TTS-Nano model JSON\n"
        << "  --text <text>                 Text to synthesize (CN / EN / mixed)\n"
        << "  --ref-audio <wav>             Reference WAV for zero-shot voice cloning\n"
        << "  --ref-text <text>             Optional reference transcript (triggers continuation mode)\n"
        << "  --output <wav>                Output WAV path (default: scratch/moss_tts_nano_out.wav)\n"
        << "  --device <name>               auto, cpu, CUDA0, ... (default: auto)\n"
        << "  --threads <count>             CPU worker threads (default: 4)\n"
        << "  --stream                      Use streaming synthesis (48 kHz chunks)\n"
        << "  --temp <float>                Audio sampling temperature (default: 0.8)\n"
        << "  --top-p <float>               Audio top-p nucleus sampling (default: 0.95)\n"
        << "  --top-k <int>                 Audio top-k sampling (default: 25)\n"
        << "  --rep-penalty <float>         Audio repetition penalty (default: 1.2)\n"
        << "  --text-temp <float>           Text head temperature (default: 1.0)\n"
        << "  --max-frames <int>            Max new audio frames per chunk (default: 375)\n"
        << "  --nq <int>                    Active RVQ codebooks 1..16 (default: 16)\n"
        << "  --greedy                      Disable sampling (do_sample=false)\n"
        << "  --seed <uint64>               Deterministic RNG seed\n"
        << "  --dump-dir <dir>              Optional directory for parity/debug tensor dumps\n";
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

    std::string model_config = "models/tts/moss_tts_nano/configs/nano-100m-q6.json";
    std::string text = "你好，欢迎体验运行在 GGML-Forge 上的 MOSS-TTS-Nano 超轻量语音合成。";
    std::string ref_audio_path;
    std::string ref_text;
    std::string output_path = "scratch/moss_tts_nano_out.wav";
    std::string device = "auto";
    std::string dump_dir;
    uint32_t threads = 4;
    bool stream = false;
    bool do_sample = true;
    float audio_temp = 0.8f;
    float audio_top_p = 0.95f;
    int audio_top_k = 25;
    float rep_penalty = 1.2f;
    float text_temp = 1.0f;
    int max_frames = 375;
    int nq = 16;
    int64_t seed = -1;

    for (size_t i = 1; i < args.size(); ++i) {
        const auto take = [&](std::string& out) -> bool {
            if (i + 1 >= args.size()) return false;
            out = args[++i];
            return true;
        };
        if (args[i] == "--model-config" || args[i] == "--model") { if (!take(model_config)) return 2; }
        else if (args[i] == "--text") { if (!take(text)) return 2; }
        else if (args[i] == "--ref-audio") { if (!take(ref_audio_path)) return 2; }
        else if (args[i] == "--ref-text") { if (!take(ref_text)) return 2; }
        else if (args[i] == "--output" || args[i] == "--out") { if (!take(output_path)) return 2; }
        else if (args[i] == "--device") { if (!take(device)) return 2; }
        else if (args[i] == "--dump-dir") { if (!take(dump_dir)) return 2; }
        else if (args[i] == "--threads" && i + 1 < args.size()) threads = static_cast<uint32_t>(std::stoul(args[++i]));
        else if (args[i] == "--stream") stream = true;
        else if (args[i] == "--cpu") device = "cpu";
        else if (args[i] == "--greedy") do_sample = false;
        else if ((args[i] == "--temp" || args[i] == "--audio-temp") && i + 1 < args.size()) audio_temp = std::stof(args[++i]);
        else if ((args[i] == "--top-p" || args[i] == "--audio-top-p") && i + 1 < args.size()) audio_top_p = std::stof(args[++i]);
        else if ((args[i] == "--top-k" || args[i] == "--audio-top-k") && i + 1 < args.size()) audio_top_k = std::stoi(args[++i]);
        else if (args[i] == "--rep-penalty" && i + 1 < args.size()) rep_penalty = std::stof(args[++i]);
        else if (args[i] == "--text-temp" && i + 1 < args.size()) text_temp = std::stof(args[++i]);
        else if ((args[i] == "--max-frames" || args[i] == "--max-len") && i + 1 < args.size()) max_frames = std::stoi(args[++i]);
        else if (args[i] == "--nq" && i + 1 < args.size()) nq = std::stoi(args[++i]);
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

    if (!ref_audio_path.empty()) {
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
                ref_text.c_str(), "auto")) {
            std::cerr << "Failed to set voice reference.\n";
            return 1;
        }
    }

    tts_session_set_float_option(session.get(), "do_sample", do_sample ? 1.0f : 0.0f);
    tts_session_set_float_option(session.get(), "audio_temperature", audio_temp);
    tts_session_set_float_option(session.get(), "audio_top_p", audio_top_p);
    tts_session_set_float_option(session.get(), "audio_top_k", static_cast<float>(audio_top_k));
    tts_session_set_float_option(session.get(), "audio_repetition_penalty", rep_penalty);
    tts_session_set_float_option(session.get(), "text_temperature", text_temp);
    tts_session_set_float_option(session.get(), "max_new_frames", static_cast<float>(max_frames));
    tts_session_set_float_option(session.get(), "nq", static_cast<float>(nq));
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
        if (!tts_synthesize_streaming(session.get(), text.c_str(), "auto", 1.0f, cb, &audio_vec)) {
            std::cerr << "Streaming synthesis failed.\n";
            return 1;
        }
    } else {
        int32_t sample_count = 0;
        const float* audio = tts_synthesize(session.get(), text.c_str(), "auto", 1.0f, &sample_count);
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
