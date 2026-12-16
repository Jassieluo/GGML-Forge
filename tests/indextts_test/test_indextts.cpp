#include "audio/audio_io.h"
#include "audio/resample.h"
#include "categories/tts/tts.h"
#include "providers/indextts/frontend/audio_features.h"
#include "providers/indextts/frontend/tiktoken_tokenizer.h"
#include "providers/indextts/models/bigvgan.h"
#include "providers/indextts/models/campplus.h"
#include "providers/indextts/models/s2mel.h"
#include "providers/indextts/models/semantic_codec.h"
#include "providers/indextts/models/unified_voice.h"
#include "providers/indextts/models/w2v_bert.h"

#include "nn/nn.h"
#include "ops/ops.h"

#ifdef _WIN32
#define INDEXTTS_OPS_IMPORT extern "C" __declspec(dllimport)
#else
#define INDEXTTS_OPS_IMPORT extern "C"
#endif
INDEXTTS_OPS_IMPORT void ggml_ops_ext_cpu_init();
#ifdef INDEXTTS_TEST_CUDA
INDEXTTS_OPS_IMPORT void ggml_ops_ext_cuda_init();
#endif
#ifdef INDEXTTS_TEST_SYCL
INDEXTTS_OPS_IMPORT void ggml_ops_ext_sycl_init();
#endif

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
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

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        ++g_failures;
    }
}

template <typename T>
std::vector<T> read_bin(const std::string& path) {
    std::ifstream in(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!in) return {};
    const size_t bytes = static_cast<size_t>(in.tellg());
    in.seekg(0);
    std::vector<T> data(bytes / sizeof(T));
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes));
    return data;
}

template <typename T>
bool write_bin(const std::string& path, const std::vector<T>& data) {
    std::ofstream out(std::filesystem::u8path(path), std::ios::binary);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(T)));
    return static_cast<bool>(out);
}

ggml_backend_t init_parity_backend(const std::string& device) {
    ggml_backend_load_all();
    ggml_ops_ext_cpu_init();
#ifdef INDEXTTS_TEST_CUDA
    ggml_ops_ext_cuda_init();
#endif
#ifdef INDEXTTS_TEST_SYCL
    ggml_ops_ext_sycl_init();
#endif
    ggml_ops_ext::acquire_ops_hook();
    ggml_backend_dev_t dev = nullptr;
    if (device == "cpu" || device.empty()) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    } else if (device == "auto") {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto* d = ggml_backend_dev_get(i);
            if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) { dev = d; break; }
        }
        if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    } else {
        dev = ggml_backend_dev_by_name(device.c_str());
    }
    return dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
}

int run_parity(const std::vector<std::string>& args) {
    if (args.size() < 3) return 2;
    const std::string& mode = args[2];

    if (mode == "tok" && args.size() >= 5) {
        indextts::TiktokenTokenizer tok;
        std::string err;
        if (!tok.load_from_path(args[3], err)) { std::cerr << err << "\n"; return 1; }
        std::ifstream in(std::filesystem::u8path(args[4]), std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto ids = tok.encode(text);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) std::cout << ',';
            std::cout << ids[i];
        }
        std::cout << '\n';
        return 0;
    }

    if (mode == "dsp" && args.size() >= 7) {
        // args: --parity dsp <ref.wav> <out_seamless.f32> <out_kaldi.f32> <out_mel.f32>
        std::vector<float> wav;
        uint32_t sr = 0;
        std::string err;
        if (!forge::media::load_wav_mono(std::filesystem::u8path(args[3]), wav, sr, err)) return 1;
        auto w16 = (sr == 16000) ? wav : forge::media::resample_mono(wav.data(), wav.size(), static_cast<int32_t>(sr), 16000);
        auto w22 = (sr == 22050) ? wav : forge::media::resample_mono(wav.data(), wav.size(), static_cast<int32_t>(sr), 22050);
        int sf = 0, kf = 0, mf = 0;
        const auto s_f = indextts::dsp::extract_seamless_fbank(w16.data(), w16.size(), sf);
        const auto k_f = indextts::dsp::extract_kaldi_fbank(w16.data(), w16.size(), kf);
        const auto m_f = indextts::dsp::extract_bigvgan_mel(w22.data(), w22.size(), mf);
        std::cout << "seamless_frames=" << sf << " kaldi_frames=" << kf << " mel_frames=" << mf << "\n";
        return (write_bin(args[4], s_f) && write_bin(args[5], k_f) && write_bin(args[6], m_f)) ? 0 : 1;
    }

    if (mode == "w2v_bert" && args.size() >= 7) {
        // args: --parity w2v_bert <gguf> <in_feat.f32> <frames> <out.f32> [device]
        ggml_backend_t b = init_parity_backend(args.size() >= 8 ? args[7] : "cpu");
        if (!b) return 1;
        indextts::IndexW2VBertModel m;
        if (!m.load(args[3], b)) return 1;
        auto feat = read_bin<float>(args[4]);
        int frames = std::stoi(args[5]);
        nn::Workspace ws(b);
        auto out = m.encode(feat.data(), frames, b, &ws);
        return write_bin(args[6], out) ? 0 : 1;
    }

    if (mode == "campplus" && args.size() >= 7) {
        ggml_backend_t b = init_parity_backend(args.size() >= 8 ? args[7] : "CUDA0");
        if (!b) return 1;
        indextts::IndexCAMPPlusModel m;
        if (!m.load(args[3], b)) return 1;
        auto feat = read_bin<float>(args[4]);
        int frames = std::stoi(args[5]);
        nn::Workspace ws(b);
        auto out = m.encode(feat.data(), frames, b, &ws);
        return write_bin(args[6], out) ? 0 : 1;
    }

    if (mode == "codec" && args.size() >= 6) {
        ggml_backend_t b = init_parity_backend(args.size() >= 7 ? args[6] : "CUDA0");
        if (!b) return 1;
        indextts::IndexSemanticCodecModel m;
        if (!m.load(args[3], b)) return 1;
        auto codes = read_bin<int32_t>(args[4]);
        nn::Workspace ws(b);
        auto out = m.decode(codes.data(), static_cast<int>(codes.size()), b, &ws);
        return write_bin(args[5], out) ? 0 : 1;
    }

    if (mode == "bigvgan" && args.size() >= 7) {
        ggml_backend_t b = init_parity_backend(args.size() >= 8 ? args[7] : "CUDA0");
        if (!b) return 1;
        indextts::IndexBigVGANModel m;
        if (!m.load(args[3], b)) return 1;
        auto mel = read_bin<float>(args[4]);
        int frames = std::stoi(args[5]);
        nn::Workspace ws(b);
        auto wav = m.decode(mel.data(), frames, b, &ws);
        return write_bin(args[6], wav) ? 0 : 1;
    }

    if (mode == "s2mel" && args.size() >= 10) {
        // args: --parity s2mel <gguf> <spk_w2v.f32> <spk_w2v_frames> <s_infer.f32> <s_frames> <ref_mel.f32> <prompt_frames> <style.f32> <target_len> <out_mel.f32> <dump_dir> [device]
        if (args.size() < 15) return 2;
        ggml_backend_t b = init_parity_backend(args.size() >= 16 ? args[15] : "CUDA0");
        if (!b) return 1;
        indextts::IndexS2MelModel m;
        if (!m.load(args[3], b)) return 1;
        auto spk_w2v = read_bin<float>(args[4]);
        int spk_frames = std::stoi(args[5]);
        auto s_infer = read_bin<float>(args[6]);
        int s_frames = std::stoi(args[7]);
        auto ref_mel = read_bin<float>(args[8]);
        int prompt_frames = std::stoi(args[9]);
        auto style = read_bin<float>(args[10]);
        int target_len = std::stoi(args[11]);
        std::string dump_dir = args[13];
        nn::Workspace ws(b);
        auto prompt_cond = m.regulate_length(spk_w2v.data(), spk_frames, prompt_frames, b, &ws);
        auto gen_cond = m.regulate_length(s_infer.data(), s_frames, target_len, b, &ws);
        std::mt19937_64 rng(42);
        auto out_mel = m.infer_cfm(
            prompt_cond.data(), prompt_frames,
            gen_cond.data(), target_len,
            ref_mel.data(), style, 25, 0.7f, rng, b, &ws, dump_dir);
        return write_bin(args[12], out_mel) ? 0 : 1;
    }

    return 2;
}

template <typename ModelT>
void check_schema_limits(const char* tag) {
    ModelT model;
    const auto& schema = model.schema();
    check(!schema.parameters().empty(), std::string(tag) + " schema non-empty");
    for (const auto& p : schema.parameters()) {
        check(p.path.size() <= 63, std::string(tag) + " param name <= 63 bytes: " + p.path);
    }
}

void test_tokenizer() {
    const std::string tik_path = "D:/Projects/Systems/ModelInference/GGML-Forge/models/tts/indextts/resources/multilingual_zh_ja_yue_char_del.tiktoken";
    if (!std::filesystem::exists(tik_path)) {
        // Test inline temp tiktoken if production resource hasn't been copied yet
        const auto tmp = std::filesystem::temp_directory_path() / "indextts_unit_test.tiktoken";
        {
            std::ofstream f(tmp);
            f << "YQ== 0\n";
            f << "Yg== 1\n";
            f << "YWI= 2\n";
            f << "IA== 3\n";
        }
        indextts::TiktokenTokenizer tok;
        std::string err;
        check(tok.load_from_path(tmp.string(), err), "inline tiktoken load");
        const auto ids = tok.encode("ab");
        check(ids.size() == 1 && ids[0] == 2, "inline tiktoken merge rank");
        std::filesystem::remove(tmp);
    } else {
        indextts::TiktokenTokenizer tok;
        std::string err;
        check(tok.load_from_path(tik_path, err), "production tiktoken load: " + err);
        check(tok.vocab_size() == 60509, "tiktoken vocab size 60509");
        const auto ids = tok.encode("<|zh|> 你好");
        check(!ids.empty() && ids[0] == 58839, "<|zh|> maps to 58839");
    }
    check(indextts::TiktokenTokenizer::lang_to_token("zh") == 1, "lang_to_token zh == 1");
    check(indextts::TiktokenTokenizer::lang_to_token("en") == 0, "lang_to_token en == 0");
    check(indextts::TiktokenTokenizer::lang_to_token("unknown") == 105, "lang_to_token fallback common == 105");
}

void test_dsp() {
    std::vector<float> sine(16000, 0.0f);
    for (size_t i = 0; i < sine.size(); ++i) {
        sine[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 16000.0f);
    }
    int sf = 0, kf = 0, mf = 0;
    auto s = indextts::dsp::extract_seamless_fbank(sine.data(), sine.size(), sf);
    auto k = indextts::dsp::extract_kaldi_fbank(sine.data(), sine.size(), kf);
    auto m = indextts::dsp::extract_bigvgan_mel(sine.data(), sine.size(), mf);
    check(sf > 0 && s.size() == static_cast<size_t>(sf) * 160, "seamless fbank shape");
    check(kf > 0 && k.size() == static_cast<size_t>(kf) * 80, "kaldi fbank shape");
    check(mf > 0 && m.size() == static_cast<size_t>(mf) * 80, "bigvgan mel shape");
    for (float v : s) check(std::isfinite(v), "seamless finite");
    for (float v : k) check(std::isfinite(v), "kaldi finite");
    for (float v : m) check(std::isfinite(v), "mel finite");

    indextts::dsp::fade_out_tail(sine, 16000, 20.0f);
    check(std::abs(sine.back()) < 1e-4f, "fade_out_tail zeros final sample");
}

void test_schemas() {
    check_schema_limits<indextts::IndexW2VBertModel>("w2v_bert");
    check_schema_limits<indextts::IndexCAMPPlusModel>("campplus");
    check_schema_limits<indextts::IndexUnifiedVoiceModel>("gpt");
    check_schema_limits<indextts::IndexSemanticCodecModel>("codec");
    check_schema_limits<indextts::IndexS2MelModel>("s2mel");
    check_schema_limits<indextts::IndexBigVGANModel>("bigvgan");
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

    try {
        if (args.size() >= 2 && args[1] == "--parity") {
            return run_parity(args);
        }

        test_tokenizer();
        test_dsp();
        test_schemas();
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " IndexTTS unit check(s) FAILED.\n";
        return 1;
    }
    std::cout << "All IndexTTS-2.5 unit tests passed.\n";
    return 0;
}
