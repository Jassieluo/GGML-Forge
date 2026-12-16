#include "providers/voxcpm2/frontend/spm_bpe_tokenizer.h"
#include "providers/voxcpm2/models/audio_vae_v2.h"
#include "providers/voxcpm2/models/voxcpm2_lm.h"
#include "categories/tts/tts.h"
#include "audio/audio_io.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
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

std::filesystem::path write_text(const std::filesystem::path& dir, const std::string& name, const std::string& body) {
    const auto p = dir / name;
    std::ofstream f(p, std::ios::binary);
    f << body;
    return p;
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
        voxcpm2::SpmBpeTokenizer tok;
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

    if (mode == "vae_enc" && args.size() >= 6) {
        // args: --parity vae_enc <vae.gguf> <in_wav.wav> <out_latents.f32> [device]
        const std::string dev = args.size() >= 7 ? args[6] : "CUDA0";
        ggml_backend_t b = init_parity_backend(dev);
        if (!b) return 1;
        voxcpm2::AudioVAEV2 vae;
        if (!vae.load(args[3], b)) return 1;
        std::vector<float> wav;
        uint32_t sr = 0;
        std::string err;
        if (!forge::media::load_wav_mono(std::filesystem::u8path(args[4]), wav, sr, err)) return 1;
        nn::Workspace ws(b);
        int frames = 0;
        const auto lat = vae.encode(wav.data(), wav.size(), frames, 2560, b, &ws);
        std::cout << "frames=" << frames << "\n";
        return write_bin(args[5], lat) ? 0 : 1;
    }

    if (mode == "vae_dec" && args.size() >= 7) {
        // args: --parity vae_dec <vae.gguf> <in_latents.f32> <n_frames> <out_wav.wav> [device]
        const std::string dev = args.size() >= 8 ? args[7] : "CUDA0";
        ggml_backend_t b = init_parity_backend(dev);
        if (!b) return 1;
        voxcpm2::AudioVAEV2 vae;
        if (!vae.load(args[3], b)) return 1;
        const auto lat = read_bin<float>(args[4]);
        const int n_frames = std::stoi(args[5]);
        nn::Workspace ws(b);
        const auto wav = vae.decode(lat.data(), n_frames, 48000, b, &ws);
        std::string err;
        return forge::media::save_wav_pcm16_mono(
            std::filesystem::u8path(args[6]), wav.data(), wav.size(), 48000, err) ? 0 : 1;
    }

    return 2;
}

void test_synthetic_tokenizer() {
    const auto tmp = std::filesystem::temp_directory_path() / "ggml_forge_voxcpm2_tok_test";
    std::filesystem::create_directories(tmp);
    write_text(tmp, "tokenizer.json", R"json({
  "added_tokens": [
    {"id": 0, "content": "<unk>", "special": true},
    {"id": 1, "content": "<s>", "special": true},
    {"id": 2, "content": "</s>", "special": true}
  ],
  "model": {
    "type": "BPE",
    "unk_id": null,
    "byte_fallback": true,
    "vocab": {
      "<unk>": 0, "<s>": 1, "</s>": 2,
      "\u2581": 10, "h": 11, "e": 12, "he": 13, "\u2581he": 14,
      "\u4f60": 20, "\u597d": 21, "\u4f60\u597d": 22
    },
    "merges": [
      "h e",
      "\u2581 he",
      "\u4f60 \u597d"
    ]
  }
})json");

    voxcpm2::SpmBpeTokenizer tok;
    std::string err;
    check(tok.load_from_path(tmp.string(), err), "synthetic tokenizer load: " + err);
    check(tok.encode("") == std::vector<int32_t>{}, "empty string returns empty IDs");
    check(tok.encode("he") == std::vector<int32_t>{14}, "'he' -> Prepend ▁ + merge -> [14]");
    check(tok.encode("你好") == std::vector<int32_t>{10, 20, 21}, "'你好' masked -> [10, 20, 21]");

    std::filesystem::remove_all(tmp);
}

void test_real_tokenizer_if_present() {
    const std::vector<std::string> candidates = {
        "D:/Projects/Research/Speech/VoxCPM/pretrained_models/VoxCPM2/tokenizer.json",
        "D:/Projects/Research/Speech/_ms_inspect/OpenBMB/VoxCPM2/tokenizer.json",
    };
    std::string found;
    for (const auto& c : candidates) {
        if (std::filesystem::is_regular_file(std::filesystem::u8path(c))) {
            found = c;
            break;
        }
    }
    if (found.empty()) return;

    voxcpm2::SpmBpeTokenizer tok;
    std::string err;
    check(tok.load_from_path(found, err), "load real VoxCPM2 tokenizer: " + err);

    const auto ids1 = tok.encode("你好世界");
    const std::vector<int32_t> exp1 = {59320, 59496, 59495, 59792, 59868};
    check(ids1 == exp1, "real tokenizer '你好世界' exact match");

    const auto ids2 = tok.encode("Hello, world! 123");
    const std::vector<int32_t> exp2 = {21045, 59342, 2809, 73, 59320, 59345, 59349, 59362};
    check(ids2 == exp2, "real tokenizer 'Hello, world! 123' exact match");

    const auto ids3 = tok.encode("English 中文 mixing test! 2026年");
    const std::vector<int32_t> exp3 = {5519, 59402, 59468, 20128, 2076, 73, 59320, 59349, 59344, 59349, 59381, 59406};
    check(ids3 == exp3, "real tokenizer 'English 中文 mixing test! 2026年' exact match");
}

void test_math_and_schemas() {
    std::vector<float> emb;
    voxcpm2::VoxCPM2LMModel::compute_sinusoidal_pos_emb(0.0f, 1024, 1000.0f, emb);
    check(emb.size() == 1024, "sinusoidal emb size 1024");
    check(std::abs(emb[0]) < 1e-6f && std::abs(emb[512] - 1.0f) < 1e-6f, "sin(0)=0, cos(0)=1");

    const auto t_span = voxcpm2::VoxCPM2LMModel::build_t_span(10, 1.0f);
    check(t_span.size() == 11, "t_span size N+1");
    check(std::abs(t_span.front() - 1.0f) < 1e-5f && std::abs(t_span.back()) < 1e-5f, "t_span endpoints 1 -> 0");

    voxcpm2::VoxCPM2LMModel lm;
    const auto lm_schema = lm.schema();
    check(lm_schema.find("base_lm.embed_tokens.weight") != nullptr, "LM schema has base_lm.embed_tokens.weight");
    check(lm_schema.find("feat_decoder.delta_time_mlp.linear_2.weight") != nullptr, "LM schema has delta_time_mlp");
    check(lm_schema.find("stop_head.weight") != nullptr, "LM schema has stop_head");

    voxcpm2::AudioVAEV2 vae;
    const auto vae_schema = vae.schema();
    check(vae_schema.find("encoder.conv_in.conv.weight") != nullptr, "VAE schema has encoder.conv_in");
    check(vae_schema.find("decoder.sr_cond.0.scale_embed.weight") != nullptr, "VAE schema has sr_cond.0");
    check(vae_schema.find("decoder.conv_out.conv.weight") != nullptr, "VAE schema has decoder.conv_out");
}

void test_provider_validation() {
    const auto tmp = std::filesystem::temp_directory_path() / "ggml_forge_voxcpm2_prov_test";
    std::filesystem::create_directories(tmp);
    const auto cfg_path = write_text(tmp, "bad_model.json", R"json({
  "format": "tts-model",
  "name": "voxcpm2-bad-test",
  "provider": "voxcpm2",
  "models": {
    "tokenizer": "missing_tok.json",
    "lm": "missing_lm.gguf",
    "audio_vae": "missing_vae.gguf"
  }
})json");

    tts_runtime_params rp = tts_runtime_default_params();
    rp.device = "cpu";
    tts_runtime_ptr rt = tts_runtime_create(rp);
    check(rt != nullptr, "runtime create cpu");
    if (rt) {
        tts_model_ptr m = tts_load_model(rt, cfg_path.string().c_str());
        check(m == nullptr, "missing component fails validation cleanly");
        tts_runtime_free(rt);
    }
    std::filesystem::remove_all(tmp);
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

    if (args.size() >= 2 && args[1] == "--parity") {
        return run_parity(args);
    }

    test_synthetic_tokenizer();
    test_real_tokenizer_if_present();
    test_math_and_schemas();
    test_provider_validation();

    if (g_failures == 0) {
        std::cout << "ALL VOXCPM2 UNIT TESTS PASSED\n";
        return 0;
    }
    std::cerr << g_failures << " test(s) FAILED\n";
    return 1;
}
