#include "providers/fish_speech/frontend/fish_tokenizer.h"
#include "providers/fish_speech/models/dac_codec.h"
#include "providers/fish_speech/models/dual_ar.h"
#include "categories/tts/tts.h"
#include "audio/audio_io.h"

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
        fish_speech::FishTokenizer tok;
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

    if (mode == "dac_enc" && args.size() >= 6) {
        // args: --parity dac_enc <dac.gguf> <in_wav_44k.wav> <out_codes.i32> [device]
        const std::string dev = args.size() >= 7 ? args[6] : "CUDA0";
        ggml_backend_t b = init_parity_backend(dev);
        if (!b) return 1;
        fish_speech::DACCodec dac;
        if (!dac.load(args[3], b)) return 1;
        std::vector<float> wav;
        uint32_t sr = 0;
        std::string err;
        if (!forge::media::load_wav_mono(std::filesystem::u8path(args[4]), wav, sr, err)) return 1;
        nn::Workspace ws(b);
        int frames = 0;
        const auto codes = dac.encode(wav.data(), wav.size(), frames, b, &ws);
        std::cout << "frames=" << frames << "\n";
        return write_bin(args[5], codes) ? 0 : 1;
    }

    if (mode == "dac_dec" && args.size() >= 7) {
        // args: --parity dac_dec <dac.gguf> <in_codes_frame_major.i32> <n_frames> <out_wav.wav> [device]
        const std::string dev = args.size() >= 8 ? args[7] : "CUDA0";
        ggml_backend_t b = init_parity_backend(dev);
        if (!b) return 1;
        fish_speech::DACCodec dac;
        if (!dac.load(args[3], b)) return 1;
        const auto codes = read_bin<int32_t>(args[4]);
        const int n_frames = std::stoi(args[5]);
        nn::Workspace ws(b);
        const auto wav = dac.decode(codes.data(), n_frames, b, &ws);
        std::string err;
        return forge::media::save_wav_pcm16_mono(
            std::filesystem::u8path(args[6]), wav.data(), wav.size(),
            static_cast<uint32_t>(dac.config.sample_rate), err) ? 0 : 1;
    }

    return 2;
}

void test_synthetic_tokenizer() {
    const auto tmp = std::filesystem::temp_directory_path() / "ggml_forge_fish_tok_test";
    std::filesystem::create_directories(tmp);
    write_text(tmp, "tokenizer.json", R"json({
  "added_tokens": [
    {"id": 100, "content": "<|im_start|>", "special": true},
    {"id": 101, "content": "<|im_end|>", "special": true},
    {"id": 102, "content": "<|semantic:0|>", "special": true},
    {"id": 103, "content": "<|semantic:1|>", "special": true}
  ],
  "model": {
    "type": "BPE",
    "vocab": {
      "h": 1, "i": 2, "hi": 3, "\u0120hi": 4, "\u0120": 5
    },
    "merges": [
      ["h", "i"],
      ["\u0120", "hi"]
    ]
  }
})json");

    fish_speech::FishTokenizer tok;
    std::string err;
    check(tok.load_from_path(tmp.string(), err), "synthetic tokenizer load: " + err);
    check(tok.im_start_id() == 100 && tok.im_end_id() == 101, "im_start/end IDs");
    check(tok.semantic_begin_id() == 102 && tok.semantic_end_id() == 103, "semantic range");
    const auto ids = tok.encode("<|im_start|>hi hi<|im_end|>");
    const std::vector<int32_t> exp = {100, 3, 4, 101};
    check(ids == exp, "synthetic special + byte-level BPE encoding");
    std::filesystem::remove_all(tmp);
}

void test_real_tokenizer_and_schemas() {
    fish_speech::DualARModel lm;
    const auto lm_schema = lm.schema();
    check(lm_schema.find("embeddings.weight") != nullptr, "DualAR schema has embeddings.weight");
    check(lm_schema.find("codebook_embeddings.weight") != nullptr, "DualAR schema has codebook_embeddings.weight");
    check(lm_schema.find("layers.35.attention.q_norm.weight") != nullptr, "DualAR schema has layer 35 q_norm");
    check(lm_schema.find("fast_layers.3.feed_forward.w2.weight") != nullptr, "DualAR schema has fast_layers.3");
    check(lm_schema.find("fast_output.weight") != nullptr, "DualAR schema has fast_output");

    fish_speech::DACCodec dac;
    const auto dac_schema = dac.schema();
    check(dac_schema.find("encoder.conv_in.conv.weight") != nullptr, "DAC schema has encoder.conv_in");
    check(dac_schema.find("quantizer.semantic_quantizer.quantizers.0.codebook.weight") != nullptr, "DAC schema has semantic quantizer");
    check(dac_schema.find("quantizer.quantizer.quantizers.8.out_proj.weight") != nullptr, "DAC schema has RVQ layer 8");
    check(dac_schema.find("decoder.conv_out.conv.weight") != nullptr, "DAC schema has decoder.conv_out");

    std::mt19937_64 rng(42);
    std::vector<float> logits = {1.0f, 5.0f, 4.9f, -10.0f};
    std::vector<std::pair<float, int32_t>> work;
    const int sampled = fish_speech::DualARModel::sample_top_k_top_p(logits.data(), 4, 0.7f, 0.7f, 2, rng, work);
    check(sampled == 1 || sampled == 2, "top-k/top-p sampler stays in top candidates");

    const std::string tok_path = "D:/Projects/Research/Speech/fish-speech/checkpoints/s2-pro/tokenizer.json";
    if (std::filesystem::is_regular_file(std::filesystem::u8path(tok_path))) {
        fish_speech::FishTokenizer tok;
        std::string err;
        check(tok.load_from_path(tok_path, err), "load real s2-pro tokenizer: " + err);
        check(tok.semantic_begin_id() == 151678 && tok.semantic_end_id() == 155773, "s2-pro semantic bounds 151678..155773");
        const auto ids = tok.encode("<|im_start|>system\nconvert the provided text to speech<|im_end|>\n");
        check(!ids.empty() && ids.front() == 151644 && ids[ids.size() - 2] == 151645, "s2-pro control token roundtrip");
    }
}

void test_provider_validation() {
    const auto tmp = std::filesystem::temp_directory_path() / "ggml_forge_fish_prov_test";
    std::filesystem::create_directories(tmp);
    const auto cfg_path = write_text(tmp, "bad_fish.json", R"json({
  "format": "tts-model",
  "name": "fish-speech-bad-test",
  "provider": "fish_speech",
  "models": {
    "tokenizer": "missing_tok.json",
    "lm": "missing_lm.gguf",
    "dac": "missing_dac.gguf"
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
    test_real_tokenizer_and_schemas();
    test_provider_validation();

    if (g_failures == 0) {
        std::cout << "ALL FISH SPEECH UNIT TESTS PASSED\n";
        return 0;
    }
    std::cerr << g_failures << " test(s) FAILED\n";
    return 1;
}
