#include "frontend/bpe_tokenizer.h"
#include "models/speaker_encoder.h"
#include "models/speech_tokenizer.h"
#include "models/talker.h"
#include "categories/tts/tts.h"
#include "audio/audio_io.h"
#include "audio/resample.h"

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
    if (mode == "bpe" && args.size() >= 5) {
        qwen3_tts::ByteLevelBPETokenizer tok;
        std::string err;
        if (!tok.load_from_dir(args[3], err)) { std::cerr << err << "\n"; return 1; }
        std::ifstream in(std::filesystem::u8path(args[4]), std::ios::binary);
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            // Support escaped \r and \n markers "<CR>" "<LF>" for multi-line test strings
            std::string normalized;
            for (size_t i = 0; i < line.size(); ++i) {
                if (line.compare(i, 4, "<LF>") == 0) { normalized.push_back('\n'); i += 3; }
                else if (line.compare(i, 4, "<CR>") == 0) { normalized.push_back('\r'); i += 3; }
                else normalized.push_back(line[i]);
            }
            const auto ids = tok.encode(normalized);
            std::cout << "IDS:";
            for (size_t i = 0; i < ids.size(); ++i) {
                std::cout << ' ' << ids[i];
            }
            std::cout << '\n';
        }
        return 0;
    }

    const std::string device = args.size() >= 7 ? args.back() : "auto";
    if (mode == "speaker" && args.size() >= 6) {
        // --parity speaker <talker.gguf> <audio_24k.f32> <out_dir> [device]
        ggml_ops_ext::acquire_ops_hook();
        ggml_backend_t b = init_parity_backend(device);
        qwen3_tts::Qwen3TTSTalkerModel talker;
        if (!talker.load(args[3], b)) return 1;
        const auto audio = read_bin<float>(args[4]);
        int n_frames = 0;
        const auto mel = qwen3_tts::compute_speaker_mel(audio.data(), audio.size(), n_frames);
        std::vector<float> emb;
        nn::Workspace ws(b);
        if (!talker.extract_speaker_embedding(audio.data(), audio.size(), b, &ws, emb)) return 1;
        const auto out_dir = std::filesystem::u8path(args[5]);
        std::filesystem::create_directories(out_dir);
        write_bin((out_dir / "mel.f32").u8string(), mel);
        write_bin((out_dir / "emb.f32").u8string(), emb);
        std::cout << "frames=" << n_frames << " emb_dim=" << emb.size() << "\n";
        ggml_backend_free(b);
        ggml_ops_ext::release_ops_hook();
        return 0;
    }

    if (mode == "st-decode" && args.size() >= 6) {
        // --parity st-decode <tokenizer.gguf> <codes.i32> <out_wav.f32> [device]
        ggml_ops_ext::acquire_ops_hook();
        ggml_backend_t b = init_parity_backend(device);
        qwen3_tts::Qwen3TTSSpeechTokenizer12Hz st;
        if (!st.load(args[3], b)) return 1;
        const auto codes = read_bin<int32_t>(args[4]);
        const int n_frames = static_cast<int>(codes.size() / 16);
        nn::Workspace ws(b);
        const auto wav = st.decode(codes.data(), n_frames, b, &ws);
        if (!write_bin(args[5], wav)) return 1;
        std::cout << "samples=" << wav.size() << "\n";
        ggml_backend_free(b);
        ggml_ops_ext::release_ops_hook();
        return 0;
    }

    if (mode == "st-encode" && args.size() >= 6) {
        // --parity st-encode <tokenizer.gguf> <audio_24k.f32> <out_codes.i32> [device]
        ggml_ops_ext::acquire_ops_hook();
        ggml_backend_t b = init_parity_backend(device);
        qwen3_tts::Qwen3TTSSpeechTokenizer12Hz st;
        if (!st.load(args[3], b)) return 1;
        const auto audio = read_bin<float>(args[4]);
        int n_frames = 0;
        nn::Workspace ws(b);
        const auto codes = st.encode(audio.data(), audio.size(), n_frames, b, &ws);
        if (!write_bin(args[5], codes)) return 1;
        std::cout << "frames=" << n_frames << "\n";
        ggml_backend_free(b);
        ggml_ops_ext::release_ops_hook();
        return 0;
    }

    return 2;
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

    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "qwen3_tts_unit_test";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);

    // 1. Test BPE tokenizer (tiny synthetic vocab + merges + special tokens + Unicode/contractions)
    {
        const auto tok_dir = tmp / "tok";
        std::filesystem::create_directories(tok_dir);
        write_text(tok_dir, "vocab.json",
            "{\"h\":0,\"e\":1,\"l\":2,\"o\":3,\"lo\":4,\"llo\":5,\"hello\":6,"
            "\"Ġ\":7,\"w\":8,\"r\":9,\"d\":10,\"'\":11,\"s\":12,\"'s\":13,"
            "\"\\u00c4\":14,\"\\u010b\":15,\"<|im_start|>\":151644,\"<|im_end|>\":151645}");
        write_text(tok_dir, "merges.txt", "#version: 0.2\nl o\nl lo\nhe llo\n' s\n");

        qwen3_tts::ByteLevelBPETokenizer tok;
        std::string err;
        check(tok.load_from_dir(tok_dir.u8string(), err), "BPE load_from_dir failed: " + err);
        check(tok.token_to_id("<|im_start|>") == 151644, "im_start id");
        check(tok.token_to_id("<|im_end|>") == 151645, "im_end id");

        const auto ids = tok.encode("<|im_start|>hello's<|im_end|>");
        check(ids.size() == 4 && ids[0] == 151644 && ids[1] == 6 && ids[2] == 13 && ids[3] == 151645,
              "special token + contraction encoding mismatch");

        const auto empty_ids = tok.encode("");
        check(empty_ids.empty(), "empty string should produce 0 tokens");
    }

    // 2. Test schema generation for Talker & SpeechTokenizer
    {
        qwen3_tts::Qwen3TTSTalkerModel talker;
        const auto talker_schema = talker.schema();
        const auto schema_json = talker_schema.to_json();
        check(schema_json.find("talker.model.text_embedding.weight") != std::string::npos,
              "talker schema missing text_embedding");
        check(schema_json.find("talker.cp.mtp_proj.weight") != std::string::npos,
              "1.7B talker schema missing mtp_proj");
        check(schema_json.find("speaker_encoder.fc.weight") != std::string::npos,
              "base talker schema missing speaker_encoder");
        for (const auto& p : talker_schema.parameters()) {
            check(p.path.size() <= 63, "talker param exceeds 63 bytes: " + p.path);
        }

        qwen3_tts::Qwen3TTSSpeechTokenizer12Hz st;
        const auto st_schema = st.schema();
        const auto st_json = st_schema.to_json();
        check(st_json.find("decoder.pre_transformer.layers.0.self_attn.q_proj.weight") != std::string::npos,
              "speech_tokenizer schema missing pre_transformer");
        check(st_json.find("encoder.quantizer.acoustic_rvq.layers.14.codebook.weight") != std::string::npos,
              "speech_tokenizer schema missing acoustic quantizer 14");
        for (const auto& p : st_schema.parameters()) {
            check(p.path.size() <= 63, "speech_tokenizer param exceeds 63 bytes: " + p.path);
        }
    }

    // 3. Test provider validation failure on incomplete model JSON
    {
        const auto bad_json = write_text(tmp, "bad.json", R"({
            "format": "tts-model",
            "name": "bad-qwen3",
            "provider": "qwen3-tts",
            "models": {"tokenizer": "missing_dir"}
        })");
        tts_runtime_params rparams = tts_runtime_default_params();
        rparams.device = "cpu";
        tts_runtime_ptr rt = tts_runtime_create(rparams);
        check(rt != nullptr, "cpu runtime creation failed");
        if (rt) {
            tts_model_ptr m = tts_load_model(rt, bad_json.u8string().c_str());
            check(m == nullptr, "invalid qwen3-tts composition must fail validation");
            if (m) tts_free_model(m);
            tts_runtime_free(rt);
        }
    }

    std::filesystem::remove_all(tmp);
    return g_failures == 0 ? 0 : 1;
}
