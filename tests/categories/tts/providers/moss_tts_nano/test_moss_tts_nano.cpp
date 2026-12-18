#include "providers/moss_tts_nano/frontend/spm_tokenizer.h"
#include "providers/moss_tts_nano/models/audio_tokenizer.h"
#include "providers/moss_tts_nano/models/moss_lm.h"
#include "categories/tts/tts.h"
#include "domains/audio/io/audio_io.h"
#include "domains/audio/transforms/resample.h"
#include "runtime/runtime_internal.h"
#include "runtime/workspace.h"

#include "harness/io_utils.h"
#include "harness/test_assert.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include "io/fs.h"
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using testing::check;
using testing::read_bin_file;
using testing::write_bin_file;
using testing::write_text_file;

ggml_backend_t init_parity_backend(const std::string& device) {
    return runtime::create_backend(device, 4);
}

int run_parity(const std::vector<std::string>& args) {
    if (args.size() < 3) return 2;
    const std::string& mode = args[2];

    if (mode == "tok" && args.size() >= 5) {
        moss_tts_nano::SpmTokenizer tok;
        std::string err;
        if (!tok.load_from_path(args[3], err)) { std::cerr << err << "\n"; return 1; }
        std::ifstream in(io::utf8_to_path(args[4]), std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto ids = tok.encode(text);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) std::cout << ',';
            std::cout << ids[i];
        }
        std::cout << '\n';
        return 0;
    }

    if (mode == "audio_enc" && args.size() >= 6) {
        // args: --parity audio_enc <audio_tokenizer.gguf> <in_wav.wav> <out_codes.i32> [dump_dir] [device]
        const std::string dump_dir = args.size() >= 7 ? args[6] : "";
        const std::string dev = args.size() >= 8 ? args[7] : "CUDA0";
        ggml_backend_t b = init_parity_backend(dev);
        if (!b) return 1;
        moss_tts_nano::MossAudioTokenizerModel codec;
        if (!codec.load(args[3], b)) return 1;
        std::vector<float> wav;
        uint32_t sr = 0;
        std::string err;
        if (!domains::audio::load_wav_mono(io::utf8_to_path(args[4]), wav, sr, err)) return 1;
        if (static_cast<int>(sr) != codec.config.sample_rate) {
            wav = domains::audio::resample_mono(wav.data(), wav.size(), static_cast<int>(sr), codec.config.sample_rate);
        }
        runtime::Workspace ws(b);
        int frames = 0;
        const std::vector<int32_t> codes = codec.encode_pcm(
            wav.data(), wav.size(), 1, frames, codec.config.n_vq, b, &ws, dump_dir);
        std::cout << "frames=" << frames << "\n";
        return write_bin_file(args[5], codes) ? 0 : 1;
    }

    if (mode == "audio_dec" && args.size() >= 7) {
        // args: --parity audio_dec <audio_tokenizer.gguf> <in_codes.i32> <n_frames> <out_wav.wav> [dump_dir] [device]
        const std::string dump_dir = args.size() >= 8 ? args[7] : "";
        const std::string dev = args.size() >= 9 ? args[8] : "CUDA0";
        ggml_backend_t b = init_parity_backend(dev);
        if (!b) return 1;
        moss_tts_nano::MossAudioTokenizerModel codec;
        if (!codec.load(args[3], b)) return 1;
        const auto codes = read_bin_file<int32_t>(args[4]);
        const int n_frames = std::stoi(args[5]);
        runtime::Workspace ws(b);
        const std::vector<float> wav = codec.decode_codes(
            codes.data(), n_frames, codec.config.n_vq, codec.config.n_vq, true, b, &ws, dump_dir);
        std::string err;
        return domains::audio::save_wav_pcm16_mono(
            io::utf8_to_path(args[6]), wav.data(), wav.size(),
            static_cast<uint32_t>(codec.config.sample_rate), err) ? 0 : 1;
    }

    if (mode == "lm_prefill" && args.size() >= 7) {
        // args: --parity lm_prefill <lm.gguf> <prompt_mat.i32> <prompt_len> <dump_dir> [device]
        const std::string dev = args.size() >= 8 ? args[7] : "CUDA0";
        ggml_backend_t b = init_parity_backend(dev);
        if (!b) return 1;
        moss_tts_nano::MossTTSNanoLM lm;
        if (!lm.load(args[3], b)) return 1;
        const auto prompt = read_bin_file<int32_t>(args[4]);
        const int prompt_len = std::stoi(args[5]);
        moss_tts_nano::MossLMGenerationParams gp;
        gp.max_new_frames = 1;
        gp.do_sample = false;
        gp.dump_dir = args[6];
        std::mt19937_64 rng(0);
        runtime::Workspace ws(b);
        const moss_tts_nano::MossLMGenerateResult res = lm.generate(prompt, prompt_len, gp, b, rng, &ws, nullptr);
        std::cout << "generated_frames=" << res.generated_frames << " hit_eos=" << res.hit_eos << "\n";
        for (size_t i = 0; i < res.audio_tokens.size(); ++i) {
            if (i > 0) std::cout << ',';
            std::cout << res.audio_tokens[i];
        }
        std::cout << "\n";
        return 0;
    }

    return 2;
}

void test_schemas_and_limits() {
    moss_tts_nano::MossTTSNanoLM lm;
    const auto lm_schema = lm.schema();
    check(lm_schema.find("wte.weight") != nullptr, "MossLM schema has wte.weight");
    check(lm_schema.find("aemb.0.weight") != nullptr, "MossLM schema has aemb.0.weight");
    check(lm_schema.find("aemb.15.weight") != nullptr, "MossLM schema has aemb.15.weight");
    check(lm_schema.find("g_h.11.attn.qkv.weight") != nullptr, "MossLM schema has g_h.11");
    check(lm_schema.find("g_ln_f.weight") != nullptr, "MossLM schema has g_ln_f");
    check(lm_schema.find("l_h.0.mlp.out.weight") != nullptr, "MossLM schema has l_h.0");
    check(lm_schema.find("l_ln_f.weight") != nullptr, "MossLM schema has l_ln_f");
    for (const auto& entry : lm_schema.parameters()) {
        check(entry.path.size() <= 63, "GGUF tensor name <= 63 bytes: " + entry.path);
    }

    moss_tts_nano::MossAudioTokenizerModel codec;
    const auto codec_schema = codec.schema();
    check(codec_schema.find("enc1.in_proj.weight") != nullptr, "Codec schema has enc1.in_proj");
    check(codec_schema.find("enc7.l.3.ffn2.weight") != nullptr, "Codec schema has enc7.l.3");
    check(codec_schema.find("q.in.weight") != nullptr, "Codec schema has q.in");
    check(codec_schema.find("q.q.15.out.weight") != nullptr, "Codec schema has q.q.15.out");
    check(codec_schema.find("q.q.0.cb") != nullptr, "Codec schema has q.q.0.cb");
    check(codec_schema.find("dec7.out_proj.weight") != nullptr, "Codec schema has dec7.out_proj");
    for (const auto& entry : codec_schema.parameters()) {
        check(entry.path.size() <= 63, "GGUF tensor name <= 63 bytes: " + entry.path);
    }
}

void test_real_tokenizer() {
    const std::string tok_path = "D:/Weights/TTS/MOSS-TTS-Nano-100M/tokenizer.model";
    if (!std::filesystem::is_regular_file(io::utf8_to_path(tok_path))) {
        return;
    }
    moss_tts_nano::SpmTokenizer tok;
    std::string err;
    check(tok.load_from_path(tok_path, err), "load real MOSS tokenizer.model: " + err);
    check(tok.vocab_size() == 16384, "MOSS tokenizer vocab_size == 16384");

    const auto inst_ids = tok.encode("<user_inst>");
    check(inst_ids == std::vector<int32_t>({10356, 13}), "<user_inst> matches exact SentencePiece IDs [10356, 13]");
    check(tok.encode("Hello world, 你好世界！") == std::vector<int32_t>({7026, 1177, 10364, 3985, 10445, 1260, 11449}),
          "mixed EN+CJK+fullwidth matches SentencePiece IDs");

    const auto roundtrip = tok.decode(tok.encode("Hello world, 你好世界！"));
    check(!roundtrip.empty(), "MOSS tokenizer encode/decode non-empty");

    const int32_t dummy_ref[16] = {};
    int seq_len = 0;
    const auto mat = tok.build_voice_clone_prompt("测试。", dummy_ref, 1, 16, seq_len);
    check(seq_len > 10 && mat.size() == static_cast<size_t>(seq_len) * 17, "voice clone prompt matrix shape [seq_len, 17]");
    check(mat[0] == moss_tts_nano::SpmTokenizer::kImStartId, "prompt starts with <|im_start|>");

    const auto chunks = tok.split_text_for_voice_clone("第一句话比较短。第二句话在这里测试一下切分逻辑是否正常工作，确保在预算范围内。", 16);
    check(chunks.size() >= 2, "split_text_for_voice_clone splits multi-sentence text over token budget");
}

void test_provider_validation() {
    const auto tmp = std::filesystem::temp_directory_path() / "ggml_forge_moss_nano_prov_test";
    std::filesystem::create_directories(tmp);
    const auto cfg_path = write_text_file(tmp, "bad_moss.json", R"json({
  "format": "tts-model",
  "name": "moss-tts-nano-bad-test",
  "provider": "moss_tts_nano",
  "models": {
    "tokenizer": "missing_tokenizer.model",
    "lm": "missing_lm.gguf",
    "audio_tokenizer": "missing_audio_tokenizer.gguf"
  }
})json");

    ggml_runtime_params rp = ggml_runtime_default_params();
    rp.device = "cpu";
    ggml_runtime_ptr rt = ggml_runtime_create(rp);
    check(rt != nullptr, "runtime create cpu");
    if (rt) {
        tts_model_ptr m = tts_load_model(rt, cfg_path.string().c_str());
        check(m == nullptr, "missing component fails validation cleanly");
        ggml_runtime_free(rt);
    }
    std::filesystem::remove_all(tmp);
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> args = testing::utf8_args(argc, argv);

    if (args.size() >= 2 && args[1] == "--parity") {
        return run_parity(args);
    }

    test_schemas_and_limits();
    test_real_tokenizer();
    test_provider_validation();

    if (testing::failure_count() == 0) {
        std::cout << "ALL MOSS-TTS-NANO UNIT TESTS PASSED\n";
        return 0;
    }
    std::cerr << testing::failure_count() << " test(s) FAILED\n";
    return 1;
}
