#include "providers/kokoro/frontend/kokoro_g2p.h"
#include "providers/kokoro/models/kokoro_model.h"
#include "categories/tts/tts.h"
#include "domains/audio/io/audio_io.h"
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
    return runtime::create_backend(device, 8);
}

int run_parity(const std::vector<std::string>& args) {
    if (args.size() < 3) return 2;
    const std::string& mode = args[2];

    if (mode == "forward" && args.size() >= 8) {
        // args: --parity forward <model.gguf> <input_ids.i32> <ref_s_256.f32> <out_wav.wav> <dump_dir> [device]
        const std::string dev = args.size() >= 9 ? args[8] : "CUDA0";
        ggml_backend_t b = init_parity_backend(dev);
        if (!b) return 1;

        kokoro::KokoroModel model;
        if (!model.load(args[3], b)) return 1;

        const std::vector<int32_t> ids = read_bin_file<int32_t>(args[4]);
        const std::vector<float> ref_s = read_bin_file<float>(args[5]);
        std::mt19937_64 rng(0);
        runtime::Workspace ws(b);
        const std::vector<float> wav = model.synthesize_tokens(ids, ref_s, 1.0f, b, rng, &ws, true, args[7]);
        if (wav.empty()) return 1;
        std::string err;
        return domains::audio::save_wav_pcm16_mono(
            io::utf8_to_path(args[6]), wav.data(), wav.size(),
            static_cast<uint32_t>(model.config.sample_rate), err) ? 0 : 1;
    }
    return 2;
}

void test_schema_and_limits() {
    kokoro::KokoroModel model;
    const auto schema = model.schema();
    check(schema.find("bert.we.weight") != nullptr, "Kokoro schema has bert.we.weight");
    check(schema.find("bert_enc.weight") != nullptr, "Kokoro schema has bert_enc.weight");
    check(schema.find("te.lstm.w_ih_f") != nullptr, "Kokoro schema has te.lstm.w_ih_f");
    check(schema.find("pred.de.l2.w_hh_r") != nullptr, "Kokoro schema has pred.de.l2.w_hh_r");
    check(schema.find("pred.f0_1.pool.weight") != nullptr, "Kokoro schema has pred.f0_1.pool.weight");
    check(schema.find("dec.d3.pool.weight") != nullptr, "Kokoro schema has dec.d3.pool.weight");
    check(schema.find("dec.gen.ups.1.weight") != nullptr, "Kokoro schema has dec.gen.ups.1.weight");
    check(schema.find("dec.gen.rb.5.a2.2") != nullptr, "Kokoro schema has dec.gen.rb.5.a2.2");
    check(schema.find("dec.gen.cpost.weight") != nullptr, "Kokoro schema has dec.gen.cpost.weight");
    for (const auto& entry : schema.parameters()) {
        check(entry.path.size() <= 63, "GGUF tensor name <= 63 bytes: " + entry.path);
    }
}

void test_g2p() {
    const std::string res_dir = "models/tts/kokoro/resources";
    if (!std::filesystem::is_directory(io::utf8_to_path(res_dir))) {
        return;
    }
    kokoro::KokoroG2P g2p;
    std::unordered_map<std::string, int32_t> vocab = {
        {"\xE3\x84\x85", 30}, {"\xE3\x84\x8B", 73}, {"\xE3\x84\xA7", 127}, {"\xE3\x84\xA0", 108},
        {"\xE3\x84\x8F", 88}, {"\xE3\x84\x92", 93}, {"\xE3\x84\x9A", 100}, {"3", 169}, {" ", 16},
        {"/", 7}, {",", 3}, {".", 4}, {"h", 50}, {"ə", 83}, {"l", 54}, {"O", 31}, {"ˈ", 156}
    };
    g2p.set_vocab(vocab);
    std::string err;
    check(g2p.load_resources(res_dir, err), "load Kokoro lexicons: " + err);

    const auto zh_chunks = g2p.text_to_phoneme_chunks("你好，2025年！", "zh", 510);
    check(zh_chunks.size() == 1 && !zh_chunks[0].empty(), "ZH G2P converts text+numbers cleanly");

    const auto en_chunks = g2p.text_to_phoneme_chunks("Hello world, testing 42 items.", "en-us", 510);
    check(en_chunks.size() == 1 && !en_chunks[0].empty(), "EN G2P converts text+numbers cleanly");

    int ph_cnt = 0;
    const auto ids = g2p.phonemes_to_ids(zh_chunks[0], ph_cnt);
    check(ids.size() >= 3 && ids.front() == 0 && ids.back() == 0 && ph_cnt > 0, "phonemes_to_ids wraps [0, ..., 0]");
}

void test_provider_validation() {
    const auto tmp = std::filesystem::temp_directory_path() / "ggml_forge_kokoro_prov_test";
    std::filesystem::create_directories(tmp);
    const auto cfg_path = write_text_file(tmp, "bad_kokoro.json", R"json({
  "format": "tts-model",
  "name": "kokoro-bad-test",
  "provider": "kokoro",
  "models": {
    "model": "missing_kokoro.gguf",
    "voices": "missing_voices.gguf"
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

    test_schema_and_limits();
    test_g2p();
    test_provider_validation();

    if (testing::failure_count() == 0) {
        std::cout << "ALL KOKORO UNIT TESTS PASSED\n";
        return 0;
    }
    std::cerr << testing::failure_count() << " test(s) FAILED\n";
    return 1;
}
