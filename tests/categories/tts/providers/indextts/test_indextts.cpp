#include "domains/audio/io/audio_io.h"
#include "domains/audio/transforms/resample.h"
#include "categories/tts/tts.h"
#include "providers/indextts/frontend/audio_features.h"
#include "providers/indextts/frontend/tiktoken_tokenizer.h"
#include "providers/indextts/models/bigvgan.h"
#include "providers/indextts/models/campplus.h"
#include "providers/indextts/models/s2mel.h"
#include "providers/indextts/models/semantic_codec.h"
#include "providers/indextts/models/unified_voice.h"
#include "providers/indextts/models/w2v_bert.h"

#include "io/fs.h"
#include "io/model_schema.h"
#include "nn/nn.h"
#include "runtime/executor.h"
#include "runtime/runtime_internal.h"
#include "runtime/workspace.h"

#include "harness/io_utils.h"
#include "harness/test_assert.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using testing::check;
using testing::read_bin_file;
using testing::write_bin_file;

ggml_backend_t init_parity_backend(const std::string& device) {
    return runtime::create_backend(device, 4);
}

int run_parity(const std::vector<std::string>& args) {
    if (args.size() < 3) return 2;
    const std::string& mode = args[2];

    if (mode == "tok" && args.size() >= 5) {
        indextts::TiktokenTokenizer tok;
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

    if (mode == "dsp" && args.size() >= 7) {
        // args: --parity dsp <ref.wav> <out_seamless.f32> <out_kaldi.f32> <out_mel.f32>
        std::vector<float> wav;
        uint32_t sr = 0;
        std::string err;
        if (!domains::audio::load_wav_mono(io::utf8_to_path(args[3]), wav, sr, err)) return 1;
        auto w16 = (sr == 16000) ? wav : domains::audio::resample_mono(wav.data(), wav.size(), static_cast<int32_t>(sr), 16000);
        auto w22 = (sr == 22050) ? wav : domains::audio::resample_mono(wav.data(), wav.size(), static_cast<int32_t>(sr), 22050);
        int sf = 0, kf = 0, mf = 0;
        const auto s_f = indextts::dsp::extract_seamless_fbank(w16.data(), w16.size(), sf);
        const auto k_f = indextts::dsp::extract_kaldi_fbank(w16.data(), w16.size(), kf);
        const auto m_f = indextts::dsp::extract_bigvgan_mel(w22.data(), w22.size(), mf);
        std::cout << "seamless_frames=" << sf << " kaldi_frames=" << kf << " mel_frames=" << mf << "\n";
        return (write_bin_file(args[4], s_f) && write_bin_file(args[5], k_f) && write_bin_file(args[6], m_f)) ? 0 : 1;
    }

    if (mode == "w2v_bert" && args.size() >= 7) {
        // args: --parity w2v_bert <gguf> <in_feat.f32> <frames> <out.f32> [device]
        ggml_backend_t b = init_parity_backend(args.size() >= 8 ? args[7] : "cpu");
        if (!b) return 1;
        indextts::IndexW2VBertModel m;
        if (!m.load(args[3], b)) return 1;
        auto feat = read_bin_file<float>(args[4]);
        int frames = std::stoi(args[5]);
        runtime::Workspace ws(b);
        auto out = m.encode(feat.data(), frames, b, &ws);
        return write_bin_file(args[6], out) ? 0 : 1;
    }

    if (mode == "campplus" && args.size() >= 7) {
        ggml_backend_t b = init_parity_backend(args.size() >= 8 ? args[7] : "CUDA0");
        if (!b) return 1;
        indextts::IndexCAMPPlusModel m;
        if (!m.load(args[3], b)) return 1;
        auto feat = read_bin_file<float>(args[4]);
        int frames = std::stoi(args[5]);
        runtime::Workspace ws(b);
        auto out = m.encode(feat.data(), frames, b, &ws);
        return write_bin_file(args[6], out) ? 0 : 1;
    }

    if (mode == "codec" && args.size() >= 6) {
        ggml_backend_t b = init_parity_backend(args.size() >= 7 ? args[6] : "CUDA0");
        if (!b) return 1;
        indextts::IndexSemanticCodecModel m;
        if (!m.load(args[3], b)) return 1;
        auto codes = read_bin_file<int32_t>(args[4]);
        runtime::Workspace ws(b);
        auto out = m.decode(codes.data(), static_cast<int>(codes.size()), b, &ws);
        return write_bin_file(args[5], out) ? 0 : 1;
    }

    if (mode == "bigvgan" && args.size() >= 7) {
        ggml_backend_t b = init_parity_backend(args.size() >= 8 ? args[7] : "CUDA0");
        if (!b) return 1;
        indextts::IndexBigVGANModel m;
        if (!m.load(args[3], b)) return 1;
        auto mel = read_bin_file<float>(args[4]);
        int frames = std::stoi(args[5]);
        runtime::Workspace ws(b);
        auto wav = m.decode(mel.data(), frames, b, &ws);
        return write_bin_file(args[6], wav) ? 0 : 1;
    }

    if (mode == "s2mel" && args.size() >= 10) {
        // args: --parity s2mel <gguf> <spk_w2v.f32> <spk_w2v_frames> <s_infer.f32> <s_frames> <ref_mel.f32> <prompt_frames> <style.f32> <target_len> <out_mel.f32> <dump_dir> [device]
        if (args.size() < 15) return 2;
        ggml_backend_t b = init_parity_backend(args.size() >= 16 ? args[15] : "CUDA0");
        if (!b) return 1;
        indextts::IndexS2MelModel m;
        if (!m.load(args[3], b)) return 1;
        auto spk_w2v = read_bin_file<float>(args[4]);
        int spk_frames = std::stoi(args[5]);
        auto s_infer = read_bin_file<float>(args[6]);
        int s_frames = std::stoi(args[7]);
        auto ref_mel = read_bin_file<float>(args[8]);
        int prompt_frames = std::stoi(args[9]);
        auto style = read_bin_file<float>(args[10]);
        int target_len = std::stoi(args[11]);
        std::string dump_dir = args[13];
        runtime::Workspace ws(b);
        auto prompt_cond = m.regulate_length(spk_w2v.data(), spk_frames, prompt_frames, b, &ws);
        auto gen_cond = m.regulate_length(s_infer.data(), s_frames, target_len, b, &ws);
        std::mt19937_64 rng(42);
        auto out_mel = m.infer_cfm(
            prompt_cond.data(), prompt_frames,
            gen_cond.data(), target_len,
            ref_mel.data(), style, 25, 0.7f, rng, b, &ws, dump_dir);
        return write_bin_file(args[12], out_mel) ? 0 : 1;
    }

    return 2;
}

template <typename ModelT>
void check_schema_limits(const char* tag) {
    ModelT model;
    const io::ModelSchema schema = io::ModelSchema::from(model);
    check(!schema.parameters().empty(), std::string(tag) + " schema non-empty");
    for (const io::ParameterSchema& p : schema.parameters()) {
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

        // Verify full-width & rare punctuation normalization removes untrained token IDs
        const std::string raw = "你好，世界！请问……行吗？——“好吧”：走；去（这里）。";
        const std::string prep = indextts::TiktokenTokenizer::preprocess_text(raw, "zh");
        check(prep.find("\xEF\xBC\x8C") == std::string::npos && prep.find("\xEF\xBC\x81") == std::string::npos &&
                  prep.find("\xEF\xBC\x9F") == std::string::npos && prep.find("\xE3\x80\x82") == std::string::npos &&
                  prep.find("\xE2\x80\x94") == std::string::npos && prep.find("\xEF\xBC\x9A") == std::string::npos &&
                  prep.find("\xEF\xBC\x9B") == std::string::npos && prep.find("\xEF\xBC\x88") == std::string::npos &&
                  prep.find("\xE2\x80\x9C") == std::string::npos,
              "preprocess_text strips full-width punctuation: " + prep);
        check(prep.find(" !") != std::string::npos, "preprocess_text maps '！' to ' !': " + prep);

        const auto norm_ids = tok.encode(prep);
        for (int32_t tid : norm_ids) {
            const bool untrained = (tid == 0 || tid == 1 || tid == 7 || tid == 8 || tid == 25 || tid == 26 ||
                                    tid == 1231 || tid == 1542 || tid == 2941 || tid == 18343 || tid == 34525 ||
                                    (tid >= 48513 && tid <= 48516) || (tid >= 58824 && tid <= 58831));
            check(!untrained, "normalized text must not emit untrained/reserved tid " + std::to_string(tid));
        }

        const std::string annotated = indextts::TiktokenTokenizer::preprocess_text(
            "<|happy|> 你好，<重|CHONG2>试！", "zh");
        check(annotated.find("<|HAPPY|>") != std::string::npos, "preserves <|HAPPY|> tag: " + annotated);
        check(annotated.find("<|SPECIAL_TOKEN_2|>CHONG2<|SPECIAL_TOKEN_2|>") != std::string::npos,
              "preserves <word|PRON> annotation: " + annotated);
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

void test_cfm_euler_step_layout() {
    ggml_backend_t cpu = runtime::create_backend("CPU", 4);
    check(cpu != nullptr, "CPU backend available for CFM Euler layout test");
    if (!cpu) return;

    constexpr int64_t T = 4;
    constexpr int64_t C = 8;
    const std::vector<float> x0(static_cast<size_t>(T * C), 1.0f);
    const std::vector<float> dv(static_cast<size_t>(T * C), 0.25f);

    {
        tensor::Context ctx(cpu);
        tensor::Tensor x_in = ctx.input<float>("cfm.x_in", {1, T, C});
        tensor::Tensor delta = ctx.constant<float>("cfm.delta", {1, T, C}, dv);
        tensor::Tensor x_next = indextts::cfm_euler_next(x_in, delta);

        // Regression: x_next used to come from tensor operator+, which coalesced
        // [1, T, C] into a raw 1D [T*C] tensor while x_in kept [C, T, 1], tripping
        // GGML_ASSERT(ggml_are_same_layout(src, dst)) in ggml_backend_tensor_copy.
        const ggml_tensor* next_raw = x_next.raw();
        const ggml_tensor* in_raw = x_in.raw();
        check(next_raw->type == in_raw->type, "cfm euler update dtype matches x_in");
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            check(next_raw->ne[i] == in_raw->ne[i], "cfm euler update ne matches x_in");
            check(next_raw->nb[i] == in_raw->nb[i], "cfm euler update nb matches x_in");
        }

        runtime::Executor executor(cpu);
        runtime::Graph graph = executor.build(ctx, x_next, {.persistent = true});
        check(graph.is_valid(), "cfm euler graph builds");
        if (graph.is_valid()) {
            graph.set_input(x_in, x0);
            for (int step = 0; step < 3; ++step) {
                graph.run();
                if (step + 1 < 3) {
                    ggml_backend_tensor_copy(x_next.raw(), x_in.raw());
                }
            }
            const std::vector<float> out = graph.read_output<float>(x_next);
            check(out.size() == x0.size(), "cfm euler output size");
            for (float v : out) {
                check(std::abs(v - 1.75f) < 1e-4f, "cfm euler update accumulates across steps");
            }
        }
    }
    ggml_backend_free(cpu);
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> args = testing::utf8_args(argc, argv);

    try {
        if (args.size() >= 2 && args[1] == "--parity") {
            return run_parity(args);
        }

        test_tokenizer();
        test_dsp();
        test_schemas();
        test_cfm_euler_step_layout();
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }

    if (testing::failure_count() > 0) {
        std::cerr << testing::failure_count() << " IndexTTS unit check(s) FAILED.\n";
        return 1;
    }
    std::cout << "All IndexTTS-2.5 unit tests passed.\n";
    return 0;
}
