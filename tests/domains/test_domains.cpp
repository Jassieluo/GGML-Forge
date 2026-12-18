#include "domains/audio/io/audio_io.h"
#include "domains/audio/transforms/mel.h"
#include "domains/audio/transforms/resample.h"
#include "domains/text/tokenizers/bpe.h"
#include "domains/text/tokenizers/sentencepiece.h"
#include "domains/vision/io/image_io.h"
#include "domains/vision/transforms/preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include "io/fs.h"
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        ++failures;
    }
}

void write_varint(std::vector<uint8_t>& dst, uint64_t v) {
    while (v >= 0x80u) {
        dst.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    dst.push_back(static_cast<uint8_t>(v));
}

void write_bytes_field(std::vector<uint8_t>& dst, uint32_t field_num, const std::string& s) {
    write_varint(dst, (static_cast<uint64_t>(field_num) << 3) | 2u);
    write_varint(dst, s.size());
    dst.insert(dst.end(), s.begin(), s.end());
}

void write_spm_piece(std::vector<uint8_t>& dst, const std::string& piece, float score, int type) {
    std::vector<uint8_t> rec;
    write_bytes_field(rec, 1, piece);
    write_varint(rec, (2u << 3) | 5u);
    const uint8_t* sp = reinterpret_cast<const uint8_t*>(&score);
    rec.insert(rec.end(), sp, sp + 4);
    write_varint(rec, (3u << 3) | 0u);
    write_varint(rec, static_cast<uint64_t>(type));

    write_varint(dst, (1u << 3) | 2u);
    write_varint(dst, rec.size());
    dst.insert(dst.end(), rec.begin(), rec.end());
}

void test_vision() {
    static constexpr uint8_t png[] = {
        0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a,0x00,0x00,0x00,0x0d,
        0x49,0x48,0x44,0x52,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x01,
        0x08,0x06,0x00,0x00,0x00,0x1f,0x15,0xc4,0x89,0x00,0x00,0x00,
        0x0d,0x49,0x44,0x41,0x54,0x08,0x1d,0x63,0xf8,0xcf,0xc0,0xf0,
        0x1f,0x00,0x05,0x80,0x02,0x3f,0x49,0xc2,0xfc,0xe1,0x00,0x00,
        0x00,0x00,0x49,0x45,0x4e,0x44,0xae,0x42,0x60,0x82,
    };
    domains::vision::Image image;
    std::string error;
    expect(domains::vision::decode_image(png, sizeof(png), image, error), "decode embedded PNG");
    expect(image.width == 1 && image.height == 1 && image.pixels.size() == 3,
           "PNG is normalized to tightly packed RGB8");
    const uint8_t invalid_image[] = {1, 2, 3, 4};
    expect(!domains::vision::decode_image(invalid_image, sizeof(invalid_image), image, error) &&
               !error.empty(), "invalid image reports an error");

    const std::vector<uint8_t> solid_rgb(4 * 2 * 3, 128);
    std::vector<float> cropped;
    expect(domains::vision::resize_shortest_center_crop_rgb8(
               solid_rgb.data(), 4, 2, 3, 2, cropped),
           "antialiased center-crop preprocessing succeeds");
    expect(cropped.size() == 2 * 2 * 3 &&
               std::all_of(cropped.begin(), cropped.end(), [](float value) {
                   return std::abs(value - 128.0f / 255.0f) < 1e-6f;
               }),
           "antialiased resize preserves a constant RGB image");
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float stddev[3] = {0.25f, 0.25f, 0.25f};
    uint32_t resized_width = 0, resized_height = 0;
    expect(domains::vision::resize_shortest_normalized_rgb8(
               solid_rgb.data(), 4, 2, 3, 2, mean, stddev,
               resized_width, resized_height, cropped) &&
               resized_width == 4 && resized_height == 2 && cropped.size() == 24,
           "shortest-edge normalized preprocessing succeeds");
    const std::filesystem::path png_path =
        std::filesystem::temp_directory_path() / "domains-vision-test.png";
    expect(domains::vision::save_png(png_path, 4, 2, 3, solid_rgb.data(), error),
           "PNG writer succeeds");
    expect(domains::vision::load_image(png_path, image, error) && image.width == 4 &&
               image.height == 2 && image.pixels == solid_rgb,
           "PNG write/read round trip");
    std::error_code remove_error;
    std::filesystem::remove(png_path, remove_error);
}

void test_audio() {
    domains::audio::Audio source;
    source.sample_rate = 16000;
    source.channels = 2;
    source.samples = {-1.0f, 1.0f, -0.5f, 0.5f, 0.25f, 0.75f};
    std::vector<uint8_t> wav;
    std::string error;
    expect(domains::audio::encode_wav_pcm16(source, wav, error), "encode stereo PCM16 WAV");
    domains::audio::Audio decoded;
    expect(domains::audio::decode_wav(wav.data(), wav.size(), decoded, error), "decode PCM16 WAV");
    expect(decoded.sample_rate == source.sample_rate && decoded.channels == source.channels &&
               decoded.samples.size() == source.samples.size(), "WAV format round trip");
    const std::vector<float> mono = domains::audio::mix_to_mono(decoded);
    expect(mono.size() == 3 && std::abs(mono[0]) < 1e-4f &&
               std::abs(mono[1]) < 1e-4f && std::abs(mono[2] - 0.5f) < 1e-4f,
           "stereo downmix");
    const uint8_t invalid_wav[] = {1, 2, 3, 4};
    expect(!domains::audio::decode_wav(invalid_wav, sizeof(invalid_wav), decoded, error) &&
               !error.empty(), "invalid WAV reports an error");

    std::vector<float> tone(80, 0.25f);
    const std::vector<float> resampled = domains::audio::resample_mono(
        tone.data(), tone.size(), 8000, 16000);
    expect(resampled.size() == 160, "resampler output length");
    bool finite = !resampled.empty();
    for (float value : resampled) finite = finite && std::isfinite(value);
    expect(finite, "resampler output is finite");
    tone[0] = NAN;
    expect(!domains::audio::valid_mono_audio(tone.data(), tone.size(), 8000),
           "non-finite audio is rejected");

    // Mel spectrogram on 0.1s 440 Hz sine @ 22050 Hz
    std::vector<float> sine(2205);
    for (size_t i = 0; i < sine.size(); ++i) {
        sine[i] = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 22050.0f);
    }
    domains::audio::MelSpectrogramConfig mcfg;
    int frames = 0;
    const auto mel = domains::audio::extract_mel_spectrogram(sine.data(), sine.size(), mcfg, frames);
    expect(frames == 8 && mel.size() == static_cast<size_t>(mcfg.n_mels) * frames,
           "mel spectrogram shape matches [n_mels, frames]");
    bool mel_finite = !mel.empty();
    for (float v : mel) mel_finite = mel_finite && std::isfinite(v);
    expect(mel_finite, "mel spectrogram values are finite");

    auto tail_test = std::vector<float>(2400, 1.0f);
    domains::audio::fade_out_tail(tail_test, 24000, 20.0f);
    expect(std::abs(tail_test.front() - 1.0f) < 1e-6f && std::abs(tail_test.back()) < 1e-5f,
           "fade_out_tail smoothly ramps ending to zero");
}

void test_text() {
    const auto tmp = std::filesystem::temp_directory_path() / "domains_text_test";
    std::filesystem::create_directories(tmp);

    // 1. Synthetic SentencePiece model round-trip
    std::vector<uint8_t> spm_bytes;
    write_spm_piece(spm_bytes, "<unk>", 0.0f, 2);
    write_spm_piece(spm_bytes, "<s>", 0.0f, 3);
    write_spm_piece(spm_bytes, "</s>", 0.0f, 3);
    write_spm_piece(spm_bytes, "\xE2\x96\x81", -1.0f, 1);
    write_spm_piece(spm_bytes, "h", -2.0f, 1);
    write_spm_piece(spm_bytes, "i", -2.0f, 1);
    write_spm_piece(spm_bytes, "hi", -0.5f, 1);
    write_spm_piece(spm_bytes, "\xE2\x96\x81hi", 0.5f, 1);
    write_spm_piece(spm_bytes, "<tag>", 0.0f, 4);

    const auto spm_path = tmp / "mini.model";
    {
        std::ofstream ofs(spm_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(spm_bytes.data()), static_cast<std::streamsize>(spm_bytes.size()));
    }
    domains::text::SentencePieceTokenizer spm;
    std::string err;
    expect(spm.load_from_path(spm_path.string(), err), "load synthetic SentencePiece model");
    const auto sp_ids = spm.encode("<tag> hi");
    expect(sp_ids.size() == 3 && sp_ids[0] == 3 && sp_ids[1] == 8 && sp_ids[2] == 7,
           "SentencePiece handles user_defined + BPE merge");
    expect(spm.decode({7}) == "hi", "SentencePiece decode restores text");

    // 2. Real MOSS-TTS-Nano tokenizer.model check when workspace weights are present
    const std::string nano_spm = "models/tts/moss_tts_nano/resources/tokenizer.model";
    if (std::filesystem::is_regular_file(io::utf8_to_path(nano_spm))) {
        domains::text::SentencePieceTokenizer real_spm;
        expect(real_spm.load_from_path(nano_spm, err), "load MOSS-TTS-Nano tokenizer.model via domains::text");
        const auto ids = real_spm.encode("<user_inst>");
        expect(ids.size() == 2 && ids[0] == 10356 && ids[1] == 13,
               "domains::text::SentencePieceTokenizer matches MOSS-TTS-Nano golden IDs");
    }

    // 3. Synthetic ByteLevelBPETokenizer round-trip
    {
        std::ofstream vf(tmp / "vocab.json");
        vf << R"({"h":0,"i":1,"hi":2,"\u0120":3,"\u0120hi":4,"<|im_start|>":5})";
        std::ofstream mf(tmp / "merges.txt");
        mf << "#version: 0.2\nh i\n\xC4\xA0 hi\n";
    }
    domains::text::ByteLevelBPETokenizer bpe;
    expect(bpe.load_from_dir(tmp.string(), err), "load synthetic ByteLevelBPE tokenizer");
    bpe.add_special_token("<|im_start|>", 5);
    const auto bpe_ids = bpe.encode("<|im_start|>hi");
    expect(bpe_ids.size() == 2 && bpe_ids[0] == 5 && bpe_ids[1] == 2,
           "ByteLevelBPETokenizer encodes special token + merged BPE piece");
    expect(bpe.decode(bpe_ids) == "<|im_start|>hi",
           "ByteLevelBPETokenizer round-trip decode matches input");

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
}

} // namespace

int main() {
    test_vision();
    test_audio();
    test_text();
    if (failures == 0) std::cout << "domains tests PASSED\n";
    return failures == 0 ? 0 : 1;
}
