#include "codecs.h"
#include "domains/audio/io/audio_io.h"
#include "protocols/chat.h"
#include "server_config.h"
#include "speech_voices.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <fstream>
#include <chrono>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

} // namespace

int main() {
    using namespace forge::server;
    const std::vector<uint8_t> bytes = {0, 1, 2, 127, 128, 255};
    std::vector<uint8_t> decoded;
    require(base64_decode(base64_encode(bytes.data(), bytes.size()), decoded) && decoded == bytes,
        "base64 round trip failed");
    require(base64_decode("AQ", decoded) && decoded == std::vector<uint8_t>{1},
        "unpadded base64 was rejected");
    require(!base64_decode("AQ==junk", decoded) && !base64_decode("A", decoded),
        "invalid base64 was accepted");

    const std::vector<float> samples = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};
    std::vector<uint8_t> wav;
    std::string media_error;
    require(domains::audio::encode_wav_pcm16_mono(
        samples.data(), samples.size(), 16000, wav, media_error), "WAV encode failed");
    std::vector<float> wav_samples;
    uint32_t sample_rate = 0;
    require(domains::audio::decode_wav_mono(
        wav.data(), wav.size(), wav_samples, sample_rate, media_error) && sample_rate == 16000 &&
        wav_samples.size() == samples.size(), "WAV round trip failed");
    require(std::abs(wav_samples[3] - samples[3]) < 0.001f, "WAV sample mismatch");

    const std::vector<uint8_t> pixels = {255, 0, 0, 0, 255, 0};
    const std::vector<uint8_t> png = encode_png(pixels, 2, 1, 3);
    require(png.size() > 32 && png[0] == 137 && png[1] == 80 && png[2] == 78 && png[3] == 71,
        "PNG encoding failed");

    ChatRequest openai;
    std::string error;
    require(parse_openai_chat({
        {"model", "demo"}, {"messages", Json::array({
            {{"role", "system"}, {"content", "Be concise"}},
            {{"role", "user"}, {"content", "Hello"}}
        })}, {"stream", true}
    }, openai, error), "OpenAI chat parsing failed");
    require(openai.system == "Be concise" && openai.messages.size() == 1 && openai.stream,
        "OpenAI chat fields mismatch");

    ChatRequest reused;
    require(parse_openai_chat({{"messages", Json::array({{{"role", "user"}, {"content", "first"}}})}},
            reused, error) && reused.messages.size() == 1, "initial chat parse failed");
    require(parse_openai_chat({{"messages", Json::array({{{"role", "user"}, {"content", "second"}}})}},
            reused, error) && reused.messages.size() == 1 && reused.messages[0].content == "second",
        "chat parser retained state between requests");

    require(!parse_openai_chat({
            {"stream", "yes"},
            {"messages", Json::array({{{"role", "user"}, {"content", "invalid"}}})}},
            openai, error) && !error.empty(), "invalid stream type was accepted");
    require(!parse_openai_chat({
            {"max_tokens", 0},
            {"messages", Json::array({{{"role", "user"}, {"content", "invalid"}}})}},
            openai, error) && !error.empty(), "non-positive max_tokens was accepted");
    require(!parse_openai_chat({
            {"messages", Json::array({{{"role", "assistant"},
                {"tool_calls", Json::object()}}})}}, openai, error) && !error.empty(),
        "invalid tool_calls shape was accepted");

    const std::string data_url = "data:image/png;base64," + base64_encode(png.data(), png.size());
    ChatRequest multimodal;
    require(parse_openai_chat({
        {"messages", Json::array({{{"role", "user"}, {"content", Json::array({
            {{"type", "text"}, {"text", "describe"}},
            {{"type", "image_url"}, {"image_url", {{"url", data_url}}}}
        })}}})}
    }, multimodal, error), "OpenAI multimodal parsing failed");
    require(multimodal.messages[0].parts.size() == 2 &&
        multimodal.messages[0].parts[1].data == png, "OpenAI image payload mismatch");

    ChatRequest anthropic;
    require(parse_anthropic_messages({
        {"model", "demo"}, {"max_tokens", 32},
        {"system", Json::array({{{"type", "text"}, {"text", "Helpful"}}})},
        {"messages", Json::array({{{"role", "user"}, {"content", Json::array({
            {{"type", "text"}, {"text", "Hello"}}
        })}}})}
    }, anthropic, error), "Anthropic parsing failed");
    require(anthropic.system == "Helpful" && anthropic.max_tokens == 32,
        "Anthropic fields mismatch");

    char executable[] = "forge-server";
    char model_option[] = "--llm-model";
    char model[] = "model.gguf";
    char gpu_option[] = "--llm-gpu-layers";
    char gpu[] = "-1";
    char* arguments[] = {executable, model_option, model, gpu_option, gpu};
    ServerConfig config;
    require(parse_server_config(5, arguments, config, error) && config.llm_gpu_layers == -1,
        "server config parsing failed");

    char invalid_threads_option[] = "--threads";
    char invalid_threads[] = " 4";
    char* invalid_arguments[] = {executable, model_option, model,
        invalid_threads_option, invalid_threads};
    require(!parse_server_config(5, invalid_arguments, config, error) && !error.empty(),
        "server config accepted whitespace-padded integer");

    char context_option[] = "--llm-context";
    char context[] = "131072";
    char* context_arguments[] = {executable, model_option, model, context_option, context};
    ServerConfig context_config;
    error.clear();
    require(parse_server_config(5, context_arguments, context_config, error) &&
            context_config.llm_context == 131072,
        "server context size parsing failed");

    const auto fixture = std::filesystem::temp_directory_path() /
        ("forge-voices-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(fixture / "test" / "audios");
    std::ofstream(fixture / "test" / "audios" / "happy.wav", std::ios::binary).write(
        reinterpret_cast<const char*>(wav.data()), wav.size());
    const auto voice_config = fixture / "test" / "config.json";
    std::ofstream(voice_config) << R"({"name":"test","lang":"zh","emotions":{"happy":{"audio":"happy.wav","text":"hello"}}})";
    std::map<std::string, SpeechVoice> voices;
    require(load_speech_voices(fixture, voices, error) && voices.size() == 1 &&
        voices.at("test/happy").language == "zh" && voices.at("test/happy").text == "hello" &&
        voices.at("test/happy").cache_directory == fixture / ".cache" / "reference_features",
        "existing voice config was not loaded");
    std::ofstream(fixture / "outside.wav", std::ios::binary).put('x');
    std::ofstream(voice_config) << R"({"lang":"zh","emotions":{"happy":{"audio":"../../outside.wav","text":"hello"}}})";
    require(!load_speech_voices(fixture, voices, error) && voices.empty(), "voice audio escaped catalog directory");
    std::ofstream(voice_config) << R"({"lang":"zh","emotions":{"happy":{"audio":"happy.wav","text":123}}})";
    require(!load_speech_voices(fixture, voices, error) && voices.empty(), "non-string reference text was accepted");
    std::filesystem::remove_all(fixture);

    char tts_option[] = "--tts-model";
    char voices_option[] = "--tts-voices";
    char voices_directory[] = "voices";
    char cache_option[] = "--tts-voice-cache";
    char cache_size[] = "2";
    char pending_option[] = "--tts-max-pending";
    char pending_size[] = "3";
    char* speech_arguments[] = {executable, tts_option, model, voices_option, voices_directory,
        cache_option, cache_size, pending_option, pending_size};
    require(parse_server_config(9, speech_arguments, config, error) && config.tts_voice_cache == 2 &&
        config.tts_max_pending == 3 && config.tts_voices == std::vector<std::string>{"voices"}, "speech resource limits were not parsed");
    require(!config.tts_reference_on_demand, "reference residency default changed");
    char on_demand_option[] = "--tts-reference-on-demand";
    char* on_demand_arguments[] = {executable, tts_option, model, voices_option, voices_directory,
        on_demand_option};
    require(parse_server_config(6, on_demand_arguments, config, error) && config.tts_reference_on_demand,
        "on-demand reference encoders option was not parsed");
    char second_directory[] = "other-workspace";
    char* multiple_arguments[] = {executable, tts_option, model, voices_option, voices_directory,
        voices_option, second_directory};
    require(parse_server_config(7, multiple_arguments, config, error) &&
        config.tts_voices == std::vector<std::string>{"voices", "other-workspace"},
        "multiple workspace catalogs were not retained");
    char zero[] = "0";
    speech_arguments[6] = zero;
    require(!parse_server_config(9, speech_arguments, config, error), "zero voice cache limit was accepted");
    char* no_tts_arguments[] = {executable, model_option, model, voices_option, voices_directory};
    require(!parse_server_config(5, no_tts_arguments, config, error), "voice catalog without TTS model was accepted");
    return 0;
}
