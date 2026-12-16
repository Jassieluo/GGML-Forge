#include "speech_voices.h"
#include "protocols/chat.h"

#include <fstream>

namespace forge::server {

bool load_speech_voices(const std::filesystem::path& root,
                       std::map<std::string, SpeechVoice>& voices, std::string& error) {
    voices.clear();
    error.clear();
    try {
        for (const auto& directory : std::filesystem::directory_iterator(root)) {
            if (!directory.is_directory() || directory.path().filename().u8string().front() == '.') continue;
            const auto config = directory.path() / "config.json";
            if (!std::filesystem::is_regular_file(config)) continue;
            std::ifstream input(config);
            const Json body = Json::parse(input);
            const std::string character = directory.path().filename().u8string();
            const std::string language = body.at("lang").get<std::string>();
            const auto& emotions = body.at("emotions");
            if (!emotions.is_object() || emotions.empty() || language.empty()) {
                error = "voice config needs a language and emotions: " + character;
                voices.clear(); return false;
            }
            const auto audio_root = std::filesystem::canonical(directory.path() / "audios");
            for (const auto& emotion : emotions.items()) {
                const std::string id = character + "/" + emotion.key();
                if (emotion.key().empty() || emotion.key().find_first_of("/\\") != std::string::npos) {
                    error = "invalid voice emotion name"; voices.clear(); return false;
                }
                const auto relative = std::filesystem::u8path(emotion.value().at("audio").get<std::string>());
                if (relative.is_absolute() || relative.has_root_name()) {
                    error = "voice audio must be relative: " + id; voices.clear(); return false;
                }
                const auto audio = std::filesystem::canonical(audio_root / relative);
                const auto local = audio.lexically_relative(audio_root);
                if (local.empty() || *local.begin() == ".." || !std::filesystem::is_regular_file(audio)) {
                    error = "voice audio must stay inside its audios directory: " + id;
                    voices.clear(); return false;
                }
                voices.emplace(id, SpeechVoice{audio, emotion.value().at("text").get<std::string>(), language,
                    root / ".cache" / "reference_features"});
            }
        }
        if (voices.empty()) { error = "no configured speech voices found"; return false; }
        return true;
    } catch (const std::exception& exception) {
        error = std::string("invalid speech voice catalog: ") + exception.what();
        voices.clear(); return false;
    }
}

} // namespace forge::server
