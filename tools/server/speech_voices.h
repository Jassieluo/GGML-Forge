#pragma once

#include <filesystem>
#include <map>
#include <string>

namespace forge::server {

struct SpeechVoice {
    std::filesystem::path audio;
    std::string text;
    std::string language;
    std::filesystem::path cache_directory;
};

// Existing voices/<character>/config.json format; no audio/model loading here.
bool load_speech_voices(const std::filesystem::path& root,
                       std::map<std::string, SpeechVoice>& voices, std::string& error);

} // namespace forge::server
