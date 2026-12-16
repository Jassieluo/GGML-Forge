#pragma once

#include "provider_types.h"
#include <string>
#include <vector>
#include <unordered_map>
#include <filesystem>

namespace gpt_sovits {

class Impl;

struct EmotionEntry {
    std::string audio;
    std::string text;
};

// Config parse helper
bool voice_manager_parse_emotions_config(
    const std::string& json_str,
    std::string& out_name,
    std::string& out_lang,
    std::unordered_map<std::string, EmotionEntry>& out_emotions
);

// Prompt Cache Serialization helpers
bool serialize_features(const std::filesystem::path& filepath, const PromptCache& cache);
bool deserialize_features(const std::filesystem::path& filepath, PromptCache& cache);
bool cache_matches_current_profile(const PromptCache& cache, Impl* impl,
                                  int expected_device_type, std::string& reason);

} // namespace gpt_sovits
