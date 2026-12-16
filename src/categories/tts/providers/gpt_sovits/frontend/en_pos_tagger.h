#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace phonemizer {

class EnPosTagger {
public:
    bool load(const std::string& bin_path);
    bool is_loaded() const { return loaded_; }

    std::vector<std::string> tag(const std::vector<std::string>& tokens) const;

private:
    static std::string normalize(const std::string& word);
    std::string predict_token(
        size_t idx,
        const std::string& word,
        const std::vector<std::string>& context,
        const std::string& prev,
        const std::string& prev2) const;

    bool loaded_ = false;
    std::vector<std::string> classes_;
    std::unordered_map<std::string, uint16_t> tagdict_;
    std::unordered_map<std::string, std::vector<std::pair<uint16_t, float>>> weights_;
};

} // namespace phonemizer
