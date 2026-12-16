#pragma once

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace phonemizer {

class TextNormalizer;

struct CantoneseG2PResult {
    std::vector<std::string> phones;
    std::vector<int> word2ph;
    std::string norm_text;
};

class CantoneseG2P {
public:
    bool load(const std::string& dict_path);
    bool is_loaded() const { return !dict_.empty(); }

    CantoneseG2PResult process(
        const std::string& text,
        const TextNormalizer& normalizer,
        const std::unordered_set<std::string>& symbols
    ) const;

private:
    std::unordered_map<std::u32string, std::vector<std::string>> dict_;
    size_t max_key_len_ = 1;
};

} // namespace phonemizer
