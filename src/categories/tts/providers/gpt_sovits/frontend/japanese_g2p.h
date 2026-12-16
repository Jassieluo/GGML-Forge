#pragma once

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace phonemizer {

class JapaneseG2P {
public:
    bool load(const std::string& dict_path);
    bool is_loaded() const { return !dict_.empty(); }

    std::vector<std::string> process(
        const std::string& text,
        const std::unordered_set<std::string>& symbols
    ) const;

    bool is_plausible_ja_kanji_run(const std::u32string& han_run) const;

private:
    struct LexEntry {
        std::string pron;       // Katakana pronunciation (':' splits compound accent phrases)
        std::string acc_spec;   // Colon-separated accent nuclei (e.g. "2" or "2:4")
        char pos_tag = 'N';     // P=particle, A=auxiliary, S=suffix, V=verb/adj, N=noun/other
        std::string chain_rule; // OpenJTalk accent chain rule
        int wcost = 10000;
    };

    std::unordered_map<std::u32string, LexEntry> dict_;
    size_t max_key_len_ = 1;
};

} // namespace phonemizer
