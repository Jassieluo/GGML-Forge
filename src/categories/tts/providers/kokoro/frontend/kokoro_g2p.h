#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kokoro {

class KokoroG2P {
public:
    KokoroG2P() = default;

    void set_vocab(const std::unordered_map<std::string, int32_t>& vocab);
    bool load_resources(const std::string& resource_dir, std::string& error);
    bool resources_loaded() const noexcept { return resources_loaded_; }

    bool has_zh_bopomofo() const noexcept { return has_zh_bopomofo_; }

    // Convert input text -> chunked phoneme strings (each <= 510 codepoints, matching KPipeline limit).
    // lang: "auto", "zh"/"z", "en-us"/"a", "en-gb"/"b"
    std::vector<std::string> text_to_phoneme_chunks(
        const std::string& text,
        const std::string& lang = "auto",
        int max_phoneme_chars = 510) const;

    // Encode a single phoneme string -> [0, *ids, 0] (filtered to vocab).
    std::vector<int32_t> phonemes_to_ids(
        const std::string& phonemes,
        int& out_phoneme_count) const;

    static std::string normalize_lang(const std::string& lang, const std::string& voice_name = {});

private:
    bool resources_loaded_ = false;
    bool has_zh_bopomofo_ = false;

    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_map<std::string, std::string> en_us_lex_;
    std::unordered_map<std::string, std::string> en_gb_lex_;
    std::unordered_map<std::string, std::string> zh_single_; // UTF-8 hanzi -> numbered pinyin (first/default)
    std::unordered_map<std::string, std::vector<std::string>> zh_phrase_; // UTF-8 phrase -> per-char pinyins
    size_t zh_max_phrase_cp_ = 1;

    std::string text_to_phonemes_internal(const std::string& text, const std::string& eff_lang) const;
    std::string phonemize_english(const std::string& text, bool british) const;
    std::string phonemize_chinese(const std::string& text, bool british_en) const;
    std::string lookup_en_word(const std::string& word, bool british, bool followed_by_vowel) const;
    std::string pinyin_word_to_kokoro(
        const std::string& word_utf8,
        const std::vector<std::string>& orig_pinyins) const;
};

} // namespace kokoro
