#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace indextts {

class TiktokenTokenizer {
public:
    bool load_from_path(const std::string& path, std::string& error);
    bool is_loaded() const noexcept { return loaded_; }

    int vocab_size() const noexcept { return n_vocab_; }

    // Encodes text with allowed_special="all" semantics matching IndexTTS2's WhisperTokenizer.
    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    // Maps language string ("zh", "en", "ja", "yue", "zhen", "common", etc.) to LANGUAGE_DICT index.
    static int lang_to_token(const std::string& lang);

    // Preprocess text according to IndexTTS2 rules:
    // - handles <word|PRON> pronunciation annotations
    // - case-normalizes (lowercase for zh/en/ja/zhen, uppercase for es)
    // - uppercases <|...|> tags inside text, then prepends "<|lang|> "
    static std::string preprocess_text(const std::string& text, const std::string& lang);

    // Splits preprocessed text (without lang_prefix) by punctuation/characters within token budget.
    std::vector<std::string> split_text_by_tokens(
        const std::string& preprocessed_text,
        int max_tokens,
        const std::string& lang_prefix,
        int pos_capacity = 602
    ) const;

private:
    bool loaded_ = false;
    int n_vocab_ = 0;

    std::unordered_map<std::string, int32_t> mergeable_ranks_;
    std::unordered_map<std::string, int32_t> special_tokens_;
    std::vector<std::string> special_list_sorted_;
    std::vector<std::string> id_to_bytes_;

    void encode_ordinary(const std::string& text, std::vector<int32_t>& out) const;
    void bpe_encode_chunk(const std::string& chunk, std::vector<int32_t>& out) const;
};

} // namespace indextts
