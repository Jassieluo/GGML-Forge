#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace voxcpm2 {

class SpmBpeTokenizer {
public:
    SpmBpeTokenizer() = default;

    // Load from either a directory containing tokenizer.json or a direct file path.
    bool load_from_path(const std::string& path, std::string& error);
    bool is_loaded() const noexcept { return loaded_; }

    // Tokenize text using Prepend("▁") + Replace(" ", "▁") + byte-fallback BPE +
    // mask_multichar_chinese_tokens(), returning raw token IDs without adding BOS/EOS.
    std::vector<int32_t> encode(const std::string& text) const;
    std::vector<std::string> tokenize(const std::string& text) const;

    int32_t token_to_id(const std::string& token) const;
    size_t vocab_size() const noexcept { return token_to_id_.size(); }

    static constexpr int32_t kUnkId = 0;
    static constexpr int32_t kBosId = 1;
    static constexpr int32_t kEosId = 2;
    static constexpr int32_t kAudioStartId = 101;
    static constexpr int32_t kAudioEndId = 102;
    static constexpr int32_t kRefAudioStartId = 103;
    static constexpr int32_t kRefAudioEndId = 104;

private:
    bool loaded_ = false;
    bool byte_fallback_ = true;
    int32_t unk_id_ = kUnkId;

    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> special_token_to_id_;
    std::vector<std::string> sorted_special_tokens_;
    std::unordered_map<std::string, int32_t> bpe_ranks_;
    std::unordered_set<std::string> multichar_cjk_tokens_;

    void encode_non_special_tokens(const std::string& text, std::vector<std::string>& out_tokens) const;
    void bpe_merge_tokens(std::vector<std::string>& pieces) const;
};

} // namespace voxcpm2
