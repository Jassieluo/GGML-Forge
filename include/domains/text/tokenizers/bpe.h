#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace domains::text {

// HuggingFace / GPT-2 / Qwen2-style Byte-level BPE tokenizer
// loading from vocab.json + merges.txt (+ optional tokenizer_config.json).
class ByteLevelBPETokenizer {
public:
    ByteLevelBPETokenizer() = default;

    bool load_from_dir(const std::string& dir_path, std::string& error);
    bool load(
        const std::string& vocab_path,
        const std::string& merges_path,
        const std::string& tokenizer_config_path,
        std::string& error);

    void add_special_token(const std::string& token, int32_t id);
    void add_default_special_tokens(const std::vector<std::pair<std::string, int32_t>>& defaults);

    bool is_loaded() const noexcept { return loaded_; }

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    int32_t token_to_id(const std::string& token) const;
    std::string id_to_token(int32_t id) const;
    size_t vocab_size() const noexcept { return token_to_id_.size(); }

private:
    bool loaded_ = false;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<int32_t, std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> special_token_to_id_;
    std::vector<std::string> sorted_special_tokens_;
    std::unordered_map<std::string, int32_t> bpe_ranks_;
    std::vector<std::string> byte_to_unicode_;
    std::unordered_map<std::string, uint8_t> unicode_to_byte_;

    void init_byte_tables();
    void encode_non_special(const std::string& text, std::vector<int32_t>& out_ids) const;
    void bpe_encode_piece(const std::string& byte_mapped_piece, std::vector<int32_t>& out_ids) const;
    void rebuild_sorted_special_tokens();
};

} // namespace domains::text
