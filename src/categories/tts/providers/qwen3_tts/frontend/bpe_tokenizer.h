#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qwen3_tts {

class ByteLevelBPETokenizer {
public:
    ByteLevelBPETokenizer() = default;

    // Load from a directory containing vocab.json and merges.txt (and optional tokenizer_config.json).
    bool load_from_dir(const std::string& dir_path, std::string& error);
    bool load(
        const std::string& vocab_path,
        const std::string& merges_path,
        const std::string& tokenizer_config_path,
        std::string& error);

    bool is_loaded() const noexcept { return loaded_; }

    // Standard Qwen3 chat-template helpers returning full sequence IDs.
    std::vector<int32_t> encode(const std::string& text) const;
    std::vector<int32_t> encode_target_text(const std::string& text) const;
    std::vector<int32_t> encode_ref_text(const std::string& ref_text) const;
    std::vector<int32_t> encode_instruct_text(const std::string& instruct) const;

    // Raw text slice helpers matching modeling_qwen3_tts.py offsets:
    //   target body = encode_target_text(text)[3:-5] == encode(text)
    //   ref body    = encode_ref_text(ref_text)[3:-2] == encode(ref_text)
    std::vector<int32_t> encode_role_prefix() const;

    int32_t token_to_id(const std::string& token) const;
    size_t vocab_size() const noexcept { return token_to_id_.size(); }

    static constexpr int32_t kEndOfTextId = 151643;
    static constexpr int32_t kImStartId = 151644;
    static constexpr int32_t kImEndId = 151645;

private:
    bool loaded_ = false;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> special_token_to_id_;
    std::vector<std::string> sorted_special_tokens_;
    std::unordered_map<std::string, int32_t> bpe_ranks_;
    std::vector<std::string> byte_to_unicode_;

    void init_default_special_tokens();
    void init_byte_to_unicode();
    void encode_non_special(const std::string& text, std::vector<int32_t>& out_ids) const;
    void bpe_encode_piece(const std::string& byte_mapped_piece, std::vector<int32_t>& out_ids) const;
};

} // namespace qwen3_tts
