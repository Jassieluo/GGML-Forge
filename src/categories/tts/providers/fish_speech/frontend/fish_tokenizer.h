#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace fish_speech {

class FishTokenizer {
public:
    FishTokenizer() = default;

    // Load from a HuggingFace `tokenizer.json` file or directory containing `tokenizer.json`.
    bool load_from_path(const std::string& path, std::string& error);
    bool is_loaded() const noexcept { return loaded_; }

    // Raw text / special-token encoding matching AutoTokenizer.encode(text, add_special_tokens=False).
    std::vector<int32_t> encode(const std::string& text) const;
    int32_t token_to_id(const std::string& token) const;
    size_t vocab_size() const noexcept { return token_to_id_.size(); }

    int32_t endo_of_text_id() const noexcept { return endo_of_text_id_; }
    int32_t pad_id() const noexcept { return pad_id_; }
    int32_t im_start_id() const noexcept { return im_start_id_; }
    int32_t im_end_id() const noexcept { return im_end_id_; }
    int32_t semantic_begin_id() const noexcept { return semantic_begin_id_; }
    int32_t semantic_end_id() const noexcept { return semantic_end_id_; }
    int32_t codebook_size() const noexcept {
        return (semantic_end_id_ >= semantic_begin_id_ && semantic_begin_id_ > 0)
            ? (semantic_end_id_ - semantic_begin_id_ + 1)
            : 4096;
    }

private:
    bool loaded_ = false;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> added_token_to_id_;
    std::unordered_map<char, std::vector<std::string>> added_by_first_char_;
    std::unordered_map<std::string, int32_t> bpe_ranks_;
    std::vector<std::string> byte_to_unicode_;

    int32_t endo_of_text_id_ = 151643;
    int32_t pad_id_ = 151669;
    int32_t im_start_id_ = 151644;
    int32_t im_end_id_ = 151645;
    int32_t semantic_begin_id_ = 151678;
    int32_t semantic_end_id_ = 155773;

    void init_byte_to_unicode();
    void encode_non_special(const std::string& text, std::vector<int32_t>& out_ids) const;
    void bpe_encode_piece(const std::string& byte_mapped_piece, std::vector<int32_t>& out_ids) const;
};

} // namespace fish_speech
