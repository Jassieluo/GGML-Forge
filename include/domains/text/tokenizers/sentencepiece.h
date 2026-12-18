#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace domains::text {

// Native SentencePiece (.model protobuf) BPE tokenizer with XCDA NFKC normalizer,
// user-defined token matching, and byte fallback (<0xXX>).
class SentencePieceTokenizer {
public:
    SentencePieceTokenizer() = default;

    bool load_from_path(const std::string& path, std::string& error);
    bool is_loaded() const noexcept { return loaded_; }

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    size_t vocab_size() const noexcept { return pieces_.size(); }
    int32_t piece_to_id(const std::string& piece) const;
    std::string id_to_piece(int32_t id) const;
    int piece_type(int32_t id) const;

    int32_t unk_id() const noexcept { return unk_id_; }
    int32_t bos_id() const noexcept { return bos_id_; }
    int32_t eos_id() const noexcept { return eos_id_; }
    int32_t pad_id() const noexcept { return pad_id_; }

private:
    struct PieceInfo {
        std::string text;
        float score = 0.0f;
        int type = 1; // 1=normal, 2=unknown, 3=control, 4=user_defined, 6=byte
    };

    bool loaded_ = false;
    bool add_dummy_prefix_ = true;
    bool remove_extra_whitespaces_ = true;
    bool escape_whitespaces_ = true;

    int32_t unk_id_ = 0;
    int32_t bos_id_ = 1;
    int32_t eos_id_ = 2;
    int32_t pad_id_ = -1;

    std::vector<PieceInfo> pieces_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::vector<std::string> user_defined_sorted_;
    int32_t byte_token_ids_[256]{};

    std::vector<uint32_t> xcda_array_;
    std::string prefix_replacements_;

    std::string normalize_text(const std::string& input) const;
    void bpe_encode_segment(const std::string& seg, std::vector<int32_t>& out) const;
};

} // namespace domains::text
