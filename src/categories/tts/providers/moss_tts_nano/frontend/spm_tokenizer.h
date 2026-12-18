#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace moss_tts_nano {

class SpmTokenizer {
public:
    SpmTokenizer() = default;

    bool load_from_path(const std::string& path, std::string& error);
    bool is_loaded() const noexcept { return loaded_; }

    // Raw SentencePiece BPE encoding matching MossTTSNanoSentencePieceTokenizer
    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    size_t vocab_size() const noexcept { return pieces_.size(); }

    // Prompt builders matching prompting.py & modeling_moss_tts_nano.py
    std::vector<int32_t> build_user_prompt_prefix(int im_start_id) const;
    std::vector<int32_t> build_user_prompt_after_reference() const;
    std::vector<int32_t> build_assistant_prompt_prefix(int im_start_id, int im_end_id) const;

    // Output rows are [seq_len, n_vq + 1] row-major.
    std::vector<int32_t> build_voice_clone_prompt(
        const std::string& text,
        const int32_t* ref_codes,
        int ref_frames,
        int n_vq,
        int& out_seq_len) const;

    std::vector<int32_t> build_continuation_prompt(
        const std::string& text,
        const std::string& prompt_text,
        const int32_t* prompt_codes,
        int prompt_frames,
        int n_vq,
        int& out_seq_len) const;

    // Matches MossTTSNanoForCausalLM._split_text_into_best_sentences
    std::vector<std::string> split_text_for_voice_clone(
        const std::string& text,
        int max_tokens = 75) const;

    static constexpr int32_t kUnkId = 0;
    static constexpr int32_t kBosId = 1;
    static constexpr int32_t kEosId = 2;
    static constexpr int32_t kPadId = 3;
    static constexpr int32_t kImStartId = 4;
    static constexpr int32_t kImEndId = 5;
    static constexpr int32_t kAudioStartId = 6;
    static constexpr int32_t kAudioEndId = 7;
    static constexpr int32_t kAudioUserSlotId = 8;
    static constexpr int32_t kAudioAssistantSlotId = 9;
    static constexpr int32_t kAudioPadId = 1024;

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

    std::vector<PieceInfo> pieces_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::vector<std::string> user_defined_sorted_;
    int32_t byte_token_ids_[256]{};

    std::vector<uint32_t> xcda_array_;
    std::string prefix_replacements_;

    std::string normalize_text(const std::string& input) const;
    void bpe_encode_segment(const std::string& seg, std::vector<int32_t>& out) const;
};

} // namespace moss_tts_nano
