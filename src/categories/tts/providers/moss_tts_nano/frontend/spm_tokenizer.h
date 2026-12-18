#pragma once

#include "domains/text/tokenizers/sentencepiece.h"

#include <cstdint>
#include <string>
#include <vector>

namespace moss_tts_nano {

class SpmTokenizer {
public:
    SpmTokenizer() = default;

    bool load_from_path(const std::string& path, std::string& error) {
        return spm_.load_from_path(path, error);
    }
    bool is_loaded() const noexcept { return spm_.is_loaded(); }

    std::vector<int32_t> encode(const std::string& text) const {
        return spm_.encode(text);
    }
    std::string decode(const std::vector<int32_t>& ids) const {
        return spm_.decode(ids);
    }
    size_t vocab_size() const noexcept { return spm_.vocab_size(); }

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
    domains::text::SentencePieceTokenizer spm_;
};

} // namespace moss_tts_nano
