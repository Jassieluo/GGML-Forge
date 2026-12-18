#include "bpe_tokenizer.h"

#include <utility>
#include <vector>

namespace qwen3_tts {

namespace {

const std::vector<std::pair<std::string, int32_t>>& default_qwen3_special_tokens() {
    static const std::vector<std::pair<std::string, int32_t>> kDefaults = {
        {"<|endoftext|>", 151643},
        {"<|im_start|>", 151644},
        {"<|im_end|>", 151645},
        {"<|object_ref_start|>", 151646},
        {"<|object_ref_end|>", 151647},
        {"<|box_start|>", 151648},
        {"<|box_end|>", 151649},
        {"<|quad_start|>", 151650},
        {"<|quad_end|>", 151651},
        {"<|vision_start|>", 151652},
        {"<|vision_end|>", 151653},
        {"<|vision_pad|>", 151654},
        {"<|image_pad|>", 151655},
        {"<|video_pad|>", 151656},
        {"<tool_call>", 151657},
        {"</tool_call>", 151658},
        {"<|fim_prefix|>", 151659},
        {"<|fim_middle|>", 151660},
        {"<|fim_suffix|>", 151661},
        {"<|fim_pad|>", 151662},
        {"<|repo_name|>", 151663},
        {"<|file_sep|>", 151664},
        {"<tool_response>", 151665},
        {"</tool_response>", 151666},
        {"<think>", 151667},
        {"</think>", 151668},
        {"<|audio_start|>", 151669},
        {"<|audio_end|>", 151670},
        {"<tts_pad>", 151671},
        {"<tts_text_bos>", 151672},
        {"<tts_text_eod>", 151673},
        {"<tts_text_bos_single>", 151674},
        {"<|audio_pad|>", 151675},
    };
    return kDefaults;
}

} // namespace

bool ByteLevelBPETokenizer::load_from_dir(const std::string& dir_path, std::string& error) {
    if (!impl_.load_from_dir(dir_path, error)) {
        return false;
    }
    impl_.add_default_special_tokens(default_qwen3_special_tokens());
    return true;
}

bool ByteLevelBPETokenizer::load(
    const std::string& vocab_path,
    const std::string& merges_path,
    const std::string& tokenizer_config_path,
    std::string& error
) {
    if (!impl_.load(vocab_path, merges_path, tokenizer_config_path, error)) {
        return false;
    }
    impl_.add_default_special_tokens(default_qwen3_special_tokens());
    return true;
}

std::vector<int32_t> ByteLevelBPETokenizer::encode(const std::string& text) const {
    return impl_.encode(text);
}

std::vector<int32_t> ByteLevelBPETokenizer::encode_target_text(const std::string& text) const {
    return impl_.encode("<|im_start|>assistant\n" + text + "<|im_end|>\n<|im_start|>assistant\n");
}

std::vector<int32_t> ByteLevelBPETokenizer::encode_ref_text(const std::string& ref_text) const {
    return impl_.encode("<|im_start|>assistant\n" + ref_text + "<|im_end|>\n");
}

std::vector<int32_t> ByteLevelBPETokenizer::encode_instruct_text(const std::string& instruct) const {
    return impl_.encode("<|im_start|>user\n" + instruct + "<|im_end|>\n");
}

std::vector<int32_t> ByteLevelBPETokenizer::encode_role_prefix() const {
    return impl_.encode("<|im_start|>assistant\n");
}

int32_t ByteLevelBPETokenizer::token_to_id(const std::string& token) const {
    return impl_.token_to_id(token);
}

} // namespace qwen3_tts
