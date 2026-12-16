#pragma once

#include <string>
#include <vector>
#include <unordered_set>

namespace gpt_sovits {
namespace text {

// Provider-local multilingual text splitting utilities.

extern const std::unordered_set<char32_t> splits_dict;

bool is_subset_of_punctuation(const std::u32string& str);
bool is_decimal_point(const std::u32string& inp, size_t i);
bool has_word_character(const std::u32string& text);
std::u32string clean_formatted_decimals(const std::u32string& text);
std::u32string replace_consecutive_punctuation(const std::u32string& text);
std::u32string get_first_clause(const std::u32string& text);
std::vector<std::u32string> split_python(std::u32string todo_text);
std::vector<std::u32string> merge_short_text_in_array(const std::vector<std::u32string>& texts, size_t threshold = 5);
std::vector<std::u32string> split_big_text(const std::u32string& text, size_t max_len = 510);

std::vector<std::u32string> cut0(const std::u32string& inp);
std::vector<std::u32string> cut1(const std::u32string& inp);
std::vector<std::u32string> cut2(const std::u32string& inp);
std::vector<std::u32string> cut3(const std::u32string& inp);
std::vector<std::u32string> cut4(const std::u32string& inp);
std::vector<std::u32string> cut5(const std::u32string& inp);
std::vector<std::u32string> split_by_sentence_ends(const std::u32string& inp);
std::vector<std::u32string> pre_seg_text(
    const std::u32string& raw_text,
    const std::string& language,
    const std::string& split_method
);
std::string normalize_prompt_text(const std::string& prompt_text, const std::string& prompt_lang);

} // namespace text
} // namespace gpt_sovits
