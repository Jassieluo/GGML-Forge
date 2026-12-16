#include "providers/gpt_sovits/frontend/text_utils.h"
#include "providers/gpt_sovits/frontend/utf8_utils.hpp"
#include <algorithm>
#include <cstddef>

namespace gpt_sovits {
namespace text {

namespace {

bool is_ascii_whitespace(char32_t cp) {
    return cp == U' ' || cp == U'\t' || cp == U'\r' || cp == U'\n' || cp == 0x3000;
}

std::u32string trim_newlines(const std::u32string& text) {
    size_t begin = 0;
    while (begin < text.size() && (text[begin] == U'\n' || text[begin] == U'\r')) {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin && (text[end - 1] == U'\n' || text[end - 1] == U'\r')) {
        --end;
    }
    return text.substr(begin, end - begin);
}

std::u32string trim_whitespace(const std::u32string& text) {
    size_t begin = 0;
    while (begin < text.size() && is_ascii_whitespace(text[begin])) {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin && is_ascii_whitespace(text[end - 1])) {
        --end;
    }
    return text.substr(begin, end - begin);
}

std::u32string trim_char(const std::u32string& text, char32_t target) {
    size_t begin = 0;
    while (begin < text.size() && text[begin] == target) {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin && text[end - 1] == target) {
        --end;
    }
    return text.substr(begin, end - begin);
}

std::vector<std::u32string> split_on_newlines(const std::vector<std::u32string>& chunks) {
    std::vector<std::u32string> lines;
    for (const auto& chunk : chunks) {
        size_t start = 0;
        for (size_t i = 0; i <= chunk.size(); ++i) {
            if (i == chunk.size() || chunk[i] == U'\n') {
                std::u32string line = chunk.substr(start, i - start);
                if (!line.empty() && line.back() == U'\r') {
                    line.pop_back();
                }
                lines.push_back(std::move(line));
                start = i + 1;
            }
        }
    }
    return lines;
}

} // namespace

static std::u32string replace_all_u32(std::u32string str, const std::u32string& from, const std::u32string& to) {
    size_t start_pos = 0;
    while ((start_pos = str.find(from, start_pos)) != std::u32string::npos) {
        str.replace(start_pos, from.length(), to);
        start_pos += to.length();
    }
    return str;
}

const std::unordered_set<char32_t> splits_dict = {
    U'，', U'。', U'？', U'！', U',', U'.', U'?', U'!', U'~', U':', U'：', U'—', U'…', U'、', U';', U'；'
};

bool is_subset_of_punctuation(const std::u32string& str) {
    static const std::unordered_set<char32_t> puncs = {
        U'!', U'?', U'…', U',', U'.', U'-', U' ', U'\t', U'\r', U'\n',
        U'，', U'。', U'？', U'！', U'~', U':', U'：', U'—', U'、', U';', U'；'
    };
    for (char32_t cp : str) {
        if (puncs.find(cp) == puncs.end()) {
            return false;
        }
    }
    return true;
}

bool has_word_character(const std::u32string& text) {
    for (char32_t cp : text) {
        if ((cp >= U'0' && cp <= U'9') ||
            (cp >= U'A' && cp <= U'Z') ||
            (cp >= U'a' && cp <= U'z') ||
            cp == U'_' ||
            phonemizer::is_cjk_char(cp) ||
            (cp >= 0x3040 && cp <= 0x30FF) || // Hiragana / Katakana
            (cp >= 0xAC00 && cp <= 0xD7AF) || // Hangul
            (cp >= 0x00C0 && cp <= 0x024F)) { // Latin Extended
            return true;
        }
    }
    return false;
}

bool is_decimal_point(const std::u32string& inp, size_t i) {
    if (inp[i] != U'.') return false;
    if (i == 0 || i + 1 >= inp.size()) return false;
    char32_t prev = inp[i - 1];
    if (prev < U'0' || prev > U'9') return false;
    for (size_t j = i + 1; j < inp.size(); ++j) {
        char32_t next = inp[j];
        if (next >= U'0' && next <= U'9') {
            return true;
        }
        if ((next >= 0x4E00 && next <= 0x9FFF) ||
            (next >= U'A' && next <= U'Z') ||
            (next >= U'a' && next <= U'z') ||
            next == U'。' || next == U'？' || next == U'！' || next == U'?' || next == U'!' ||
            next == U'，' || next == U',' || next == U'、' || next == U'；' || next == U';') {
            break;
        }
    }
    return false;
}

std::u32string clean_formatted_decimals(const std::u32string& text) {
    std::u32string result;
    result.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        char32_t cp = text[i];
        result.push_back(cp);
        if (cp == U'.' && result.size() >= 2 && result[result.size() - 2] >= U'0' && result[result.size() - 2] <= U'9') {
            size_t next_digit_idx = 0;
            for (size_t j = i + 1; j < text.size(); ++j) {
                char32_t n = text[j];
                if (n >= U'0' && n <= U'9') {
                    next_digit_idx = j;
                    break;
                }
                if (n != U' ' && n != U'\t' && n != U'\r' && n != U'\n' && n != U'|' && n != U'│') {
                    break;
                }
            }
            if (next_digit_idx > 0) {
                i = next_digit_idx - 1;
            }
        }
    }
    return result;
}

std::u32string replace_consecutive_punctuation(const std::u32string& text) {
    static const std::unordered_set<char32_t> target_puncs = {
        U'!', U'?', U'…', U',', U'.', U'-'
    };
    std::u32string result;
    result.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        char32_t cp = text[i];
        result.push_back(cp);
        if (target_puncs.find(cp) != target_puncs.end()) {
            size_t j = i + 1;
            while (j < text.size() && target_puncs.find(text[j]) != target_puncs.end()) {
                ++j;
            }
            i = j;
        } else {
            ++i;
        }
    }
    return result;
}

std::u32string get_first_clause(const std::u32string& text) {
    size_t pos = 0;
    while (pos < text.size() && splits_dict.find(text[pos]) == splits_dict.end()) {
        ++pos;
    }
    return trim_whitespace(text.substr(0, pos));
}

std::vector<std::u32string> split_python(std::u32string todo_text) {
    if (todo_text.empty()) return {};
    todo_text = replace_all_u32(todo_text, U"……", U"。");
    todo_text = replace_all_u32(todo_text, U"——", U"，");
    if (splits_dict.find(todo_text.back()) == splits_dict.end()) {
        todo_text += U"。";
    }
    size_t i_split_head = 0;
    size_t i_split_tail = 0;
    size_t len_text = todo_text.size();
    std::vector<std::u32string> todo_texts;
    while (true) {
        if (i_split_head >= len_text) break;
        if (splits_dict.find(todo_text[i_split_head]) != splits_dict.end()) {
            i_split_head++;
            todo_texts.push_back(todo_text.substr(i_split_tail, i_split_head - i_split_tail));
            i_split_tail = i_split_head;
        } else {
            i_split_head++;
        }
    }
    return todo_texts;
}

std::vector<std::u32string> merge_short_text_in_array(const std::vector<std::u32string>& texts, size_t threshold) {
    if (texts.size() < 2) {
        return texts;
    }
    std::vector<std::u32string> result;
    std::u32string text;
    for (const auto& ele : texts) {
        text += ele;
        if (text.size() >= threshold) {
            result.push_back(std::move(text));
            text.clear();
        }
    }
    if (!text.empty()) {
        if (result.empty()) {
            result.push_back(std::move(text));
        } else {
            result.back() += text;
        }
    }
    return result;
}

std::vector<std::u32string> split_big_text(const std::u32string& text, size_t max_len) {
    if (text.size() <= max_len || max_len == 0) {
        return text.empty() ? std::vector<std::u32string>{} : std::vector<std::u32string>{text};
    }

    // Reproduces re.split("([" + punctuation + "])", text)
    std::vector<std::u32string> segments;
    size_t start = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if (splits_dict.find(text[i]) != splits_dict.end()) {
            segments.push_back(text.substr(start, i - start));
            segments.push_back(text.substr(i, 1));
            start = i + 1;
        }
    }
    segments.push_back(text.substr(start));

    std::vector<std::u32string> result;
    std::u32string current_segment;

    auto flush_segment = [&](std::u32string seg) {
        if (seg.empty()) return;
        for (size_t pos = 0; pos < seg.size(); pos += max_len) {
            result.push_back(seg.substr(pos, max_len));
        }
    };

    for (const auto& segment : segments) {
        if (segment.empty()) continue;
        if (current_segment.size() + segment.size() > max_len) {
            flush_segment(std::move(current_segment));
            current_segment = segment;
        } else {
            current_segment += segment;
        }
    }
    flush_segment(std::move(current_segment));
    return result;
}

std::vector<std::u32string> cut0(const std::u32string& raw_inp) {
    std::u32string inp = trim_newlines(raw_inp);
    if (!inp.empty() && !is_subset_of_punctuation(inp)) return { inp };
    return {};
}

std::vector<std::u32string> cut1(const std::u32string& raw_inp) {
    std::u32string inp = trim_newlines(raw_inp);
    if (inp.empty()) return {};
    std::vector<std::u32string> inps = split_python(inp);
    std::vector<size_t> split_idx;
    for (size_t i = 0; i < inps.size(); i += 4) {
        split_idx.push_back(i);
    }
    std::vector<std::u32string> opts;
    if (split_idx.size() > 1) {
        split_idx.back() = inps.size();
        for (size_t idx = 0; idx + 1 < split_idx.size(); ++idx) {
            std::u32string merged;
            for (size_t k = split_idx[idx]; k < split_idx[idx + 1]; ++k) {
                merged += inps[k];
            }
            opts.push_back(std::move(merged));
        }
    } else {
        opts.push_back(inp);
    }
    std::vector<std::u32string> filtered_opts;
    for (const auto& item : opts) {
        if (!item.empty() && !is_subset_of_punctuation(item)) filtered_opts.push_back(item);
    }
    return filtered_opts;
}

std::vector<std::u32string> cut2(const std::u32string& raw_inp) {
    std::u32string inp = trim_newlines(raw_inp);
    if (inp.empty()) return {};
    std::vector<std::u32string> inps = split_python(inp);
    if (inps.size() < 2) {
        if (!is_subset_of_punctuation(inp)) return { inp };
        return {};
    }
    std::vector<std::u32string> opts;
    size_t summ = 0;
    std::u32string tmp_str = U"";
    for (size_t i = 0; i < inps.size(); ++i) {
        summ += inps[i].size();
        tmp_str += inps[i];
        if (summ > 50) {
            summ = 0;
            opts.push_back(tmp_str);
            tmp_str = U"";
        }
    }
    if (!tmp_str.empty()) opts.push_back(tmp_str);
    if (opts.size() > 1 && opts.back().size() < 50) {
        opts[opts.size() - 2] = opts[opts.size() - 2] + opts.back();
        opts.pop_back();
    }
    std::vector<std::u32string> filtered_opts;
    for (const auto& item : opts) {
        if (!item.empty() && !is_subset_of_punctuation(item)) filtered_opts.push_back(item);
    }
    return filtered_opts;
}

std::vector<std::u32string> cut3(const std::u32string& raw_inp) {
    std::u32string inp = trim_char(trim_newlines(raw_inp), U'。');
    if (inp.empty()) return {};
    std::vector<std::u32string> opts;
    std::u32string current = U"";
    for (char32_t cp : inp) {
        if (cp == U'。') {
            if (!current.empty() && !is_subset_of_punctuation(current)) opts.push_back(current);
            current = U"";
        } else {
            current += cp;
        }
    }
    if (!current.empty() && !is_subset_of_punctuation(current)) opts.push_back(current);
    return opts;
}

std::vector<std::u32string> cut4(const std::u32string& raw_inp) {
    std::u32string inp = trim_char(trim_newlines(raw_inp), U'.');
    if (inp.empty()) return {};
    std::vector<std::u32string> opts;
    std::u32string current = U"";
    for (size_t i = 0; i < inp.size(); ++i) {
        char32_t cp = inp[i];
        if (cp == U'.') {
            if (is_decimal_point(inp, i)) {
                current += cp;
            } else {
                if (!current.empty() && !is_subset_of_punctuation(current)) opts.push_back(current);
                current = U"";
            }
        } else {
            current += cp;
        }
    }
    if (!current.empty() && !is_subset_of_punctuation(current)) opts.push_back(current);
    return opts;
}

std::vector<std::u32string> cut5(const std::u32string& raw_inp) {
    std::u32string inp = trim_newlines(raw_inp);
    if (inp.empty()) return {};
    static const std::unordered_set<char32_t> punds = {
        U',', U'.', U';', U'?', U'!', U'、', U'，', U'。', U'？', U'！', U'；', U'：', U'…'
    };
    std::vector<std::u32string> mergeitems;
    std::u32string items = U"";
    for (size_t i = 0; i < inp.size(); ++i) {
        char32_t cp = inp[i];
        if (punds.find(cp) != punds.end()) {
            if (is_decimal_point(inp, i)) {
                items += cp;
            } else {
                items += cp;
                mergeitems.push_back(items);
                items = U"";
            }
        } else {
            items += cp;
        }
    }
    if (!items.empty()) mergeitems.push_back(items);
    std::vector<std::u32string> opts;
    for (const auto& item : mergeitems) {
        if (item.empty()) continue;
        bool all_punds = true;
        for (char32_t cp : item) {
            if (punds.find(cp) == punds.end() && !is_ascii_whitespace(cp)) {
                all_punds = false;
                break;
            }
        }
        if (!all_punds) opts.push_back(item);
    }
    return opts;
}

std::vector<std::u32string> split_by_sentence_ends(const std::u32string& inp) {
    static const std::unordered_set<char32_t> sentence_ends = {
        U'。', U'？', U'！', U'.', U'?', U'!'
    };
    std::vector<std::u32string> res;
    std::u32string current = U"";

    for (size_t i = 0; i < inp.size(); ++i) {
        char32_t cp = inp[i];
        current += cp;

        if (sentence_ends.find(cp) != sentence_ends.end()) {
            if (!is_decimal_point(inp, i)) {
                res.push_back(current);
                current = U"";
            }
        }
    }

    if (!current.empty()) {
        res.push_back(current);
    }
    return res;
}

std::vector<std::u32string> pre_seg_text(
    const std::u32string& raw_text,
    const std::string& language,
    const std::string& split_method
) {
    std::u32string text = clean_formatted_decimals(raw_text);
    text = replace_consecutive_punctuation(text);
    text = trim_newlines(text);
    if (text.empty()) return {};

    const char32_t terminal_punc = (language == "en") ? U'.' : U'。';
    if (splits_dict.find(text[0]) == splits_dict.end() && get_first_clause(text).size() < 4) {
        text.insert(text.begin(), terminal_punc);
    }

    std::vector<std::u32string> cut_chunks;
    if (split_method == "cut1") {
        cut_chunks = cut1(text);
    } else if (split_method == "cut2") {
        cut_chunks = cut2(text);
    } else if (split_method == "cut3") {
        cut_chunks = cut3(text);
    } else if (split_method == "cut4") {
        cut_chunks = cut4(text);
    } else if (split_method == "cut5" || split_method == "5") {
        cut_chunks = cut5(text);
    } else {
        cut_chunks = cut0(text);
    }

    std::vector<std::u32string> lines = split_on_newlines(cut_chunks);
    std::vector<std::u32string> filtered;
    filtered.reserve(lines.size());
    for (auto& line : lines) {
        if (!trim_whitespace(line).empty()) {
            filtered.push_back(std::move(line));
        }
    }

    std::vector<std::u32string> merged = merge_short_text_in_array(filtered, 5);
    std::vector<std::u32string> results;
    for (auto& seg : merged) {
        seg = trim_whitespace(seg);
        if (seg.empty() || !has_word_character(seg)) {
            continue;
        }
        if (splits_dict.find(seg.back()) == splits_dict.end()) {
            seg.push_back(terminal_punc);
        }
        if (seg.size() > 510) {
            auto parts = split_big_text(seg, 510);
            for (auto& part : parts) {
                part = trim_whitespace(part);
                if (!part.empty() && has_word_character(part)) {
                    results.push_back(std::move(part));
                }
            }
        } else {
            results.push_back(std::move(seg));
        }
    }
    return results;
}

std::string normalize_prompt_text(const std::string& prompt_text, const std::string& prompt_lang) {
    std::u32string u32 = trim_newlines(phonemizer::utf8_to_utf32(prompt_text));
    if (u32.empty()) return "";
    if (splits_dict.find(u32.back()) == splits_dict.end()) {
        u32.push_back((prompt_lang == "en") ? U'.' : U'。');
    }
    return phonemizer::utf32_to_utf8(u32);
}

} // namespace text
} // namespace gpt_sovits
