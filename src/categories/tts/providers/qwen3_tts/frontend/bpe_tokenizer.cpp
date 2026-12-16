#include "bpe_tokenizer.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace qwen3_tts {
namespace {

#include "unicode_tables.inc"

inline bool in_ranges(uint32_t cp, const CodepointRange* ranges, size_t count) {
    size_t lo = 0;
    size_t hi = count;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (cp < ranges[mid].start) {
            hi = mid;
        } else if (cp > ranges[mid].end) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

inline bool is_unicode_letter(uint32_t cp) {
    return in_ranges(cp, kLetterRanges, sizeof(kLetterRanges) / sizeof(kLetterRanges[0]));
}

inline bool is_unicode_number(uint32_t cp) {
    return in_ranges(cp, kNumberRanges, sizeof(kNumberRanges) / sizeof(kNumberRanges[0]));
}

inline bool is_unicode_space(uint32_t cp) {
    return in_ranges(cp, kSpaceRanges, sizeof(kSpaceRanges) / sizeof(kSpaceRanges[0]));
}

inline bool is_newline(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

struct Utf8Codepoint {
    uint32_t cp = 0;
    size_t byte_start = 0;
    size_t byte_end = 0;
};

std::vector<Utf8Codepoint> decode_utf8(const std::string& s) {
    std::vector<Utf8Codepoint> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const size_t start = i;
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        if (b0 < 0x80) {
            cp = b0;
            ++i;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
            i += 2;
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((b0 & 0x0Fu) << 12) |
                 ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
            i += 3;
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((b0 & 0x07u) << 18) |
                 ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
            i += 4;
        } else {
            cp = b0;
            ++i;
        }
        out.push_back({cp, start, i});
    }
    return out;
}

void append_utf8(std::string& dst, uint32_t cp) {
    if (cp <= 0x7Fu) {
        dst.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool read_file_bytes(const std::string& path, std::string& out, std::string& error) {
    std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
    if (!in) {
        error = "failed to open file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

// Lightweight UTF-8 JSON parser for vocab.json and tokenizer_config.json.
class SimpleJsonParser {
public:
    explicit SimpleJsonParser(const std::string& input) : s_(input) {}

    void parse_vocab(std::unordered_map<std::string, int32_t>& out) {
        pos_ = 0;
        skip_bom_and_ws();
        expect('{');
        if (consume('}')) return;
        do {
            std::string key = parse_string();
            expect(':');
            int64_t val = parse_int();
            out.emplace(std::move(key), static_cast<int32_t>(val));
        } while (consume(','));
        expect('}');
    }

    void parse_added_tokens_from_config(std::unordered_map<std::string, int32_t>& added) {
        pos_ = 0;
        skip_bom_and_ws();
        expect('{');
        if (consume('}')) return;
        do {
            const std::string key = parse_string();
            expect(':');
            if (key == "added_tokens_decoder") {
                expect('{');
                if (!consume('}')) {
                    do {
                        const std::string id_str = parse_string();
                        expect(':');
                        const int32_t id = static_cast<int32_t>(std::stol(id_str));
                        std::string content;
                        expect('{');
                        if (!consume('}')) {
                            do {
                                const std::string f = parse_string();
                                expect(':');
                                if (f == "content") {
                                    content = parse_string();
                                } else {
                                    skip_value();
                                }
                            } while (consume(','));
                            expect('}');
                        }
                        if (!content.empty()) {
                            added[content] = id;
                        }
                    } while (consume(','));
                    expect('}');
                }
            } else {
                skip_value();
            }
        } while (consume(','));
        expect('}');
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    [[noreturn]] void fail(const char* msg) const {
        throw std::runtime_error(std::string("JSON parse error at byte ") + std::to_string(pos_) + ": " + msg);
    }

    void skip_bom_and_ws() {
        if (s_.size() >= 3 &&
            static_cast<unsigned char>(s_[0]) == 0xEF &&
            static_cast<unsigned char>(s_[1]) == 0xBB &&
            static_cast<unsigned char>(s_[2]) == 0xBF) {
            pos_ = 3;
        }
        skip_ws();
    }

    void skip_ws() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool consume(char ch) {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    void expect(char ch) {
        if (!consume(ch)) fail("unexpected character");
    }

    unsigned parse_hex4() {
        if (pos_ + 4 > s_.size()) fail("incomplete \\u escape");
        unsigned v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<unsigned>(c - 'A' + 10);
            else fail("invalid hex digit");
        }
        return v;
    }

    std::string parse_string() {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_++] != '"') fail("expected string");
        std::string out;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= s_.size()) fail("incomplete escape");
            const char esc = s_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF &&
                        pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                        pos_ += 2;
                        const uint32_t low = parse_hex4();
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (low - 0xDC00u);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("unknown escape");
            }
        }
        fail("unterminated string");
    }

    int64_t parse_int() {
        skip_ws();
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ == start) fail("expected integer");
        return std::stoll(s_.substr(start, pos_ - start));
    }

    void skip_number() {
        skip_ws();
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                                    s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
                                    s_[pos_] == '+' || s_[pos_] == '-')) {
            ++pos_;
        }
        if (pos_ == start) fail("expected number");
    }

    void skip_literal(const char* lit) {
        while (*lit) {
            if (pos_ >= s_.size() || s_[pos_++] != *lit++) fail("invalid literal");
        }
    }

    void skip_value() {
        skip_ws();
        if (pos_ >= s_.size()) fail("unexpected EOF");
        const char c = s_[pos_];
        if (c == '"') {
            parse_string();
        } else if (c == '{') {
            ++pos_;
            if (consume('}')) return;
            do {
                parse_string();
                expect(':');
                skip_value();
            } while (consume(','));
            expect('}');
        } else if (c == '[') {
            ++pos_;
            if (consume(']')) return;
            do {
                skip_value();
            } while (consume(','));
            expect(']');
        } else if (c == 't') {
            skip_literal("true");
        } else if (c == 'f') {
            skip_literal("false");
        } else if (c == 'n') {
            skip_literal("null");
        } else {
            skip_number();
        }
    }
};

inline bool ascii_ieq(uint32_t cp, char ch) {
    if (cp > 0x7Fu) return false;
    return std::tolower(static_cast<unsigned char>(cp)) == std::tolower(static_cast<unsigned char>(ch));
}

// Match Qwen2 contraction (?i:'s|'t|'re|'ve|'m|'ll|'d) at codepoint index i.
// Returns matched codepoint count (0 if no match).
size_t match_contraction(const std::vector<Utf8Codepoint>& cps, size_t i) {
    if (i >= cps.size() || cps[i].cp != '\'') return 0;
    if (i + 1 < cps.size()) {
        const uint32_t c1 = cps[i + 1].cp;
        if (ascii_ieq(c1, 's') || ascii_ieq(c1, 't') || ascii_ieq(c1, 'm') || ascii_ieq(c1, 'd')) {
            return 2;
        }
        if (i + 2 < cps.size()) {
            const uint32_t c2 = cps[i + 2].cp;
            if ((ascii_ieq(c1, 'r') && ascii_ieq(c2, 'e')) ||
                (ascii_ieq(c1, 'v') && ascii_ieq(c2, 'e')) ||
                (ascii_ieq(c1, 'l') && ascii_ieq(c2, 'l'))) {
                return 3;
            }
        }
    }
    return 0;
}

// Exact port of Qwen2 regex pre-tokenizer:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::pair<size_t, size_t>> pretokenize_qwen2(const std::string& text) {
    std::vector<std::pair<size_t, size_t>> spans;
    const auto cps = decode_utf8(text);
    const size_t n = cps.size();
    size_t i = 0;

    while (i < n) {
        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (const size_t clen = match_contraction(cps, i); clen > 0) {
            spans.emplace_back(cps[i].byte_start, cps[i + clen - 1].byte_end);
            i += clen;
            continue;
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (is_unicode_letter(cps[i].cp)) {
            size_t j = i + 1;
            while (j < n && is_unicode_letter(cps[j].cp)) ++j;
            spans.emplace_back(cps[i].byte_start, cps[j - 1].byte_end);
            i = j;
            continue;
        }
        if (!is_newline(cps[i].cp) && !is_unicode_number(cps[i].cp) &&
            i + 1 < n && is_unicode_letter(cps[i + 1].cp)) {
            size_t j = i + 2;
            while (j < n && is_unicode_letter(cps[j].cp)) ++j;
            spans.emplace_back(cps[i].byte_start, cps[j - 1].byte_end);
            i = j;
            continue;
        }

        // 3. \p{N} (single digit/number, no +)
        if (is_unicode_number(cps[i].cp)) {
            spans.emplace_back(cps[i].byte_start, cps[i].byte_end);
            ++i;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        {
            const size_t pstart = (cps[i].cp == ' ') ? (i + 1) : i;
            if (pstart < n && !is_unicode_space(cps[pstart].cp) &&
                !is_unicode_letter(cps[pstart].cp) && !is_unicode_number(cps[pstart].cp)) {
                size_t j = pstart + 1;
                while (j < n && !is_unicode_space(cps[j].cp) &&
                       !is_unicode_letter(cps[j].cp) && !is_unicode_number(cps[j].cp)) {
                    ++j;
                }
                while (j < n && is_newline(cps[j].cp)) {
                    ++j;
                }
                spans.emplace_back(cps[i].byte_start, cps[j - 1].byte_end);
                i = j;
                continue;
            }
        }

        // 5. \s*[\r\n]+
        if (is_unicode_space(cps[i].cp)) {
            size_t j = i;
            size_t last_nl_end = 0;
            while (j < n && is_unicode_space(cps[j].cp)) {
                if (is_newline(cps[j].cp)) {
                    last_nl_end = j + 1;
                }
                ++j;
            }
            if (last_nl_end > i) {
                spans.emplace_back(cps[i].byte_start, cps[last_nl_end - 1].byte_end);
                i = last_nl_end;
                continue;
            }

            // 6. \s+(?!\S)
            if (j == n) {
                spans.emplace_back(cps[i].byte_start, cps[j - 1].byte_end);
                i = j;
                continue;
            }
            if (j - i >= 2) {
                spans.emplace_back(cps[i].byte_start, cps[j - 2].byte_end);
                i = j - 1;
                continue;
            }

            // 7. \s+
            spans.emplace_back(cps[i].byte_start, cps[j - 1].byte_end);
            i = j;
            continue;
        }

        // Fallback (should not happen since spaces/non-spaces partition all codepoints)
        spans.emplace_back(cps[i].byte_start, cps[i].byte_end);
        ++i;
    }
    return spans;
}

} // namespace

void ByteLevelBPETokenizer::init_default_special_tokens() {
    static constexpr std::pair<const char*, int32_t> kDefaults[] = {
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
    for (const auto& [tok, id] : kDefaults) {
        special_token_to_id_[tok] = id;
    }
}

void ByteLevelBPETokenizer::init_byte_to_unicode() {
    byte_to_unicode_.assign(256, {});
    std::array<bool, 256> direct{};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;

    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(extra++);
        append_utf8(byte_to_unicode_[b], cp);
    }
}

bool ByteLevelBPETokenizer::load_from_dir(const std::string& dir_path, std::string& error) {
    const std::filesystem::path dir = std::filesystem::u8path(dir_path);
    const std::string vocab_path = (dir / "vocab.json").u8string();
    const std::string merges_path = (dir / "merges.txt").u8string();
    const std::filesystem::path cfg = dir / "tokenizer_config.json";
    const std::string cfg_path = std::filesystem::exists(cfg) ? cfg.u8string() : "";
    return load(vocab_path, merges_path, cfg_path, error);
}

bool ByteLevelBPETokenizer::load(
    const std::string& vocab_path,
    const std::string& merges_path,
    const std::string& tokenizer_config_path,
    std::string& error
) {
    loaded_ = false;
    token_to_id_.clear();
    special_token_to_id_.clear();
    sorted_special_tokens_.clear();
    bpe_ranks_.clear();

    init_byte_to_unicode();
    init_default_special_tokens();

    std::string vocab_text;
    if (!read_file_bytes(vocab_path, vocab_text, error)) return false;
    try {
        SimpleJsonParser parser(vocab_text);
        parser.parse_vocab(token_to_id_);
    } catch (const std::exception& ex) {
        error = std::string("failed to parse vocab.json: ") + ex.what();
        return false;
    }

    if (!tokenizer_config_path.empty()) {
        std::string cfg_text;
        if (read_file_bytes(tokenizer_config_path, cfg_text, error)) {
            try {
                SimpleJsonParser parser(cfg_text);
                parser.parse_added_tokens_from_config(special_token_to_id_);
            } catch (const std::exception& ex) {
                error = std::string("failed to parse tokenizer_config.json: ") + ex.what();
                return false;
            }
        }
    }

    for (const auto& [tok, id] : special_token_to_id_) {
        token_to_id_[tok] = id;
        sorted_special_tokens_.push_back(tok);
    }
    std::sort(
        sorted_special_tokens_.begin(), sorted_special_tokens_.end(),
        [](const std::string& a, const std::string& b) {
            if (a.size() != b.size()) return a.size() > b.size();
            return a < b;
        });

    std::string merges_text;
    if (!read_file_bytes(merges_path, merges_text, error)) return false;
    std::istringstream merges_stream(merges_text);
    std::string line;
    int32_t rank = 0;
    while (std::getline(merges_stream, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string key;
        key.reserve(line.size());
        key.append(line, 0, sp);
        key.push_back('\x01');
        key.append(line, sp + 1, line.size() - sp - 1);
        bpe_ranks_.emplace(std::move(key), rank++);
    }

    loaded_ = !token_to_id_.empty();
    if (!loaded_) {
        error = "loaded empty vocabulary";
        return false;
    }
    return true;
}

void ByteLevelBPETokenizer::bpe_encode_piece(
    const std::string& byte_mapped_piece, std::vector<int32_t>& out_ids
) const {
    if (byte_mapped_piece.empty()) return;
    if (const auto direct = token_to_id_.find(byte_mapped_piece); direct != token_to_id_.end()) {
        out_ids.push_back(direct->second);
        return;
    }

    // Split byte-mapped UTF-8 string into individual unicode-char strings.
    std::vector<std::string> word;
    const auto cps = decode_utf8(byte_mapped_piece);
    word.reserve(cps.size());
    for (const auto& c : cps) {
        word.emplace_back(byte_mapped_piece, c.byte_start, c.byte_end - c.byte_start);
    }

    while (word.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        std::string best_first;
        std::string best_second;
        bool found = false;

        std::string key;
        for (size_t i = 0; i + 1 < word.size(); ++i) {
            key.clear();
            key.append(word[i]);
            key.push_back('\x01');
            key.append(word[i + 1]);
            const auto it = bpe_ranks_.find(key);
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_first = word[i];
                best_second = word[i + 1];
                found = true;
            }
        }
        if (!found) break;

        std::vector<std::string> next_word;
        next_word.reserve(word.size());
        size_t i = 0;
        while (i < word.size()) {
            if (i + 1 < word.size() && word[i] == best_first && word[i + 1] == best_second) {
                next_word.push_back(word[i] + word[i + 1]);
                i += 2;
            } else {
                next_word.push_back(std::move(word[i]));
                ++i;
            }
        }
        word = std::move(next_word);
    }

    for (const std::string& sym : word) {
        const auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            out_ids.push_back(it->second);
        }
    }
}

void ByteLevelBPETokenizer::encode_non_special(
    const std::string& text, std::vector<int32_t>& out_ids
) const {
    if (text.empty()) return;
    const auto spans = pretokenize_qwen2(text);
    std::string mapped;
    for (const auto& [start, end] : spans) {
        mapped.clear();
        mapped.reserve((end - start) * 2);
        for (size_t p = start; p < end; ++p) {
            const unsigned char b = static_cast<unsigned char>(text[p]);
            mapped.append(byte_to_unicode_[b]);
        }
        bpe_encode_piece(mapped, out_ids);
    }
}

std::vector<int32_t> ByteLevelBPETokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    if (!loaded_ || text.empty()) return ids;

    size_t cursor = 0;
    while (cursor < text.size()) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;

        for (const auto& spec : sorted_special_tokens_) {
            const size_t pos = text.find(spec, cursor);
            if (pos != std::string::npos &&
                (pos < best_pos || (pos == best_pos && spec.size() > best_len))) {
                best_pos = pos;
                best_len = spec.size();
                best_id = special_token_to_id_.at(spec);
                if (best_pos == cursor) break;
            }
        }

        if (best_pos == std::string::npos) {
            encode_non_special(text.substr(cursor), ids);
            break;
        }
        if (best_pos > cursor) {
            encode_non_special(text.substr(cursor, best_pos - cursor), ids);
        }
        ids.push_back(best_id);
        cursor = best_pos + best_len;
    }
    return ids;
}

std::vector<int32_t> ByteLevelBPETokenizer::encode_target_text(const std::string& text) const {
    return encode("<|im_start|>assistant\n" + text + "<|im_end|>\n<|im_start|>assistant\n");
}

std::vector<int32_t> ByteLevelBPETokenizer::encode_ref_text(const std::string& ref_text) const {
    return encode("<|im_start|>assistant\n" + ref_text + "<|im_end|>\n");
}

std::vector<int32_t> ByteLevelBPETokenizer::encode_instruct_text(const std::string& instruct) const {
    return encode("<|im_start|>user\n" + instruct + "<|im_end|>\n");
}

std::vector<int32_t> ByteLevelBPETokenizer::encode_role_prefix() const {
    return encode("<|im_start|>assistant\n");
}

int32_t ByteLevelBPETokenizer::token_to_id(const std::string& token) const {
    const auto it = token_to_id_.find(token);
    return it != token_to_id_.end() ? it->second : -1;
}

} // namespace qwen3_tts
