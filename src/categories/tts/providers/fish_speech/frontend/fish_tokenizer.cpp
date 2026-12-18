#include "providers/fish_speech/frontend/fish_tokenizer.h"
#include "io/fs.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace fish_speech {
namespace {

#include "../../../../domains/text/tokenizers/unicode_tables.inc"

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
    std::ifstream in(io::utf8_to_path(path), std::ios::binary);
    if (!in) {
        error = "failed to open file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

class TokenizerJsonParser {
public:
    explicit TokenizerJsonParser(const std::string& input) : s_(input) {}

    void parse(
        std::unordered_map<std::string, int32_t>& vocab,
        std::unordered_map<std::string, int32_t>& added,
        std::unordered_map<std::string, int32_t>& bpe_ranks
    ) {
        pos_ = 0;
        skip_bom_and_ws();
        expect('{');
        if (consume('}')) return;
        do {
            const std::string key = parse_string();
            expect(':');
            if (key == "added_tokens") {
                parse_added_tokens(added);
            } else if (key == "model") {
                parse_model(vocab, bpe_ranks);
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
        throw std::runtime_error(std::string("tokenizer.json parse error at byte ") + std::to_string(pos_) + ": " + msg);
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

    void parse_added_tokens(std::unordered_map<std::string, int32_t>& added) {
        expect('[');
        if (consume(']')) return;
        do {
            expect('{');
            int32_t id = -1;
            std::string content;
            if (!consume('}')) {
                do {
                    const std::string k = parse_string();
                    expect(':');
                    if (k == "id") {
                        id = static_cast<int32_t>(parse_int());
                    } else if (k == "content") {
                        content = parse_string();
                    } else {
                        skip_value();
                    }
                } while (consume(','));
                expect('}');
            }
            if (id >= 0 && !content.empty()) {
                added[content] = id;
            }
        } while (consume(','));
        expect(']');
    }

    void parse_model(
        std::unordered_map<std::string, int32_t>& vocab,
        std::unordered_map<std::string, int32_t>& bpe_ranks
    ) {
        expect('{');
        if (consume('}')) return;
        do {
            const std::string k = parse_string();
            expect(':');
            if (k == "vocab") {
                expect('{');
                if (!consume('}')) {
                    do {
                        std::string tok = parse_string();
                        expect(':');
                        const int32_t id = static_cast<int32_t>(parse_int());
                        vocab.emplace(std::move(tok), id);
                    } while (consume(','));
                    expect('}');
                }
            } else if (k == "merges") {
                expect('[');
                int32_t rank = 0;
                if (!consume(']')) {
                    do {
                        skip_ws();
                        if (pos_ < s_.size() && s_[pos_] == '[') {
                            ++pos_;
                            std::string a = parse_string();
                            expect(',');
                            std::string b = parse_string();
                            expect(']');
                            std::string key;
                            key.reserve(a.size() + 1 + b.size());
                            key.append(a);
                            key.push_back('\x01');
                            key.append(b);
                            bpe_ranks.emplace(std::move(key), rank++);
                        } else {
                            std::string m = parse_string();
                            const size_t sp = m.find(' ');
                            if (sp != std::string::npos) {
                                std::string key;
                                key.reserve(m.size());
                                key.append(m, 0, sp);
                                key.push_back('\x01');
                                key.append(m, sp + 1, m.size() - sp - 1);
                                bpe_ranks.emplace(std::move(key), rank++);
                            }
                        }
                    } while (consume(','));
                    expect(']');
                }
            } else {
                skip_value();
            }
        } while (consume(','));
        expect('}');
    }
};

inline bool ascii_ieq(uint32_t cp, char ch) {
    if (cp > 0x7Fu) return false;
    return std::tolower(static_cast<unsigned char>(cp)) == std::tolower(static_cast<unsigned char>(ch));
}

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

std::vector<std::pair<size_t, size_t>> pretokenize_qwen2(const std::string& text) {
    std::vector<std::pair<size_t, size_t>> spans;
    const auto cps = decode_utf8(text);
    const size_t n = cps.size();
    size_t i = 0;

    while (i < n) {
        if (const size_t clen = match_contraction(cps, i); clen > 0) {
            spans.emplace_back(cps[i].byte_start, cps[i + clen - 1].byte_end);
            i += clen;
            continue;
        }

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

        if (is_unicode_number(cps[i].cp)) {
            spans.emplace_back(cps[i].byte_start, cps[i].byte_end);
            ++i;
            continue;
        }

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

        if (is_unicode_space(cps[i].cp)) {
            size_t j = i;
            size_t last_nl_end = 0;
            while (j < n && is_unicode_space(cps[j].cp)) {
                if (is_newline(cps[j].cp)) last_nl_end = j + 1;
                ++j;
            }
            if (last_nl_end > i) {
                spans.emplace_back(cps[i].byte_start, cps[last_nl_end - 1].byte_end);
                i = last_nl_end;
                continue;
            }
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
            spans.emplace_back(cps[i].byte_start, cps[j - 1].byte_end);
            i = j;
            continue;
        }

        spans.emplace_back(cps[i].byte_start, cps[i].byte_end);
        ++i;
    }
    return spans;
}

} // namespace

void FishTokenizer::init_byte_to_unicode() {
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

bool FishTokenizer::load_from_path(const std::string& path, std::string& error) {
    loaded_ = false;
    token_to_id_.clear();
    added_token_to_id_.clear();
    added_by_first_char_.clear();
    bpe_ranks_.clear();

    std::filesystem::path p = io::utf8_to_path(path);
    if (std::filesystem::is_directory(p)) {
        p /= "tokenizer.json";
    }

    init_byte_to_unicode();

    std::string body;
    if (!read_file_bytes(io::path_to_utf8(p), body, error)) return false;

    try {
        TokenizerJsonParser parser(body);
        parser.parse(token_to_id_, added_token_to_id_, bpe_ranks_);
    } catch (const std::exception& ex) {
        error = ex.what();
        return false;
    }

    std::vector<int32_t> sem_ids;
    for (const auto& [tok, id] : added_token_to_id_) {
        token_to_id_[tok] = id;
        if (!tok.empty()) {
            added_by_first_char_[tok[0]].push_back(tok);
        }
        if (tok.rfind("<|semantic:", 0) == 0 && tok.size() > 13 && tok.compare(tok.size() - 2, 2, "|>") == 0) {
            sem_ids.push_back(id);
        }
    }
    for (auto& [ch, bucket] : added_by_first_char_) {
        std::sort(bucket.begin(), bucket.end(), [](const std::string& a, const std::string& b) {
            if (a.size() != b.size()) return a.size() > b.size();
            return a < b;
        });
    }

    if (const auto it = token_to_id_.find("<|endoftext|>"); it != token_to_id_.end()) endo_of_text_id_ = it->second;
    if (const auto it = token_to_id_.find("<|pad|>"); it != token_to_id_.end()) pad_id_ = it->second;
    if (const auto it = token_to_id_.find("<|im_start|>"); it != token_to_id_.end()) im_start_id_ = it->second;
    if (const auto it = token_to_id_.find("<|im_end|>"); it != token_to_id_.end()) im_end_id_ = it->second;
    if (!sem_ids.empty()) {
        semantic_begin_id_ = *std::min_element(sem_ids.begin(), sem_ids.end());
        semantic_end_id_ = *std::max_element(sem_ids.begin(), sem_ids.end());
    }

    loaded_ = !token_to_id_.empty();
    if (!loaded_) {
        error = "loaded empty Fish Speech tokenizer vocabulary";
        return false;
    }
    return true;
}

void FishTokenizer::bpe_encode_piece(
    const std::string& byte_mapped_piece, std::vector<int32_t>& out_ids
) const {
    if (byte_mapped_piece.empty()) return;
    if (const auto direct = token_to_id_.find(byte_mapped_piece); direct != token_to_id_.end()) {
        out_ids.push_back(direct->second);
        return;
    }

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
        std::string key;
        for (size_t i = 0; i + 1 < word.size(); ++i) {
            key.clear();
            key.reserve(word[i].size() + 1 + word[i + 1].size());
            key.append(word[i]);
            key.push_back('\x01');
            key.append(word[i + 1]);
            const auto it = bpe_ranks_.find(key);
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_first = word[i];
                best_second = word[i + 1];
            }
        }
        if (best_rank == std::numeric_limits<int32_t>::max()) break;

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

    for (const std::string& tok : word) {
        if (const auto it = token_to_id_.find(tok); it != token_to_id_.end()) {
            out_ids.push_back(it->second);
        }
    }
}

void FishTokenizer::encode_non_special(const std::string& text, std::vector<int32_t>& out_ids) const {
    if (text.empty()) return;
    const auto spans = pretokenize_qwen2(text);
    for (const auto& [b_start, b_end] : spans) {
        std::string mapped;
        mapped.reserve((b_end - b_start) * 2);
        for (size_t i = b_start; i < b_end; ++i) {
            mapped.append(byte_to_unicode_[static_cast<unsigned char>(text[i])]);
        }
        bpe_encode_piece(mapped, out_ids);
    }
}

std::vector<int32_t> FishTokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    if (!loaded_ || text.empty()) return ids;

    size_t cursor = 0;
    while (cursor < text.size()) {
        size_t best_pos = text.size();
        const std::string* best_tok = nullptr;

        for (size_t p = cursor; p < text.size(); ++p) {
            const auto bucket_it = added_by_first_char_.find(text[p]);
            if (bucket_it == added_by_first_char_.end()) continue;
            for (const std::string& tok : bucket_it->second) {
                if (p + tok.size() <= text.size() && text.compare(p, tok.size(), tok) == 0) {
                    best_pos = p;
                    best_tok = &tok;
                    break;
                }
            }
            if (best_tok) break;
        }

        if (best_pos > cursor) {
            encode_non_special(text.substr(cursor, best_pos - cursor), ids);
        }
        if (best_tok) {
            ids.push_back(added_token_to_id_.at(*best_tok));
            cursor = best_pos + best_tok->size();
        } else {
            break;
        }
    }
    return ids;
}

int32_t FishTokenizer::token_to_id(const std::string& token) const {
    if (const auto it = token_to_id_.find(token); it != token_to_id_.end()) {
        return it->second;
    }
    return -1;
}

} // namespace fish_speech
