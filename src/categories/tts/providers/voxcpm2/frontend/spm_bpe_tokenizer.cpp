#include "spm_bpe_tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include "io/fs.h"
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace voxcpm2 {
namespace {

constexpr const char* kSpSpace = "\xE2\x96\x81"; // U+2581 '▁'

bool is_cjk_basic(uint32_t cp) {
    return cp >= 0x4E00u && cp <= 0x9FFFu;
}

bool is_all_cjk_multichar(const std::string& s) {
    if (s.empty()) return false;
    size_t i = 0;
    size_t count = 0;
    while (i < s.size()) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        if (b0 < 0x80u) {
            return false;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
            cp = ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
            i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
            cp = ((b0 & 0x0Fu) << 12) |
                 ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
            i += 3;
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
            cp = ((b0 & 0x07u) << 18) |
                 ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
            i += 4;
        } else {
            return false;
        }
        if (!is_cjk_basic(cp)) return false;
        ++count;
    }
    return count >= 2;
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

std::vector<std::string> split_utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if (b0 < 0x80u) {
            len = 1;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            len = 2;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            len = 3;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            len = 4;
        }
        len = std::min(len, s.size() - i);
        out.emplace_back(s.substr(i, len));
        i += len;
    }
    return out;
}

std::string strip_sp_spaces(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    const size_t sp_len = 3; // strlen(kSpSpace)
    size_t i = 0;
    while (i < s.size()) {
        if (i + sp_len <= s.size() && s.compare(i, sp_len, kSpSpace) == 0) {
            i += sp_len;
        } else {
            out.push_back(s[i]);
            ++i;
        }
    }
    return out;
}

std::string byte_to_hex_token(unsigned char b) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "<0x%02X>", static_cast<unsigned>(b));
    return std::string(buf);
}

bool read_file_bytes(const std::string& path, std::string& out, std::string& error) {
    std::ifstream in(io::utf8_to_path(path), std::ios::binary);
    if (!in) {
        error = "failed to open tokenizer file: " + path;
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
        std::unordered_map<std::string, int32_t>& special_tokens,
        std::unordered_map<std::string, int32_t>& bpe_ranks,
        bool& byte_fallback,
        int32_t& unk_id
    ) {
        pos_ = 0;
        skip_bom_and_ws();
        expect('{');
        if (consume('}')) return;
        do {
            const std::string key = parse_string();
            expect(':');
            if (key == "added_tokens") {
                parse_added_tokens(special_tokens);
            } else if (key == "model") {
                parse_model(vocab, bpe_ranks, byte_fallback, unk_id);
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

    bool parse_bool() {
        skip_ws();
        if (s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            return true;
        }
        if (s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            return false;
        }
        fail("expected boolean");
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

    void parse_added_tokens(std::unordered_map<std::string, int32_t>& special_tokens) {
        expect('[');
        if (consume(']')) return;
        do {
            expect('{');
            int32_t id = -1;
            std::string content;
            bool is_special = false;
            if (!consume('}')) {
                do {
                    const std::string k = parse_string();
                    expect(':');
                    if (k == "id") {
                        id = static_cast<int32_t>(parse_int());
                    } else if (k == "content") {
                        content = parse_string();
                    } else if (k == "special") {
                        is_special = parse_bool();
                    } else {
                        skip_value();
                    }
                } while (consume(','));
                expect('}');
            }
            if (id >= 0 && !content.empty() && is_special) {
                special_tokens[content] = id;
            }
        } while (consume(','));
        expect(']');
    }

    void parse_model(
        std::unordered_map<std::string, int32_t>& vocab,
        std::unordered_map<std::string, int32_t>& bpe_ranks,
        bool& byte_fallback,
        int32_t& unk_id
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
                        if (pos_ < s_.size() && s_[pos_] == '"') {
                            std::string line = parse_string();
                            const size_t sp = line.find(' ');
                            if (sp != std::string::npos) {
                                std::string pair_key;
                                pair_key.reserve(line.size() + 1);
                                pair_key.append(line, 0, sp);
                                pair_key.push_back('\0');
                                pair_key.append(line, sp + 1, line.size() - sp - 1);
                                bpe_ranks.emplace(std::move(pair_key), rank++);
                            }
                        } else if (pos_ < s_.size() && s_[pos_] == '[') {
                            expect('[');
                            std::string a = parse_string();
                            expect(',');
                            std::string b = parse_string();
                            expect(']');
                            std::string pair_key;
                            pair_key.reserve(a.size() + 1 + b.size());
                            pair_key.append(a);
                            pair_key.push_back('\0');
                            pair_key.append(b);
                            bpe_ranks.emplace(std::move(pair_key), rank++);
                        } else {
                            skip_value();
                        }
                    } while (consume(','));
                    expect(']');
                }
            } else if (k == "byte_fallback") {
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == 'n') {
                    skip_literal("null");
                } else {
                    byte_fallback = parse_bool();
                }
            } else if (k == "unk_id") {
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == 'n') {
                    skip_literal("null");
                } else {
                    unk_id = static_cast<int32_t>(parse_int());
                }
            } else {
                skip_value();
            }
        } while (consume(','));
        expect('}');
    }
};

} // namespace

bool SpmBpeTokenizer::load_from_path(const std::string& path, std::string& error) {
    loaded_ = false;
    token_to_id_.clear();
    special_token_to_id_.clear();
    sorted_special_tokens_.clear();
    bpe_ranks_.clear();
    multichar_cjk_tokens_.clear();
    byte_fallback_ = true;
    unk_id_ = kUnkId;

    std::filesystem::path p = io::utf8_to_path(path);
    if (std::filesystem::is_directory(p)) {
        p = p / "tokenizer.json";
    }
    if (!std::filesystem::exists(p)) {
        error = "tokenizer.json not found at: " + p.string();
        return false;
    }

    std::string raw;
    if (!read_file_bytes(p.string(), raw, error)) {
        return false;
    }

    try {
        TokenizerJsonParser parser(raw);
        parser.parse(token_to_id_, special_token_to_id_, bpe_ranks_, byte_fallback_, unk_id_);
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }

    if (token_to_id_.empty()) {
        error = "tokenizer.json contains empty vocab";
        return false;
    }

    // Merge special added_tokens into lookup and preserve atomic token list.
    for (const auto& kv : special_token_to_id_) {
        token_to_id_[kv.first] = kv.second;
        sorted_special_tokens_.push_back(kv.first);
    }
    std::sort(
        sorted_special_tokens_.begin(), sorted_special_tokens_.end(),
        [](const std::string& a, const std::string& b) {
            if (a.size() != b.size()) return a.size() > b.size();
            return a < b;
        });

    for (const auto& kv : token_to_id_) {
        if (is_all_cjk_multichar(kv.first)) {
            multichar_cjk_tokens_.insert(kv.first);
        }
    }

    loaded_ = true;
    return true;
}

void SpmBpeTokenizer::bpe_merge_tokens(std::vector<std::string>& pieces) const {
    if (pieces.size() < 2 || bpe_ranks_.empty()) return;
    while (pieces.size() >= 2) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        std::string best_a;
        std::string best_b;
        for (size_t i = 0; i + 1 < pieces.size(); ++i) {
            std::string key;
            key.reserve(pieces[i].size() + 1 + pieces[i + 1].size());
            key.append(pieces[i]);
            key.push_back('\0');
            key.append(pieces[i + 1]);
            const auto it = bpe_ranks_.find(key);
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_a = pieces[i];
                best_b = pieces[i + 1];
            }
        }
        if (best_rank == std::numeric_limits<int32_t>::max()) {
            break;
        }
        std::vector<std::string> next;
        next.reserve(pieces.size());
        size_t i = 0;
        while (i < pieces.size()) {
            if (i + 1 < pieces.size() && pieces[i] == best_a && pieces[i + 1] == best_b) {
                next.push_back(best_a + best_b);
                i += 2;
            } else {
                next.push_back(pieces[i]);
                ++i;
            }
        }
        pieces.swap(next);
    }
}

void SpmBpeTokenizer::encode_non_special_tokens(
    const std::string& text, std::vector<std::string>& out_tokens
) const {
    if (text.empty()) return;

    // HF normalizer: Prepend("▁") + Replace(" ", "▁")
    std::string norm;
    norm.reserve(text.size() + 16);
    norm.append(kSpSpace);
    for (char c : text) {
        if (c == ' ') {
            norm.append(kSpSpace);
        } else {
            norm.push_back(c);
        }
    }

    // Split into UTF-8 codepoints; substitute unknown chars with <0xXX> byte tokens.
    const std::vector<std::string> chars = split_utf8_chars(norm);
    std::vector<std::string> pieces;
    pieces.reserve(chars.size());
    for (const auto& ch : chars) {
        if (token_to_id_.find(ch) != token_to_id_.end()) {
            pieces.push_back(ch);
        } else if (byte_fallback_) {
            for (unsigned char b : ch) {
                pieces.push_back(byte_to_hex_token(b));
            }
        } else {
            pieces.push_back(ch);
        }
    }

    bpe_merge_tokens(pieces);

    // Apply VoxCPM2 mask_multichar_chinese_tokens:
    // clean = tok.replace("▁", ""); if clean in multichar_cjk_tokens: emit list(clean)
    for (const auto& tok : pieces) {
        const std::string clean = strip_sp_spaces(tok);
        if (!clean.empty() && multichar_cjk_tokens_.find(clean) != multichar_cjk_tokens_.end()) {
            const auto cjk_chars = split_utf8_chars(clean);
            out_tokens.insert(out_tokens.end(), cjk_chars.begin(), cjk_chars.end());
        } else {
            out_tokens.push_back(tok);
        }
    }
}

std::vector<std::string> SpmBpeTokenizer::tokenize(const std::string& text) const {
    std::vector<std::string> tokens;
    if (!loaded_ || text.empty()) return tokens;

    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        std::string matched;
        for (const auto& sp : sorted_special_tokens_) {
            if (sp.size() <= text.size() - pos && text.compare(pos, sp.size(), sp) == 0) {
                matched = sp;
                break;
            }
        }
        if (!matched.empty()) {
            if (pos > plain_start) {
                encode_non_special_tokens(text.substr(plain_start, pos - plain_start), tokens);
            }
            tokens.push_back(matched);
            pos += matched.size();
            plain_start = pos;
        } else {
            ++pos;
        }
    }
    if (plain_start < text.size()) {
        encode_non_special_tokens(text.substr(plain_start), tokens);
    }
    return tokens;
}

std::vector<int32_t> SpmBpeTokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    if (!loaded_ || text.empty()) return ids;

    const std::vector<std::string> tokens = tokenize(text);
    ids.reserve(tokens.size());
    for (const auto& tok : tokens) {
        const auto it = token_to_id_.find(tok);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        } else if (byte_fallback_) {
            bool all_mapped = true;
            std::vector<int32_t> byte_ids;
            for (unsigned char b : tok) {
                const auto bit = token_to_id_.find(byte_to_hex_token(b));
                if (bit == token_to_id_.end()) {
                    all_mapped = false;
                    break;
                }
                byte_ids.push_back(bit->second);
            }
            if (all_mapped && !byte_ids.empty()) {
                ids.insert(ids.end(), byte_ids.begin(), byte_ids.end());
            } else {
                ids.push_back(unk_id_);
            }
        } else {
            ids.push_back(unk_id_);
        }
    }
    return ids;
}

int32_t SpmBpeTokenizer::token_to_id(const std::string& token) const {
    const auto it = token_to_id_.find(token);
    return it != token_to_id_.end() ? it->second : -1;
}

} // namespace voxcpm2
