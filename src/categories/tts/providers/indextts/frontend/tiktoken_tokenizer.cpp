#include "providers/indextts/frontend/tiktoken_tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include "io/fs.h"
#include <fstream>
#include <limits>
#include <regex>
#include <sstream>
#include <unordered_map>

namespace indextts {
namespace {

int base64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

std::string base64_decode(const std::string& in) {
    std::string out;
    int val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        const int d = base64_val(c);
        if (d == -1) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

uint32_t decode_utf8_cp(const std::string& s, size_t pos, size_t& next_pos) {
    const unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80) {
        next_pos = pos + 1;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        next_pos = pos + 2;
        return ((b0 & 0x1F) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3F);
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        next_pos = pos + 3;
        return ((b0 & 0x0F) << 12) |
               ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6) |
               (static_cast<unsigned char>(s[pos + 2]) & 0x3F);
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        next_pos = pos + 4;
        return ((b0 & 0x07) << 18) |
               ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12) |
               ((static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6) |
               (static_cast<unsigned char>(s[pos + 3]) & 0x3F);
    }
    next_pos = pos + 1;
    return b0;
}

bool is_unicode_space(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') return true;
    return cp == 0x00A0 || cp == 0x2000 || cp == 0x2001 || cp == 0x2002 || cp == 0x2003 ||
           cp == 0x3000 || cp == 0xFEFF;
}

bool is_unicode_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    // Fullwidth digits
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;
    return false;
}

bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if (is_unicode_space(cp) || is_unicode_number(cp)) return false;
    // Latin Extended, Greek, Cyrillic, Arabic, Hangul, CJK, Hiragana, Katakana, etc.
    if (cp >= 0x00C0 && cp <= 0x024F) return cp != 0x00D7 && cp != 0x00F7;
    if (cp >= 0x0370 && cp <= 0x1EFF) return true;
    if (cp >= 0x3041 && cp <= 0x309F) return true; // Hiragana
    if (cp >= 0x30A1 && cp <= 0x30FA) return true; // Katakana
    if (cp >= 0x3105 && cp <= 0x312F) return true; // Bopomofo
    if (cp >= 0x3400 && cp <= 0x4DBF) return true; // CJK Ext A
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK Unified
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK Compat Ideographs
    if (cp >= 0xFF21 && cp <= 0xFF3A) return true;
    if (cp >= 0xFF41 && cp <= 0xFF5A) return true;
    if (cp >= 0xFF66 && cp <= 0xFFDC) return true;
    if (cp >= 0x20000 && cp <= 0x2FFFF) return true;
    return false;
}

// GPT-2 / Whisper regex pre-tokenization:
// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
std::vector<std::string> gpt2_pretokenize(const std::string& text) {
    std::vector<std::string> chunks;
    size_t i = 0;
    const size_t n = text.size();

    auto is_ascii_contraction = [&](size_t pos, size_t& len) -> bool {
        if (pos + 1 >= n || text[pos] != '\'') return false;
        const unsigned char c1 = static_cast<unsigned char>(text[pos + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            len = 2;
            return true;
        }
        if (pos + 2 < n) {
            const unsigned char c2 = static_cast<unsigned char>(text[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                len = 3;
                return true;
            }
        }
        return false;
    };

    while (i < n) {
        size_t clen = 0;
        if (is_ascii_contraction(i, clen)) {
            chunks.push_back(text.substr(i, clen));
            i += clen;
            continue;
        }

        size_t next0 = i;
        uint32_t cp0 = decode_utf8_cp(text, i, next0);

        // Check optional leading ASCII space before \p{L}+, \p{N}+, or [^\s\p{L}\p{N}]+
        if (cp0 == ' ' && next0 < n) {
            size_t next1 = next0;
            uint32_t cp1 = decode_utf8_cp(text, next0, next1);
            if (!is_unicode_space(cp1)) {
                size_t j = next0;
                if (is_unicode_letter(cp1)) {
                    while (j < n) {
                        size_t nj = j;
                        uint32_t cp = decode_utf8_cp(text, j, nj);
                        if (!is_unicode_letter(cp)) break;
                        j = nj;
                    }
                    chunks.push_back(text.substr(i, j - i));
                    i = j;
                    continue;
                }
                if (is_unicode_number(cp1)) {
                    while (j < n) {
                        size_t nj = j;
                        uint32_t cp = decode_utf8_cp(text, j, nj);
                        if (!is_unicode_number(cp)) break;
                        j = nj;
                    }
                    chunks.push_back(text.substr(i, j - i));
                    i = j;
                    continue;
                }
                //  ?[^\s\p{L}\p{N}]+
                while (j < n) {
                    size_t nj = j;
                    uint32_t cp = decode_utf8_cp(text, j, nj);
                    if (is_unicode_space(cp) || is_unicode_letter(cp) || is_unicode_number(cp)) break;
                    j = nj;
                }
                chunks.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }

        if (is_unicode_letter(cp0)) {
            size_t j = next0;
            while (j < n) {
                size_t nj = j;
                uint32_t cp = decode_utf8_cp(text, j, nj);
                if (!is_unicode_letter(cp)) break;
                j = nj;
            }
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        if (is_unicode_number(cp0)) {
            size_t j = next0;
            while (j < n) {
                size_t nj = j;
                uint32_t cp = decode_utf8_cp(text, j, nj);
                if (!is_unicode_number(cp)) break;
                j = nj;
            }
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        if (!is_unicode_space(cp0)) {
            size_t j = next0;
            while (j < n) {
                size_t nj = j;
                uint32_t cp = decode_utf8_cp(text, j, nj);
                if (is_unicode_space(cp) || is_unicode_letter(cp) || is_unicode_number(cp)) break;
                j = nj;
            }
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // Whitespace: \s+(?!\S)|\s+
        size_t j = next0;
        size_t last_start = i;
        while (j < n) {
            size_t nj = j;
            uint32_t cp = decode_utf8_cp(text, j, nj);
            if (!is_unicode_space(cp)) break;
            last_start = j;
            j = nj;
        }
        if (j < n && last_start > i) {
            // Leave the last single whitespace char (if it's ' ') to potentially pair with next token.
            chunks.push_back(text.substr(i, last_start - i));
            i = last_start;
        } else {
            chunks.push_back(text.substr(i, j - i));
            i = j;
        }
    }
    return chunks;
}

const std::vector<std::string>& all_languages_order() {
    static const std::vector<std::string> kLangs = {
        "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr",
        "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi",
        "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
        "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk",
        "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk",
        "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
        "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc",
        "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
        "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
        "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su",
        // Extended dialects / tags after index 99
        "yue", "minnan", "wuyu", "dialect", "zh/en", "en/zh", "common",
    };
    return kLangs;
}

bool contains_cjk(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        size_t next = i;
        uint32_t cp = decode_utf8_cp(s, i, next);
        if (cp >= 0x4E00 && cp <= 0x9FFF) return true;
        i = next;
    }
    return false;
}

bool is_all_kana(const std::string& s) {
    if (s.empty()) return false;
    bool hira = true;
    bool kata = true;
    size_t i = 0;
    while (i < s.size()) {
        size_t next = i;
        uint32_t cp = decode_utf8_cp(s, i, next);
        if (!(cp >= 0x3040 && cp <= 0x309F)) hira = false;
        if (!(cp >= 0x30A0 && cp <= 0x30FF)) kata = false;
        i = next;
    }
    return hira || kata;
}

std::string ascii_lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string ascii_upper(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return s;
}

bool is_sentence_punct(uint32_t cp) {
    switch (cp) {
        case ',': case '.': case '!': case '?': case ';': case ':': case '\n':
        case 0xFF0C: // ，
        case 0x3002: // 。
        case 0xFF01: // ！
        case 0xFF1F: // ？
        case 0x3001: // 、
        case 0xFF1B: // ；
        case 0xFF1A: // ：
            return true;
        default:
            return false;
    }
}

// Upstream IndexTTS text normalizer converts full-width / rare punctuation into the
// ASCII/trained punctuation subset of multilingual_zh_ja_yue_char_del.tiktoken.
// Untrained tokens (e.g. '，' 58827, '？' 58831, '！' 58824, '。' 1542, '——' 34525)
// sit at random init in txt_emb.weight (norm ~0.10) and cause hallucinated words;
// bare '!' (tid 0) collides with start_text_token and bare '"' (tid 1) with stop_text_token.
std::string normalize_punctuation_segment(const std::string& s) {
    if (s.empty()) return s;

    struct Rule {
        const char* src;
        const char* dst;
    };
    static constexpr Rule kRules[] = {
        {"\xE2\x80\xA6\xE2\x80\xA6", "\xE2\x80\xA6"}, // …… -> … (tid 1260)
        {"...", "\xE2\x80\xA6"},                      // ... -> …
        {"\xE2\x80\x94\xE2\x80\x94", ","},            // —— -> ,
        {"\xE2\x80\x94", ","},                        // — -> ,
        {"\xE2\x80\x93", ","},                        // – -> ,
        {"\xEF\xBD\x9E", ","},                        // ～ -> ,
        {"~", ","},
        {"\xEF\xBC\x8C", ","},                        // ， -> ,
        {"\xE3\x80\x81", ","},                        // 、 -> ,
        {"\xEF\xBC\x9A", ","},                        // ： -> ,
        {"\xEF\xBC\x9B", ","},                        // ； -> ,
        {":", ","},
        {";", ","},
        {"\xE3\x80\x82", "."},                        // 。 -> .
        {"\xEF\xBC\x9F", "?"},                        // ？ -> ?
        {"\xEF\xBC\x81", " !"},                       // ！ -> " !" (tid 2289, avoids tid 0)
        {"!", " !"},
        {"\xE2\x80\x98", "'"},                        // ‘ -> '
        {"\xE2\x80\x99", "'"},                        // ’ -> '
        {"\xE2\x80\x9C", " "},                        // “ -> space
        {"\xE2\x80\x9D", " "},                        // ” -> space
        {"\"", " "},                                  // " -> space (avoids stop_text_token tid 1)
        {"\xEF\xBC\x88", " "},                        // （ -> space
        {"\xEF\xBC\x89", " "},                        // ） -> space
        {"(", " "},
        {")", " "},
        {"\xE3\x80\x8C", " "},                        // 「
        {"\xE3\x80\x8D", " "},                        // 」
        {"\xE3\x80\x8E", " "},                        // 『
        {"\xE3\x80\x8F", " "},                        // 』
        {"\xE3\x80\x8A", " "},                        // 《
        {"\xE3\x80\x8B", " "},                        // 》
        {"\xE3\x80\x90", " "},                        // 【
        {"\xE3\x80\x91", " "},                        // 】
        {"\xC2\xB7", " "},                            // ·
        {"\xE3\x80\x80", " "},                        // U+3000 ideographic space
        {"\r\n", " "},
        {"\r", " "},
        {"\n", " "},
        {"\t", " "},
    };

    std::string mapped;
    mapped.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size();) {
        bool matched = false;
        for (const auto& r : kRules) {
            const size_t slen = std::strlen(r.src);
            if (i + slen <= s.size() && s.compare(i, slen, r.src) == 0) {
                mapped += r.dst;
                i += slen;
                matched = true;
                break;
            }
        }
        if (!matched) {
            mapped.push_back(s[i]);
            ++i;
        }
    }

    // Collapse repeated spaces, spaces before , . ? …, and redundant commas.
    std::string clean;
    clean.reserve(mapped.size());
    for (size_t i = 0; i < mapped.size();) {
        if (mapped[i] == ' ') {
            if (!clean.empty() && clean.back() == ' ') {
                ++i;
                continue;
            }
            // Drop space if immediately followed by ',', '.', '?', or '…' (keep " !" intact).
            const size_t nxt = i + 1;
            if (nxt < mapped.size() &&
                (mapped[nxt] == ',' || mapped[nxt] == '.' || mapped[nxt] == '?' ||
                 (nxt + 3 <= mapped.size() && mapped.compare(nxt, 3, "\xE2\x80\xA6") == 0))) {
                ++i;
                continue;
            }
            clean.push_back(' ');
            ++i;
            continue;
        }
        if (mapped[i] == ',') {
            if (!clean.empty() && clean.back() == ',') {
                ++i;
                continue;
            }
            clean.push_back(',');
            ++i;
            continue;
        }
        if (mapped[i] == '.' || mapped[i] == '?') {
            if (!clean.empty() && clean.back() == ',') {
                clean.back() = mapped[i];
            } else {
                clean.push_back(mapped[i]);
            }
            ++i;
            continue;
        }
        clean.push_back(mapped[i]);
        ++i;
    }

    // Also drop spaces before " !" -> wait: we MUST keep a single space before '!' so tiktoken
    // encodes " !" (tid 2289) instead of bare '!' (tid 0). Nothing extra needed here.
    return clean;
}

} // namespace

bool TiktokenTokenizer::load_from_path(const std::string& path, std::string& error) {
    loaded_ = false;
    mergeable_ranks_.clear();
    special_tokens_.clear();
    special_list_sorted_.clear();
    id_to_bytes_.clear();

    std::ifstream in(io::utf8_to_path(path));
    if (!in) {
        error = "failed to open tiktoken file: " + path;
        return false;
    }

    int max_rank = -1;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string b64;
        int32_t rank = -1;
        if (!(iss >> b64 >> rank) || rank < 0) continue;
        std::string token_bytes = base64_decode(b64);
        mergeable_ranks_[token_bytes] = rank;
        if (rank > max_rank) max_rank = rank;
    }

    if (mergeable_ranks_.empty()) {
        error = "tiktoken vocab is empty: " + path;
        return false;
    }

    int next_id = max_rank + 1;
    auto add_special = [&](const std::string& tok) {
        special_tokens_[tok] = next_id++;
    };

    // Must match indextts/utils/tokenizer.py::get_encoding(..., num_languages=99)
    add_special("<|endoftext|>");
    add_special("<|startoftranscript|>");
    const auto& langs = all_languages_order();
    for (int i = 0; i < 99; ++i) {
        add_special("<|" + langs[static_cast<size_t>(i)] + "|>");
    }
    for (const char* ev : {"ASR", "AED", "SER", "Speech", "/Speech", "BGM", "/BGM",
                           "Laughter", "/Laughter", "Applause", "/Applause"}) {
        add_special(std::string("<|") + ev + "|>");
    }
    for (const char* em : {"HAPPY", "SAD", "ANGRY", "NEUTRAL"}) {
        add_special(std::string("<|") + em + "|>");
    }
    for (const char* ctl : {"<|translate|>", "<|transcribe|>", "<|startoflm|>",
                            "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>"}) {
        add_special(ctl);
    }
    for (int i = 1; i <= 30; ++i) {
        add_special("<|SPECIAL_TOKEN_" + std::to_string(i) + "|>");
    }
    for (const char* tv : {"TTS/B", "TTS/O", "TTS/Q", "TTS/A", "TTS/CO", "TTS/CL", "TTS/H"}) {
        add_special(std::string("<|") + tv + "|>");
    }
    for (int i = 1; i <= 13; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "<|TTS/SP%02d|>", i);
        add_special(buf);
    }
    for (int i = 0; i <= 1500; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "<|%.2f|>", i * 0.02);
        add_special(buf);
    }

    n_vocab_ = next_id;
    id_to_bytes_.assign(static_cast<size_t>(n_vocab_), {});
    for (const auto& kv : mergeable_ranks_) {
        if (kv.second >= 0 && kv.second < n_vocab_) {
            id_to_bytes_[static_cast<size_t>(kv.second)] = kv.first;
        }
    }
    for (const auto& kv : special_tokens_) {
        if (kv.second >= 0 && kv.second < n_vocab_) {
            id_to_bytes_[static_cast<size_t>(kv.second)] = kv.first;
        }
        special_list_sorted_.push_back(kv.first);
    }
    std::sort(special_list_sorted_.begin(), special_list_sorted_.end(),
              [](const std::string& a, const std::string& b) {
                  return a.size() > b.size();
              });

    loaded_ = true;
    return true;
}

void TiktokenTokenizer::bpe_encode_chunk(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    if (const auto it = mergeable_ranks_.find(piece); it != mergeable_ranks_.end()) {
        out.push_back(it->second);
        return;
    }

    std::vector<std::string> parts;
    parts.reserve(piece.size());
    for (char c : piece) {
        parts.emplace_back(1, c);
    }

    while (parts.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = parts.size();
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            std::string merged = parts[i] + parts[i + 1];
            const auto it = mergeable_ranks_.find(merged);
            if (it != mergeable_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == parts.size()) break;
        parts[best_idx] += parts[best_idx + 1];
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    for (const auto& p : parts) {
        const auto it = mergeable_ranks_.find(p);
        if (it != mergeable_ranks_.end()) {
            out.push_back(it->second);
        }
    }
}

void TiktokenTokenizer::encode_ordinary(const std::string& text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    const auto chunks = gpt2_pretokenize(text);
    for (const auto& c : chunks) {
        bpe_encode_chunk(c, out);
    }
}

std::vector<int32_t> TiktokenTokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;

    size_t pos = 0;
    const size_t n = text.size();
    while (pos < n) {
        // Fast search for next "<|" special token marker
        size_t marker = text.find("<|", pos);
        if (marker == std::string::npos) {
            encode_ordinary(text.substr(pos), out);
            break;
        }
        bool matched = false;
        size_t close = text.find("|>", marker + 2);
        if (close != std::string::npos && (close - marker) <= 30) {
            std::string cand = text.substr(marker, close + 2 - marker);
            const auto it = special_tokens_.find(cand);
            if (it != special_tokens_.end()) {
                if (marker > pos) {
                    encode_ordinary(text.substr(pos, marker - pos), out);
                }
                out.push_back(it->second);
                pos = close + 2;
                matched = true;
            }
        }
        if (!matched) {
            // Advance past this "<|" and encode up to next marker
            size_t next_marker = text.find("<|", marker + 2);
            size_t end_ord = (next_marker == std::string::npos) ? n : next_marker;
            encode_ordinary(text.substr(pos, end_ord - pos), out);
            pos = end_ord;
        }
    }
    return out;
}

std::string TiktokenTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        if (id >= 0 && static_cast<size_t>(id) < id_to_bytes_.size()) {
            out += id_to_bytes_[static_cast<size_t>(id)];
        }
    }
    return out;
}

int TiktokenTokenizer::lang_to_token(const std::string& lang) {
    const std::string low = ascii_lower(lang);
    const auto& langs = all_languages_order();
    for (size_t i = 0; i < langs.size(); ++i) {
        if (langs[i] == low) return static_cast<int>(i);
    }
    if (low == "auto" || low.empty()) return 1; // default "zh" when auto
    // "common" index is 105
    for (size_t i = 0; i < langs.size(); ++i) {
        if (langs[i] == "common") return static_cast<int>(i);
    }
    return 105;
}

std::string TiktokenTokenizer::preprocess_text(const std::string& raw_text, const std::string& lang) {
    const std::string low_lang = ascii_lower(lang);
    std::string text = raw_text;

    if (low_lang == "zh" || low_lang == "zhen" || low_lang == "en" || low_lang == "ja" ||
        low_lang == "yue" || low_lang == "auto" || low_lang.empty()) {
        text = ascii_lower(text);
    } else if (low_lang == "es") {
        text = ascii_upper(text);
    }

    // apply_pronunciation_annotations: <word|PRON>
    static const std::regex kPronRe(R"(<([^|>\n]+)\|([^>\n]+)>)");
    std::string pron_out;
    std::sregex_iterator it(text.begin(), text.end(), kPronRe);
    std::sregex_iterator end;
    size_t last = 0;
    for (; it != end; ++it) {
        pron_out.append(text, last, static_cast<size_t>((*it).position()) - last);
        const std::string word = (*it)[1].str();
        const std::string pron = ascii_upper((*it)[2].str());
        if (is_all_kana(pron)) {
            pron_out += " " + pron + " ";
        } else {
            const char* tag = contains_cjk(word) ? "SPECIAL_TOKEN_2" : "SPECIAL_TOKEN_1";
            pron_out += std::string("<|") + tag + "|>" + pron + "<|" + tag + "|>";
        }
        last = static_cast<size_t>((*it).position() + (*it).length());
    }
    pron_out.append(text, last, text.size() - last);
    text.swap(pron_out);

    // Uppercase <|tag|> markers inside body text (same as infer_v2_5.py line 715),
    // and normalize ordinary text punctuation outside <|tag|> spans.
    static const std::regex kTagRe(R"(<\|([^|]+)\|>)");
    std::string tag_out;
    std::sregex_iterator tit(text.begin(), text.end(), kTagRe);
    last = 0;
    for (; tit != end; ++tit) {
        const size_t pos = static_cast<size_t>((*tit).position());
        if (pos > last) {
            tag_out += normalize_punctuation_segment(text.substr(last, pos - last));
        }
        tag_out += "<|" + ascii_upper((*tit)[1].str()) + "|>";
        last = pos + static_cast<size_t>((*tit).length());
    }
    if (last < text.size()) {
        tag_out += normalize_punctuation_segment(text.substr(last));
    }
    return tag_out;
}

std::vector<std::string> TiktokenTokenizer::split_text_by_tokens(
    const std::string& preprocessed_text,
    int max_tokens,
    const std::string& lang_prefix,
    int pos_capacity
) const {
    const int prefix_len = static_cast<int>(encode(lang_prefix).size());
    const int budget = std::max(1, std::min(max_tokens, pos_capacity - 2) - prefix_len);
    if (static_cast<int>(encode(preprocessed_text).size()) <= budget) {
        return {preprocessed_text};
    }

    // Split by sentence/clause punctuation keeping delimiter attached
    std::vector<std::string> parts;
    size_t start = 0;
    for (size_t i = 0; i < preprocessed_text.size();) {
        size_t next = i;
        uint32_t cp = decode_utf8_cp(preprocessed_text, i, next);
        i = next;
        if (is_sentence_punct(cp)) {
            parts.push_back(preprocessed_text.substr(start, i - start));
            start = i;
        }
    }
    if (start < preprocessed_text.size()) {
        parts.push_back(preprocessed_text.substr(start));
    }

    std::vector<std::string> chunks;
    for (const auto& part : parts) {
        if (part.empty()) continue;
        if (static_cast<int>(encode(part).size()) <= budget) {
            chunks.push_back(part);
            continue;
        }
        std::string cur;
        for (size_t i = 0; i < part.size();) {
            size_t next = i;
            decode_utf8_cp(part, i, next);
            std::string ch = part.substr(i, next - i);
            if (!cur.empty() && static_cast<int>(encode(cur + ch).size()) > budget) {
                chunks.push_back(cur);
                cur = ch;
            } else {
                cur += ch;
            }
            i = next;
        }
        if (!cur.empty()) chunks.push_back(cur);
    }

    std::vector<std::string> segments;
    std::string cur;
    for (const auto& ch : chunks) {
        if (!cur.empty() && static_cast<int>(encode(cur + ch).size()) > budget) {
            segments.push_back(cur);
            cur = ch;
        } else {
            cur += ch;
        }
    }
    if (!cur.empty()) segments.push_back(cur);
    if (segments.empty()) segments.push_back(preprocessed_text);
    return segments;
}

} // namespace indextts
