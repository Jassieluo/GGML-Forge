#include "providers/kokoro/frontend/kokoro_g2p.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include "io/fs.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <unordered_set>

namespace kokoro {
namespace {

uint32_t decode_utf8(const std::string& s, size_t& i) {
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80) { ++i; return c0; }
    if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
        const uint32_t cp = ((c0 & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
        i += 2;
        return cp;
    }
    if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
        const uint32_t cp = ((c0 & 0x0F) << 12) |
                            ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                            (static_cast<unsigned char>(s[i + 2]) & 0x3F);
        i += 3;
        return cp;
    }
    if ((c0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
        const uint32_t cp = ((c0 & 0x07) << 18) |
                            ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                            ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                            (static_cast<unsigned char>(s[i + 3]) & 0x3F);
        i += 4;
        return cp;
    }
    ++i;
    return c0;
}

std::vector<std::string> split_utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        const size_t start = i;
        decode_utf8(s, i);
        out.push_back(s.substr(start, i - start));
    }
    return out;
}

bool is_cjk_cp(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) ||
           (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0xF900 && cp <= 0xFAFF);
}

bool contains_cjk(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        if (is_cjk_cp(decode_utf8(s, i))) return true;
    }
    return false;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool is_ascii_punct_kokoro(char c) {
    return c == ';' || c == ':' || c == ',' || c == '.' || c == '!' || c == '?' ||
           c == '"' || c == '(' || c == ')';
}

bool is_sentence_break_cp(uint32_t cp) {
    return cp == '.' || cp == '!' || cp == '?' || cp == 0x2026 ||
           cp == 0x3002 || cp == 0xFF01 || cp == 0xFF1F || cp == ';' || cp == 0xFF1B;
}

// Convert integer string (0..999999999) to English words
std::string int_to_en_words(int64_t n) {
    static const char* kOnes[] = {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
        "eighteen", "nineteen"
    };
    static const char* kTens[] = {
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
    };
    if (n < 0) return "minus " + int_to_en_words(-n);
    if (n < 20) return kOnes[n];
    if (n < 100) {
        std::string s = kTens[n / 10];
        if (n % 10 != 0) s += std::string(" ") + kOnes[n % 10];
        return s;
    }
    if (n < 1000) {
        std::string s = std::string(kOnes[n / 100]) + " hundred";
        if (n % 100 != 0) s += " " + int_to_en_words(n % 100);
        return s;
    }
    if (n < 1000000) {
        std::string s = int_to_en_words(n / 1000) + " thousand";
        if (n % 1000 != 0) s += " " + int_to_en_words(n % 1000);
        return s;
    }
    std::string s = int_to_en_words(n / 1000000) + " million";
    if (n % 1000000 != 0) s += " " + int_to_en_words(n % 1000000);
    return s;
}

// Convert integer string (0..999999999) to Mandarin words
std::string int_to_zh_words(int64_t n) {
    static const char* kDig[] = {"零","一","二","三","四","五","六","七","八","九"};
    if (n == 0) return "零";
    if (n < 0) return "负" + int_to_zh_words(-n);
    if (n < 10) return kDig[n];
    if (n < 20) return std::string("十") + (n % 10 ? kDig[n % 10] : "");
    if (n < 100) {
        return std::string(kDig[n / 10]) + "十" + (n % 10 ? kDig[n % 10] : "");
    }
    if (n < 1000) {
        std::string s = std::string(kDig[n / 100]) + "百";
        const int64_t rem = n % 100;
        if (rem == 0) return s;
        if (rem < 10) return s + "零" + kDig[rem];
        if (rem < 20) return s + "一" + int_to_zh_words(rem);
        return s + int_to_zh_words(rem);
    }
    if (n < 10000) {
        std::string s = std::string(kDig[n / 1000]) + "千";
        const int64_t rem = n % 1000;
        if (rem == 0) return s;
        if (rem < 100) return s + "零" + int_to_zh_words(rem);
        return s + int_to_zh_words(rem);
    }
    if (n < 100000000) {
        std::string s = int_to_zh_words(n / 10000) + "万";
        const int64_t rem = n % 10000;
        if (rem == 0) return s;
        if (rem < 1000) return s + "零" + int_to_zh_words(rem);
        return s + int_to_zh_words(rem);
    }
    std::string s = int_to_zh_words(n / 100000000) + "亿";
    const int64_t rem = n % 100000000;
    if (rem == 0) return s;
    if (rem < 10000000) return s + "零" + int_to_zh_words(rem);
    return s + int_to_zh_words(rem);
}

std::string normalize_zh_numbers(const std::string& input) {
    static const char* kDig[] = {"零","一","二","三","四","五","六","七","八","九"};
    std::string out;
    out.reserve(input.size() * 2);
    for (size_t i = 0; i < input.size();) {
        const unsigned char c = static_cast<unsigned char>(input[i]);
        if (std::isdigit(c)) {
            size_t j = i;
            while (j < input.size() && std::isdigit(static_cast<unsigned char>(input[j]))) ++j;
            const std::string int_part = input.substr(i, j - i);
            std::string frac_part;
            bool is_pct = false;
            if (j + 1 < input.size() && input[j] == '.' && std::isdigit(static_cast<unsigned char>(input[j + 1]))) {
                size_t k = j + 1;
                while (k < input.size() && std::isdigit(static_cast<unsigned char>(input[k]))) ++k;
                frac_part = input.substr(j + 1, k - (j + 1));
                j = k;
            }
            if (j < input.size() && input[j] == '%') {
                is_pct = true;
                ++j;
            }
            std::string spoken;
            if (int_part.size() <= 9 && !(int_part.size() > 1 && int_part[0] == '0')) {
                spoken = int_to_zh_words(std::stoll(int_part));
            } else {
                for (char d : int_part) spoken += kDig[d - '0'];
            }
            if (!frac_part.empty()) {
                spoken += "点";
                for (char d : frac_part) spoken += kDig[d - '0'];
            }
            if (is_pct) spoken = "百分之" + spoken;
            out += spoken;
            i = j;
        } else {
            out.push_back(input[i++]);
        }
    }
    return out;
}

std::string map_zh_punctuation(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        const uint32_t cp = decode_utf8(text, i);
        switch (cp) {
            case 0x3001: case 0xFF0C: out += ", "; break;  // 、 ，
            case 0x3002: case 0xFF0E: out += ". "; break;  // 。 ．
            case 0xFF01: out += "! "; break;               // ！
            case 0xFF1A: out += ": "; break;               // ：
            case 0xFF1B: out += "; "; break;               // ；
            case 0xFF1F: out += "? "; break;               // ？
            case 0x00AB: case 0x300A: case 0x300C: case 0x3010: out += " \xE2\x80\x9C"; break; // “
            case 0x00BB: case 0x300B: case 0x300D: case 0x3011: out += "\xE2\x80\x9D "; break; // ”
            case 0xFF08: out += " ("; break;
            case 0xFF09: out += ") "; break;
            case 0x2026: out += "\xE2\x80\xA6"; break;     // …
            case 0x2014: out += "\xE2\x80\x94"; break;     // —
            default: {
                if (cp < 0x80) {
                    out.push_back(static_cast<char>(cp));
                } else if (cp < 0x800) {
                    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                } else if (cp < 0x10000) {
                    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                } else {
                    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                }
                break;
            }
        }
    }
    return trim_ws(out);
}

std::string strip_tone(const std::string& py, int& out_tone) {
    out_tone = 5;
    if (py.empty()) return py;
    if (std::isdigit(static_cast<unsigned char>(py.back()))) {
        out_tone = py.back() - '0';
        if (out_tone <= 0 || out_tone > 5) out_tone = 5;
        return py.substr(0, py.size() - 1);
    }
    return py;
}

std::string with_tone(const std::string& base, int tone) {
    return base + std::to_string(std::clamp(tone, 1, 5));
}

void split_pinyin_syllable(const std::string& py_with_tone, std::string& out_init, std::string& out_final_tone) {
    int tone = 5;
    std::string raw = strip_tone(to_lower_ascii(trim_ws(py_with_tone)), tone);
    if (raw.empty()) { out_init.clear(); out_final_tone.clear(); return; }

    // Replace u: / ü with v
    for (size_t pos = 0; (pos = raw.find("u:", pos)) != std::string::npos;) raw.replace(pos, 2, "v");
    for (size_t pos = 0; (pos = raw.find("\xC3\xBC", pos)) != std::string::npos;) raw.replace(pos, 2, "v");

    static const char* kTwoCharInits[] = {"zh", "ch", "sh"};
    std::string init;
    std::string fin = raw;
    for (const char* ti : kTwoCharInits) {
        if (raw.rfind(ti, 0) == 0) {
            init = ti;
            fin = raw.substr(2);
            break;
        }
    }
    if (init.empty() && raw.size() >= 1) {
        static const std::string kSingleInits = "bpmfdtnlgkhjqxrzcs";
        if (kSingleInits.find(raw[0]) != std::string::npos) {
            init = raw.substr(0, 1);
            fin = raw.substr(1);
        }
    }

    // Handle zero-initial y/w conventions matching Style.INITIALS / Style.FINALS_TONE3 (loose=False) in pypinyin
    if (init.empty()) {
        if (fin == "yi") fin = "i";
        else if (fin == "wu") fin = "u";
        else if (fin == "yu") fin = "v";
        else if (fin == "yue") fin = "ve";
        else if (fin == "yuan") fin = "van";
        else if (fin == "yun") fin = "vn";
        else if (fin == "yin") fin = "in";
        else if (fin == "ying") fin = "ing";
        else if (fin == "yong") fin = "iong";
        else if (fin == "you") fin = "iou";
        else if (fin == "ye") fin = "ie";
        else if (fin.rfind("y", 0) == 0 && fin.size() > 1) fin = "i" + fin.substr(1);
        else if (fin == "wo") fin = "uo";
        else if (fin == "wei") fin = "uei";
        else if (fin == "wen") fin = "uen";
        else if (fin == "weng") fin = "ueng";
        else if (fin.rfind("w", 0) == 0 && fin.size() > 1) fin = "u" + fin.substr(1);
    }

    // Standard pypinyin canonical finals matching ZH_MAP
    if (fin == "ui") fin = "uei";
    else if (fin == "iu") fin = "iou";
    else if (fin == "un" && init != "j" && init != "q" && init != "x" && !init.empty()) fin = "uen";

    if (init == "j" || init == "q" || init == "x") {
        if (fin == "u") fin = "v";
        else if (fin == "ue") fin = "ve";
        else if (fin == "uan") fin = "van";
        else if (fin == "un" || fin == "uen") fin = "vn";
    }
    if (fin == "n" || fin == "ng" || fin == "m") {
        // Standalone syllabic nasal like 嗯 -> ZHFrontend forces "n2" / en2
        if (init.empty()) fin = "en";
    }
    if (fin == "i") {
        if (init == "z" || init == "c" || init == "s") fin = "ii";
        else if (init == "zh" || init == "ch" || init == "sh" || init == "r") fin = "iii";
    }
    if (fin == "o" && (init == "b" || init == "p" || init == "m" || init == "f")) {
        // pypinyin Style.FINALS_TONE3 keeps 'o' (uo is after other initials); ZH_MAP maps both "o"->"ㄛ" and "uo"->"我"
    }

    out_init = std::move(init);
    out_final_tone = fin + std::to_string(tone);
}

const std::unordered_map<std::string, std::string>& get_zh_map() {
    static const std::unordered_map<std::string, std::string> kMap = {
        {"b","\xE3\x84\x85"},{"p","\xE3\x84\x86"},{"m","\xE3\x84\x87"},{"f","\xE3\x84\x88"},
        {"d","\xE3\x84\x89"},{"t","\xE3\x84\x8A"},{"n","\xE3\x84\x8B"},{"l","\xE3\x84\x8C"},
        {"g","\xE3\x84\x8D"},{"k","\xE3\x84\x8E"},{"h","\xE3\x84\x8F"},{"j","\xE3\x84\x90"},
        {"q","\xE3\x84\x91"},{"x","\xE3\x84\x92"},{"zh","\xE3\x84\x93"},{"ch","\xE3\x84\x94"},
        {"sh","\xE3\x84\x95"},{"r","\xE3\x84\x96"},{"z","\xE3\x84\x97"},{"c","\xE3\x84\x98"},
        {"s","\xE3\x84\x99"},
        {"a","\xE3\x84\x9A"},{"o","\xE3\x84\x9B"},{"e","\xE3\x84\x9C"},{"ie","\xE3\x84\x9D"},
        {"ai","\xE3\x84\x9E"},{"ei","\xE3\x84\x9F"},{"ao","\xE3\x84\xA0"},{"ou","\xE3\x84\xA1"},
        {"an","\xE3\x84\xA2"},{"en","\xE3\x84\xA3"},{"ang","\xE3\x84\xA4"},{"eng","\xE3\x84\xA5"},
        {"er","\xE3\x84\xA6"},{"i","\xE3\x84\xA7"},{"u","\xE3\x84\xA8"},{"v","\xE3\x84\xA9"},
        {"ii","\xE3\x84\xAD"},{"iii","\xE5\x8D\x81"},{"ve","\xE6\x9C\x88"},{"ia","\xE5\x8E\x8B"},
        {"ian","\xE8\xA8\x80"},{"iang","\xE9\x98\xB3"},{"iao","\xE8\xA6\x81"},{"in","\xE9\x98\xB4"},
        {"ing","\xE5\xBA\x94"},{"iong","\xE7\x94\xA8"},{"iou","\xE5\x8F\x88"},{"ong","\xE4\xB8\xAD"},
        {"ua","\xE7\xA9\xB5"},{"uai","\xE5\xA4\x96"},{"uan","\xE4\xB8\x87"},{"uang","\xE7\x8E\x8B"},
        {"uei","\xE4\xB8\xBA"},{"uen","\xE6\x96\x87"},{"ueng","\xE7\x93\xAE"},{"uo","\xE6\x88\x91"},
        {"van","\xE5\x85\x83"},{"vn","\xE4\xBA\x91"},
        {"1","1"},{"2","2"},{"3","3"},{"4","4"},{"5","5"},{"R","R"},
    };
    return kMap;
}

std::string fallback_en_oov(const std::string& raw_word, bool british) {
    static const char* kLetters[26] = {
        "ˈA","bˈi","sˈi","dˈi","ˈi","ˈɛf","ʤˈi","ˈAʧ","ˈI","ʤˈA",
        "kˈA","ˈɛl","ˈɛm","ˈɛn","ˈO","pˈi","kjˈu","ˈɑɹ","ˈɛs","tˈi",
        "jˈu","vˈi","dˈʌbəljˌu","ˈɛks","wˈI","zˈi"
    };
    std::string alpha;
    bool all_upper = !raw_word.empty();
    for (char ch : raw_word) {
        if (std::isalpha(static_cast<unsigned char>(ch))) {
            if (!std::isupper(static_cast<unsigned char>(ch))) all_upper = false;
            alpha.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
    }
    if (alpha.empty()) return "";
    // Spell out short all-caps acronyms (except common pronounceable words)
    if (all_upper && alpha.size() >= 2 && alpha.size() <= 5 &&
        alpha != "CPU" && alpha != "GPU" && alpha != "GGML" ? true : false) {
        // Spell CPU/GPU too; leave normal English words below
    }
    if (all_upper && alpha.size() >= 2 && alpha.size() <= 5 &&
        alpha != "NASA" && alpha != "NATO" && alpha != "TEST") {
        std::string out;
        for (char c : alpha) {
            out += kLetters[c - 'a'];
        }
        return out;
    }

    // Simple deterministic English grapheme-to-IPA rules
    std::string out;
    const size_t n = alpha.size();
    for (size_t i = 0; i < n;) {
        auto has = [&](const char* pat) {
            const size_t plen = std::strlen(pat);
            return i + plen <= n && alpha.compare(i, plen, pat) == 0;
        };
        if (has("tion")) { out += "ʃən"; i += 4; }
        else if (has("sion")) { out += "ʒən"; i += 4; }
        else if (has("ch")) { out += "ʧ"; i += 2; }
        else if (has("sh")) { out += "ʃ"; i += 2; }
        else if (has("th")) { out += "θ"; i += 2; }
        else if (has("ph")) { out += "f"; i += 2; }
        else if (has("qu")) { out += "kw"; i += 2; }
        else if (has("ng")) { out += "ŋ"; i += 2; }
        else if (has("ck")) { out += "k"; i += 2; }
        else if (has("ee") || has("ea")) { out += "i"; i += 2; }
        else if (has("oo")) { out += "u"; i += 2; }
        else if (has("ou") || has("ow")) { out += "W"; i += 2; }
        else if (has("ai") || has("ay")) { out += "A"; i += 2; }
        else if (has("oi") || has("oy")) { out += "Y"; i += 2; }
        else if (has("or")) { out += british ? "ɔː" : "ɔɹ"; i += 2; }
        else if (has("er") || has("ir") || has("ur")) { out += british ? "ɜː" : "ɜɹ"; i += 2; }
        else if (has("ar")) { out += british ? "ɑː" : "ɑɹ"; i += 2; }
        else {
            const char c = alpha[i++];
            switch (c) {
                case 'a': out += "æ"; break;
                case 'e': if (i == n && n > 3) {} else out += "ɛ"; break;
                case 'i': out += "ɪ"; break;
                case 'o': out += british ? "ɒ" : "ɑ"; break;
                case 'u': out += "ʌ"; break;
                case 'y': out += (i == n) ? "i" : "j"; break;
                case 'c': out += (i < n && (alpha[i] == 'e' || alpha[i] == 'i' || alpha[i] == 'y')) ? "s" : "k"; break;
                case 'g': out += "ɡ"; break;
                case 'j': out += "ʤ"; break;
                case 'r': out += "ɹ"; break;
                case 'x': out += "ks"; break;
                default: out.push_back(c); break;
            }
        }
    }
    return out;
}

} // namespace

void KokoroG2P::set_vocab(const std::unordered_map<std::string, int32_t>& vocab) {
    vocab_ = vocab;
    has_zh_bopomofo_ = (vocab_.count("\xE3\x84\x85") > 0); // ㄅ
}

bool KokoroG2P::load_resources(const std::string& resource_dir, std::string& error) {
    namespace fs = std::filesystem;
    const fs::path dir = io::utf8_to_path(resource_dir);
    if (!fs::exists(dir)) {
        error = "Kokoro resource directory does not exist: " + resource_dir;
        return false;
    }

    auto load_tsv_map = [&](const char* fname, std::unordered_map<std::string, std::string>& dst) {
        dst.clear();
        const fs::path p = dir / fname;
        if (!fs::is_regular_file(p)) return;
        std::ifstream f(p);
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t tab = line.find('\t');
            if (tab == std::string::npos || tab == 0) continue;
            const std::string key = line.substr(0, tab);
            const std::string val = line.substr(tab + 1);
            if (!val.empty()) dst.emplace(key, val);
        }
    };

    load_tsv_map("en_us_lexicon.tsv", en_us_lex_);
    load_tsv_map("en_gb_lexicon.tsv", en_gb_lex_);
    load_tsv_map("zh_pinyin_single.tsv", zh_single_);

    zh_phrase_.clear();
    zh_max_phrase_cp_ = 1;
    const fs::path ppath = dir / "zh_pinyin_phrase.tsv";
    if (fs::is_regular_file(ppath)) {
        std::ifstream f(ppath);
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t tab = line.find('\t');
            if (tab == std::string::npos || tab == 0) continue;
            const std::string phrase = line.substr(0, tab);
            std::istringstream iss(line.substr(tab + 1));
            std::vector<std::string> pys;
            std::string tok;
            while (iss >> tok) pys.push_back(tok);
            const size_t cp_cnt = split_utf8_chars(phrase).size();
            if (cp_cnt > 1 && pys.size() == cp_cnt) {
                zh_max_phrase_cp_ = std::max(zh_max_phrase_cp_, cp_cnt);
                zh_phrase_.emplace(phrase, std::move(pys));
            }
        }
    }

    resources_loaded_ = !en_us_lex_.empty() || !zh_single_.empty();
    if (!resources_loaded_) {
        error = "No Kokoro lexicons found in: " + resource_dir;
        return false;
    }
    return true;
}

std::string KokoroG2P::normalize_lang(const std::string& lang, const std::string& voice_name) {
    const std::string l = to_lower_ascii(trim_ws(lang));
    if (l == "zh" || l == "z" || l == "cmn" || l == "chinese") return "zh";
    if (l == "en-gb" || l == "b" || l == "gb" || l == "uk") return "en-gb";
    if (l == "en-us" || l == "en" || l == "a" || l == "us" || l == "english") return "en-us";
    if (!voice_name.empty()) {
        const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(voice_name[0])));
        if (c == 'z') return "zh";
        if (c == 'b') return "en-gb";
        if (c == 'a') return "en-us";
    }
    return "auto";
}

std::string KokoroG2P::lookup_en_word(
    const std::string& word, bool british, bool followed_by_vowel
) const {
    if (word.empty()) return "";
    const auto& lex = (british && !en_gb_lex_.empty()) ? en_gb_lex_ : en_us_lex_;
    const std::string low = to_lower_ascii(word);

    // High-frequency contextual words matching misaki/en.py
    if (low == "the") return followed_by_vowel ? "\xC3\xB0i" : "\xC3\xB0\xC9\x99"; // ði / ðə
    if (low == "a" && word == "a") return "\xC9\x90";                               // ɐ

    auto find_exact = [&](const std::string& k) -> std::string {
        auto it = lex.find(k);
        return (it != lex.end()) ? it->second : std::string{};
    };

    if (std::string p = find_exact(word); !p.empty()) return p;
    if (std::string p = find_exact(low); !p.empty()) return p;

    // Regular -s / -es / -'s inflection
    if (low.size() > 3 && low.substr(low.size() - 2) == "'s") {
        std::string base = lookup_en_word(low.substr(0, low.size() - 2), british, false);
        if (!base.empty()) return base + "z";
    }
    if (low.size() > 3 && low.back() == 's') {
        std::string base = find_exact(low.substr(0, low.size() - 1));
        if (!base.empty()) {
            const char last = base.back();
            return base + ((last == 's' || last == 'z') ? "\xC9\xAAz" :
                           (last == 'p' || last == 't' || last == 'k' || last == 'f') ? "s" : "z");
        }
    }
    if (low.size() > 4 && low.substr(low.size() - 3) == "ing") {
        std::string stem = low.substr(0, low.size() - 3);
        std::string base = find_exact(stem);
        if (base.empty()) base = find_exact(stem + "e");
        if (base.empty() && stem.size() >= 2 && stem.back() == stem[stem.size() - 2]) {
            base = find_exact(stem.substr(0, stem.size() - 1));
        }
        if (!base.empty()) return base + "\xC9\xAA\xC5\x8B"; // ɪŋ
    }
    if (low.size() > 3 && low.substr(low.size() - 2) == "ed") {
        std::string stem = low.substr(0, low.size() - 2);
        std::string base = find_exact(stem);
        if (base.empty()) base = find_exact(low.substr(0, low.size() - 1));
        if (base.empty() && stem.size() >= 2 && stem.back() == stem[stem.size() - 2]) {
            base = find_exact(stem.substr(0, stem.size() - 1));
        }
        if (!base.empty()) {
            const char last = base.back();
            return base + ((last == 't' || last == 'd') ? "\xC9\xAA\x64" :
                           (last == 'p' || last == 'k' || last == 'f' || last == 's') ? "t" : "d");
        }
    }

    return fallback_en_oov(word, british);
}

std::string KokoroG2P::phonemize_english(const std::string& raw, bool british) const {
    // Tokenize into words, numbers, and Kokoro punctuation
    struct Tok { bool is_word = false; std::string text; };
    std::vector<Tok> toks;
    for (size_t i = 0; i < raw.size();) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (std::isspace(c)) {
            ++i;
            continue;
        }
        if (std::isdigit(c)) {
            size_t j = i;
            while (j < raw.size() && std::isdigit(static_cast<unsigned char>(raw[j]))) ++j;
            const std::string dstr = raw.substr(i, j - i);
            const std::string words = (dstr.size() <= 9) ? int_to_en_words(std::stoll(dstr)) : dstr;
            std::istringstream iss(words);
            std::string w;
            while (iss >> w) toks.push_back({true, w});
            i = j;
            continue;
        }
        if (std::isalpha(c)) {
            size_t j = i;
            while (j < raw.size() &&
                   (std::isalpha(static_cast<unsigned char>(raw[j])) || raw[j] == '\'')) {
                ++j;
            }
            toks.push_back({true, raw.substr(i, j - i)});
            i = j;
            continue;
        }
        if (is_ascii_punct_kokoro(raw[i])) {
            toks.push_back({false, raw.substr(i, 1)});
            ++i;
            continue;
        }
        // Check UTF-8 smart quotes / em-dash / ellipsis
        const size_t start = i;
        const uint32_t cp = decode_utf8(raw, i);
        if (cp == 0x201C || cp == 0x201D || cp == 0x2014 || cp == 0x2026) {
            toks.push_back({false, raw.substr(start, i - start)});
        }
    }

    std::string out;
    for (size_t ti = 0; ti < toks.size(); ++ti) {
        if (!toks[ti].is_word) {
            const std::string& p = toks[ti].text;
            if ((p == "(" || p == "\xE2\x80\x9C") && !out.empty() && out.back() != ' ') out.push_back(' ');
            out += p;
            if (p != "(" && p != "\xE2\x80\x9C" && p != ")" && p != "\xE2\x80\x9D" && ti + 1 < toks.size()) {
                out.push_back(' ');
            }
            continue;
        }
        bool next_vowel = false;
        if (ti + 1 < toks.size() && toks[ti + 1].is_word && !toks[ti + 1].text.empty()) {
            const char nc = static_cast<char>(std::tolower(static_cast<unsigned char>(toks[ti + 1].text[0])));
            next_vowel = (nc == 'a' || nc == 'e' || nc == 'i' || nc == 'o' || nc == 'u');
        }
        const std::string ps = lookup_en_word(toks[ti].text, british, next_vowel);
        if (!ps.empty()) {
            if (!out.empty() && out.back() != ' ' && out.back() != '(' &&
                !(out.size() >= 3 && out.compare(out.size() - 3, 3, "\xE2\x80\x9C") == 0)) {
                out.push_back(' ');
            }
            out += ps;
        }
    }
    return trim_ws(out);
}

std::string KokoroG2P::pinyin_word_to_kokoro(
    const std::string& word_utf8,
    const std::vector<std::string>& orig_pinyins
) const {
    if (orig_pinyins.empty()) return "";
    const auto chars = split_utf8_chars(word_utf8);
    std::vector<std::string> finals_src = orig_pinyins;

    // Tone sandhi for 不 / 一 / third-tone pairs inside a word
    static const std::unordered_set<std::string> kNotErhua = {
        "虐儿","为儿","护儿","瞒儿","救儿","替儿","有儿","一儿","我儿","俺儿","妻儿",
        "拐儿","聋儿","乞儿","患儿","幼儿","孤儿","婴儿","婴幼儿","女儿","男儿","花儿","少儿"
    };
    const int n = static_cast<int>(chars.size());
    for (int idx = 0; idx < n; ++idx) {
        int t = 5;
        std::string base = strip_tone(finals_src[idx], t);
        if (chars[idx] == "\xE4\xB8\x8D" && idx + 1 < n) { // 不
            int nt = 5;
            strip_tone(finals_src[idx + 1], nt);
            if (nt == 4) finals_src[idx] = "bu2";
        } else if (chars[idx] == "\xE4\xB8\x80" && idx + 1 < n && idx == 0) { // 一
            int nt = 5;
            strip_tone(finals_src[idx + 1], nt);
            if (nt == 4) finals_src[idx] = "yi2";
            else if (nt == 1 || nt == 2 || nt == 3) finals_src[idx] = "yi4";
        } else if (t == 3 && idx + 1 < n) {
            int nt = 5;
            strip_tone(finals_src[idx + 1], nt);
            if (nt == 3) finals_src[idx] = with_tone(base, 2);
        }
    }

    // Erhua merging on trailing 儿
    std::vector<std::string> merged = finals_src;
    bool has_erhua = false;
    if (n >= 2 && chars.back() == "\xE5\x84\xBF" && !kNotErhua.count(word_utf8)) {
        int lt = 5;
        const std::string lbase = strip_tone(merged.back(), lt);
        if (lbase == "er" && (lt == 2 || lt == 5)) {
            merged.pop_back();
            has_erhua = true;
        }
    }

    const auto& zmap = get_zh_map();
    std::string out;
    for (size_t i = 0; i < merged.size(); ++i) {
        std::string init, fin_t;
        split_pinyin_syllable(merged[i], init, fin_t);
        if (fin_t.empty()) continue;
        const char tone_ch = fin_t.back();
        const std::string fin = fin_t.substr(0, fin_t.size() - 1);

        if (!init.empty()) {
            auto it = zmap.find(init);
            if (it != zmap.end()) out += it->second;
        }
        if (!fin.empty()) {
            auto it = zmap.find(fin);
            if (it != zmap.end()) out += it->second;
        }
        if (has_erhua && i + 1 == merged.size()) {
            out.push_back('R');
        }
        out.push_back(tone_ch);
    }
    return out;
}

std::string KokoroG2P::phonemize_chinese(const std::string& raw, bool british_en) const {
    const std::string norm = map_zh_punctuation(normalize_zh_numbers(raw));
    if (norm.empty()) return "";

    std::string result;
    // Split into English segments vs non-English (Chinese + punctuation) segments, matching misaki/zh.py
    for (size_t pos = 0; pos < norm.size();) {
        const unsigned char c0 = static_cast<unsigned char>(norm[pos]);
        if (std::isalpha(c0)) {
            size_t end = pos;
            while (end < norm.size()) {
                const unsigned char ch = static_cast<unsigned char>(norm[end]);
                if (std::isalpha(ch) || ch == '\'' || ch == '-' || ch == ' ') ++end;
                else break;
            }
            const std::string en_seg = trim_ws(norm.substr(pos, end - pos));
            if (!en_seg.empty()) {
                const std::string ep = phonemize_english(en_seg, british_en);
                if (!ep.empty()) {
                    if (!result.empty() && result.back() != ' ') result.push_back(' ');
                    result += ep;
                }
            }
            pos = end;
            continue;
        }

        // Collect non-ASCII-alpha run
        size_t end = pos;
        while (end < norm.size() && !std::isalpha(static_cast<unsigned char>(norm[end]))) {
            ++end;
        }
        const std::string sub = norm.substr(pos, end - pos);
        const auto cps = split_utf8_chars(sub);

        std::string zh_out;
        bool prev_was_zh_word = false;
        for (size_t ci = 0; ci < cps.size();) {
            const std::string& ch = cps[ci];
            size_t tmp_i = 0;
            const uint32_t cp = decode_utf8(ch, tmp_i);
            if (is_cjk_cp(cp)) {
                std::string matched_word;
                std::vector<std::string> matched_pys;
                const size_t max_len = std::min(zh_max_phrase_cp_, cps.size() - ci);
                for (size_t len = max_len; len >= 2; --len) {
                    std::string cand;
                    bool all_cjk = true;
                    for (size_t k = 0; k < len; ++k) {
                        size_t ti = 0;
                        if (!is_cjk_cp(decode_utf8(cps[ci + k], ti))) { all_cjk = false; break; }
                        cand += cps[ci + k];
                    }
                    if (!all_cjk) continue;
                    auto pit = zh_phrase_.find(cand);
                    if (pit != zh_phrase_.end()) {
                        matched_word = std::move(cand);
                        matched_pys = pit->second;
                        break;
                    }
                }
                if (matched_word.empty()) {
                    matched_word = ch;
                    auto sit = zh_single_.find(ch);
                    if (sit != zh_single_.end()) {
                        matched_pys.push_back(sit->second);
                    }
                    ci += 1;
                } else {
                    ci += split_utf8_chars(matched_word).size();
                }

                // Append trailing '儿' to phrase/word for erhua sandhi if not already included
                if (ci < cps.size() && cps[ci] == "\xE5\x84\xBF") {
                    auto er_it = zh_single_.find(cps[ci]);
                    matched_word += cps[ci];
                    matched_pys.push_back(er_it != zh_single_.end() ? er_it->second : "er2");
                    ci += 1;
                }

                const std::string word_ph = pinyin_word_to_kokoro(matched_word, matched_pys);
                if (!word_ph.empty()) {
                    if (prev_was_zh_word) zh_out.push_back('/');
                    zh_out += word_ph;
                    prev_was_zh_word = true;
                }
            } else if (ch.size() == 1 && std::isspace(static_cast<unsigned char>(ch[0]))) {
                if (!zh_out.empty() && zh_out.back() != ' ' && !prev_was_zh_word) {
                    // keep single space after punct
                } else if (prev_was_zh_word) {
                    zh_out.push_back(' ');
                    prev_was_zh_word = false;
                }
                ++ci;
            } else {
                if (vocab_.count(ch)) {
                    zh_out += ch;
                }
                prev_was_zh_word = false;
                ++ci;
            }
        }

        zh_out = trim_ws(zh_out);
        if (!zh_out.empty()) {
            if (!result.empty() && result.back() != ' ' && !is_ascii_punct_kokoro(zh_out[0])) {
                result.push_back(' ');
            }
            result += zh_out;
        }
        pos = end;
    }
    return trim_ws(result);
}

std::string KokoroG2P::text_to_phonemes_internal(
    const std::string& text, const std::string& eff_lang
) const {
    if (eff_lang == "zh") return phonemize_chinese(text, false);
    if (eff_lang == "en-gb") return phonemize_english(text, true);
    if (eff_lang == "en-us") return phonemize_english(text, false);
    if (contains_cjk(text) && has_zh_bopomofo_) {
        return phonemize_chinese(text, false);
    }
    return phonemize_english(text, false);
}

std::vector<std::string> KokoroG2P::text_to_phoneme_chunks(
    const std::string& text, const std::string& lang, int max_phoneme_chars
) const {
    const std::string trimmed = trim_ws(text);
    if (trimmed.empty()) return {};

    // First split text by sentence/clause boundaries so chunks are well below max_phoneme_chars (510)
    const int budget = std::clamp(max_phoneme_chars, 64, 510);
    std::vector<std::string> pieces;
    std::string cur;
    for (size_t i = 0; i < trimmed.size();) {
        const size_t start = i;
        const uint32_t cp = decode_utf8(trimmed, i);
        cur.append(trimmed, start, i - start);
        if (is_sentence_break_cp(cp)) {
            const std::string p = trim_ws(cur);
            if (!p.empty()) pieces.push_back(p);
            cur.clear();
        }
    }
    if (!trim_ws(cur).empty()) pieces.push_back(trim_ws(cur));
    if (pieces.empty()) pieces.push_back(trimmed);

    const std::string eff_lang = normalize_lang(lang);
    std::vector<std::string> chunks;
    std::string cur_ph;
    size_t cur_cp_len = 0;

    auto push_phonemes = [&](const std::string& ph) {
        if (ph.empty()) return;
        const auto ph_cps = split_utf8_chars(ph);
        if (ph_cps.size() <= static_cast<size_t>(budget)) {
            if (!cur_ph.empty() && cur_cp_len + 1 + ph_cps.size() <= static_cast<size_t>(budget)) {
                cur_ph += " " + ph;
                cur_cp_len += 1 + ph_cps.size();
            } else {
                if (!cur_ph.empty()) chunks.push_back(cur_ph);
                cur_ph = ph;
                cur_cp_len = ph_cps.size();
            }
            return;
        }
        // Oversized single sentence: split safely at spaces or budget
        if (!cur_ph.empty()) {
            chunks.push_back(cur_ph);
            cur_ph.clear();
            cur_cp_len = 0;
        }
        std::string part;
        size_t part_cp = 0;
        for (const auto& c : ph_cps) {
            if (part_cp >= static_cast<size_t>(budget) ||
                (part_cp >= static_cast<size_t>(budget - 40) && (c == " " || c == "/"))) {
                chunks.push_back(trim_ws(part));
                part.clear();
                part_cp = 0;
            }
            part += c;
            ++part_cp;
        }
        if (!trim_ws(part).empty()) chunks.push_back(trim_ws(part));
    };

    for (const auto& piece : pieces) {
        push_phonemes(text_to_phonemes_internal(piece, eff_lang));
    }
    if (!cur_ph.empty()) chunks.push_back(cur_ph);
    return chunks;
}

std::vector<int32_t> KokoroG2P::phonemes_to_ids(
    const std::string& phonemes, int& out_phoneme_count
) const {
    std::vector<int32_t> ids;
    ids.push_back(0);
    const auto cps = split_utf8_chars(phonemes);
    int mapped_count = 0;
    for (const auto& c : cps) {
        const auto it = vocab_.find(c);
        if (it != vocab_.end()) {
            ids.push_back(it->second);
            ++mapped_count;
            if (mapped_count >= 510) break;
        }
    }
    ids.push_back(0);
    out_phoneme_count = mapped_count;
    return ids;
}

} // namespace kokoro
