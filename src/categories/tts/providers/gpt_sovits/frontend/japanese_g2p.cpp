#include "japanese_g2p.h"
#include "utf8_utils.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>

namespace phonemizer {

namespace {

struct AccentToken {
    std::string pron_kana;
    int acc = 0;
    char pos_tag = 'N'; // P, A, S, V, N
    std::string chain_rule;
    bool force_break_before = false;
    bool prev_is_verb = false;
};

struct AccentPhrase {
    std::vector<std::string> morae;
    int acc = 0;
    char last_pos = 'N';
};

bool is_japanese_char_cp(char32_t cp) {
    if ((cp >= U'A' && cp <= U'Z') || (cp >= U'a' && cp <= U'z') || (cp >= U'0' && cp <= U'9')) return true;
    if (cp == 0x3005) return true; // 々
    if (cp >= 0x3040 && cp <= 0x30FF) return true; // Hiragana + Katakana
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // Kanji
    if (cp >= 0xFF11 && cp <= 0xFF19) return true;
    if (cp >= 0xFF21 && cp <= 0xFF3A) return true;
    if (cp >= 0xFF41 && cp <= 0xFF5A) return true;
    if (cp >= 0xFF66 && cp <= 0xFF9D) return true; // Halfwidth Katakana
    return false;
}

bool is_punctuation_for_collapse(char32_t cp) {
    return cp == U'!' || cp == U'?' || cp == U'…' || cp == U',' || cp == U'.' || cp == U'-';
}

char32_t to_halfwidth_ja(char32_t cp) {
    if (cp >= 0xFF10 && cp <= 0xFF19) return U'0' + (cp - 0xFF10);
    if (cp >= 0xFF21 && cp <= 0xFF3A) return U'a' + (cp - 0xFF21);
    if (cp >= 0xFF41 && cp <= 0xFF5A) return U'a' + (cp - 0xFF41);
    if (cp >= U'A' && cp <= U'Z') return cp + (U'a' - U'A');
    return cp;
}

std::u32string hiragana_to_katakana(const std::u32string& in) {
    std::u32string out;
    out.reserve(in.size());
    for (char32_t cp : in) {
        if (cp >= 0x3041 && cp <= 0x3096) {
            out.push_back(cp + 0x60);
        } else if (cp == 0x309D) {
            out.push_back(0x30FD);
        } else if (cp == 0x309E) {
            out.push_back(0x30FE);
        } else {
            out.push_back(cp);
        }
    }
    return out;
}

std::string ascii_letter_to_kana(char32_t cp) {
    if (cp >= U'A' && cp <= U'Z') cp = cp - U'A' + U'a';
    switch (cp) {
        case U'a': return "エー";
        case U'b': return "ビー";
        case U'c': return "シー";
        case U'd': return "ディー";
        case U'e': return "イー";
        case U'f': return "エフ";
        case U'g': return "ジー";
        case U'h': return "エイチ";
        case U'i': return "アイ";
        case U'j': return "ジェイ";
        case U'k': return "ケー";
        case U'l': return "エル";
        case U'm': return "エム";
        case U'n': return "エヌ";
        case U'o': return "オー";
        case U'p': return "ピー";
        case U'q': return "キュー";
        case U'r': return "アール";
        case U's': return "エス";
        case U't': return "ティー";
        case U'u': return "ユー";
        case U'v': return "ブイ";
        case U'w': return "ダブリュー";
        case U'x': return "エックス";
        case U'y': return "ワイ";
        case U'z': return "ゼット";
        default: return "";
    }
}

std::string small_number_kana(int64_t val, int& out_acc) {
    if (val == 0) { out_acc = 1; return "ゼロ"; }
    static const char* kOnes[10] = {"", "イチ", "ニ", "サン", "ヨン", "ゴ", "ロク", "ナナ", "ハチ", "キュー"};
    static const int kOnesAcc[10] = {0, 2, 1, 0, 1, 1, 2, 1, 2, 1};
    out_acc = kOnesAcc[val % 10];
    if (val < 10) return kOnes[val];
    return kOnes[val % 10];
}

// Convert Arabic integer chunk (plus optional date/time counter) into OpenJTalk accent tokens
void append_japanese_number(
    int64_t val,
    char32_t counter_cp,
    std::vector<AccentToken>& out
) {
    if (val == 0) {
        out.push_back({"ゼロ", 1, 'N', "*", true, false});
        if (counter_cp == U'年') out.push_back({"ネン", 1, 'S', "*", false, false});
        else if (counter_cp == U'月') out.push_back({"ガツ", 1, 'S', "*", false, false});
        else if (counter_cp == U'日') out.push_back({"ニチ", 0, 'S', "*", false, false});
        return;
    }

    // Irregular day readings (1..10, 14, 20, 24)
    if (counter_cp == U'日') {
        struct DayEntry { const char* kana; int acc; };
        const DayEntry* sp = nullptr;
        static const DayEntry kD1{"ツイタチ", 4};
        static const DayEntry kD2{"フツカ", 0};
        static const DayEntry kD3{"ミッカ", 0};
        static const DayEntry kD4{"ヨッカ", 0};
        static const DayEntry kD5{"イツカ", 0};
        static const DayEntry kD6{"ムイカ", 0};
        static const DayEntry kD7{"ナノカ", 0};
        static const DayEntry kD8{"ヨーカ", 0};
        static const DayEntry kD9{"ココノカ", 0};
        static const DayEntry kD10{"トーカ", 0};
        static const DayEntry kD14{"ジューヨッカ", 5};
        static const DayEntry kD20{"ハツカ", 0};
        static const DayEntry kD24{"ニジューヨッカ", 6};
        switch (val) {
            case 1: sp = &kD1; break;
            case 2: sp = &kD2; break;
            case 3: sp = &kD3; break;
            case 4: sp = &kD4; break;
            case 5: sp = &kD5; break;
            case 6: sp = &kD6; break;
            case 7: sp = &kD7; break;
            case 8: sp = &kD8; break;
            case 9: sp = &kD9; break;
            case 10: sp = &kD10; break;
            case 14: sp = &kD14; break;
            case 20: sp = &kD20; break;
            case 24: sp = &kD24; break;
            default: break;
        }
        if (sp) {
            out.push_back({sp->kana, sp->acc, 'N', "*", true, false});
            return;
        }
    }

    // Decompose into OpenJTalk accent chunks: [千], [百], [十], [一]
    int64_t rem = val % 10000;
    const int64_t sen = (rem / 1000) % 10;
    const int64_t hyaku = (rem / 100) % 10;
    const int64_t ju = (rem / 10) % 10;
    const int64_t ichi = rem % 10;

    if (val >= 10000) {
        const int64_t man = val / 10000;
        int acc_tmp = 1;
        out.push_back({small_number_kana(man, acc_tmp) + "マン", 1, 'N', "*", true, false});
    }

    if (sen > 0) {
        static const char* kSen[10] = {
            "", "セン", "ニセン", "サンゼン", "ヨンセン", "ゴセン", "ロクセン", "ナナセン", "ハッセン", "キューセン"
        };
        static const int kSenAcc[10] = {0, 1, 2, 3, 3, 2, 3, 3, 3, 3};
        out.push_back({kSen[sen], kSenAcc[sen], 'N', "*", true, false});
    }
    if (hyaku > 0) {
        static const char* kHyaku[10] = {
            "", "ヒャク", "ニヒャク", "サンビャク", "ヨンヒャク", "ゴヒャク", "ロッピャク", "ナナヒャク", "ハッピャク", "キューヒャク"
        };
        static const int kHyakuAcc[10] = {0, 2, 3, 1, 1, 3, 4, 2, 4, 1};
        out.push_back({kHyaku[hyaku], kHyakuAcc[hyaku], 'N', "*", true, false});
    }
    if (ju > 0) {
        static const char* kJu[10] = {
            "", "ジュー", "ニジュー", "サンジュー", "ヨンジュー", "ゴジュー", "ロクジュー", "ナナジュー", "ハチジュー", "キュージュー"
        };
        static const int kJuAcc[10] = {0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
        out.push_back({kJu[ju], kJuAcc[ju], 'N', "*", true, false});
    }

    if (counter_cp == U'年') {
        if (ichi > 0) {
            static const char* kNichi[10] = {
                "", "イチネン", "ニネン", "サンネン", "ヨネン", "ゴネン", "ロクネン", "ナナネン", "ハチネン", "キューネン"
            };
            static const int kAcc[10] = {0, 2, 1, 1, 1, 1, 2, 2, 2, 1};
            out.push_back({kNichi[ichi], kAcc[ichi], 'N', "*", true, false});
        } else {
            out.push_back({"ネン", 1, 'S', "*", false, false});
        }
    } else if (counter_cp == U'月') {
        if (ichi > 0) {
            static const char* kGatsu[10] = {
                "", "イチガツ", "ニガツ", "サンガツ", "シガツ", "ゴガツ", "ロクガツ", "シチガツ", "ハチガツ", "クガツ"
            };
            static const int kAcc[10] = {0, 3, 0, 1, 3, 1, 4, 4, 4, 1};
            out.push_back({kGatsu[ichi], kAcc[ichi], 'N', "*", true, false});
        } else {
            out.push_back({"ガツ", 1, 'S', "*", false, false});
        }
    } else if (counter_cp == U'日') {
        if (ichi > 0) {
            static const char* kDay[10] = {
                "", "イチニチ", "ニニチ", "サンニチ", "ヨッカ", "ゴニチ", "ロクニチ", "シチニチ", "ハチニチ", "クニチ"
            };
            static const int kAcc[10] = {0, 4, 1, 1, 0, 1, 3, 3, 3, 1};
            out.push_back({kDay[ichi], kAcc[ichi], 'N', "*", true, false});
        } else {
            out.push_back({"ニチ", 0, 'S', "*", false, false});
        }
    } else if (ichi > 0) {
        int acc_tmp = 1;
        out.push_back({small_number_kana(ichi, acc_tmp), acc_tmp, 'N', "*", true, false});
    }
}

std::vector<std::string> katakana_to_mora_phones(const std::string& pron_kana) {
    static const std::unordered_map<std::string, std::vector<std::string>> kDiagraphs = {
        {"キャ", {"ky", "a"}}, {"キュ", {"ky", "u"}}, {"キョ", {"ky", "o"}},
        {"シャ", {"sh", "a"}}, {"シュ", {"sh", "u"}}, {"シェ", {"sh", "e"}}, {"ショ", {"sh", "o"}},
        {"チャ", {"ch", "a"}}, {"チュ", {"ch", "u"}}, {"チェ", {"ch", "e"}}, {"チョ", {"ch", "o"}},
        {"ニャ", {"ny", "a"}}, {"ニュ", {"ny", "u"}}, {"ニョ", {"ny", "o"}},
        {"ヒャ", {"hy", "a"}}, {"ヒュ", {"hy", "u"}}, {"ヒョ", {"hy", "o"}},
        {"ミャ", {"my", "a"}}, {"ミュ", {"my", "u"}}, {"ミョ", {"my", "o"}},
        {"リャ", {"ry", "a"}}, {"リュ", {"ry", "u"}}, {"リョ", {"ry", "o"}},
        {"ギャ", {"gy", "a"}}, {"ギュ", {"gy", "u"}}, {"ギョ", {"gy", "o"}},
        {"ジャ", {"j", "a"}}, {"ジュ", {"j", "u"}}, {"ジェ", {"j", "e"}}, {"ジョ", {"j", "o"}},
        {"ヂャ", {"j", "a"}}, {"ヂュ", {"j", "u"}}, {"ヂョ", {"j", "o"}},
        {"ビャ", {"by", "a"}}, {"ビュ", {"by", "u"}}, {"ビョ", {"by", "o"}},
        {"ピャ", {"py", "a"}}, {"ピュ", {"py", "u"}}, {"ピョ", {"py", "o"}},
        {"ティ", {"t", "i"}}, {"トゥ", {"t", "u"}}, {"テュ", {"ty", "u"}},
        {"ディ", {"d", "i"}}, {"ドゥ", {"d", "u"}}, {"デュ", {"dy", "u"}},
        {"ファ", {"f", "a"}}, {"フィ", {"f", "i"}}, {"フェ", {"f", "e"}}, {"フォ", {"f", "o"}}, {"フュ", {"f", "y", "u"}},
        {"ウィ", {"w", "i"}}, {"ウェ", {"w", "e"}}, {"ウォ", {"w", "o"}},
        {"ヴァ", {"v", "a"}}, {"ヴィ", {"v", "i"}}, {"ヴ", {"v", "u"}}, {"ヴェ", {"v", "e"}}, {"ヴォ", {"v", "o"}},
        {"ツァ", {"ts", "a"}}, {"ツィ", {"ts", "i"}}, {"ツェ", {"ts", "e"}}, {"ツォ", {"ts", "o"}},
        {"イェ", {"y", "e"}}, {"スィ", {"s", "i"}}, {"ズィ", {"z", "i"}},
    };

    static const std::unordered_map<std::string, std::vector<std::string>> kMonographs = {
        {"ア", {"a"}}, {"イ", {"i"}}, {"ウ", {"u"}}, {"エ", {"e"}}, {"オ", {"o"}},
        {"ァ", {"a"}}, {"ィ", {"i"}}, {"ゥ", {"u"}}, {"ェ", {"e"}}, {"ォ", {"o"}},
        {"カ", {"k", "a"}}, {"キ", {"k", "i"}}, {"ク", {"k", "u"}}, {"ケ", {"k", "e"}}, {"コ", {"k", "o"}},
        {"ガ", {"g", "a"}}, {"ギ", {"g", "i"}}, {"グ", {"g", "u"}}, {"ゲ", {"g", "e"}}, {"ゴ", {"g", "o"}},
        {"サ", {"s", "a"}}, {"シ", {"sh", "i"}}, {"ス", {"s", "u"}}, {"セ", {"s", "e"}}, {"ソ", {"s", "o"}},
        {"ザ", {"z", "a"}}, {"ジ", {"j", "i"}}, {"ズ", {"z", "u"}}, {"ゼ", {"z", "e"}}, {"ゾ", {"z", "o"}},
        {"タ", {"t", "a"}}, {"チ", {"ch", "i"}}, {"ツ", {"ts", "u"}}, {"テ", {"t", "e"}}, {"ト", {"t", "o"}},
        {"ダ", {"d", "a"}}, {"ヂ", {"j", "i"}}, {"ヅ", {"z", "u"}}, {"デ", {"d", "e"}}, {"ド", {"d", "o"}},
        {"ナ", {"n", "a"}}, {"ニ", {"n", "i"}}, {"ヌ", {"n", "u"}}, {"ネ", {"n", "e"}}, {"ノ", {"n", "o"}},
        {"ハ", {"h", "a"}}, {"ヒ", {"h", "i"}}, {"フ", {"f", "u"}}, {"ヘ", {"h", "e"}}, {"ホ", {"h", "o"}},
        {"バ", {"b", "a"}}, {"ビ", {"b", "i"}}, {"ブ", {"b", "u"}}, {"ベ", {"b", "e"}}, {"ボ", {"b", "o"}},
        {"パ", {"p", "a"}}, {"ピ", {"p", "i"}}, {"プ", {"p", "u"}}, {"ペ", {"p", "e"}}, {"ポ", {"p", "o"}},
        {"マ", {"m", "a"}}, {"ミ", {"m", "i"}}, {"ム", {"m", "u"}}, {"メ", {"m", "e"}}, {"モ", {"m", "o"}},
        {"ヤ", {"y", "a"}}, {"ユ", {"y", "u"}}, {"ヨ", {"y", "o"}},
        {"ャ", {"y", "a"}}, {"ュ", {"y", "u"}}, {"ョ", {"y", "o"}},
        {"ラ", {"r", "a"}}, {"リ", {"r", "i"}}, {"ル", {"r", "u"}}, {"レ", {"r", "e"}}, {"ロ", {"r", "o"}},
        {"ワ", {"w", "a"}}, {"ヰ", {"i"}}, {"ヱ", {"e"}}, {"ヲ", {"o"}}, {"ヮ", {"w", "a"}},
        {"ン", {"N"}}, {"ッ", {"cl"}},
    };

    const std::u32string u32 = utf8_to_utf32(pron_kana);
    std::vector<std::string> morae; // encoded as "ph1 ph2" or "ph1" per mora
    std::string last_vowel = "a";

    for (size_t i = 0; i < u32.size();) {
        const char32_t cp = u32[i];
        // Skip OpenJTalk voiceless vowel mark U+2019 (drop_unvoiced_vowels = True)
        if (cp == 0x2019 || cp == U'\'') {
            ++i;
            continue;
        }
        if (cp == U'ー') {
            morae.push_back(last_vowel);
            ++i;
            continue;
        }
        if (i + 1 < u32.size()) {
            const std::string two = utf32_to_utf8(u32.substr(i, 2));
            auto it2 = kDiagraphs.find(two);
            if (it2 != kDiagraphs.end()) {
                std::string packed;
                for (size_t k = 0; k < it2->second.size(); ++k) {
                    if (k > 0) packed.push_back(' ');
                    packed += it2->second[k];
                }
                last_vowel = it2->second.back();
                morae.push_back(std::move(packed));
                i += 2;
                continue;
            }
        }
        const std::string one = utf32_char_to_utf8(cp);
        auto it1 = kMonographs.find(one);
        if (it1 != kMonographs.end()) {
            std::string packed;
            for (size_t k = 0; k < it1->second.size(); ++k) {
                if (k > 0) packed.push_back(' ');
                packed += it1->second[k];
            }
            const std::string& bk = it1->second.back();
            if (bk == "a" || bk == "i" || bk == "u" || bk == "e" || bk == "o") {
                last_vowel = bk;
            }
            morae.push_back(std::move(packed));
        }
        ++i;
    }
    return morae;
}

int parse_chain_accent(int prev_acc, int prev_mora, int curr_acc, char prev_pos, const std::string& rule_str) {
    if (rule_str.empty() || rule_str == "*" || rule_str == "-1") {
        return prev_acc;
    }

    // Match OpenJTalk C1..C4 or <POS>%F<k>@<m> slash-separated clauses
    std::string prefix = "名詞";
    if (prev_pos == 'V') prefix = "動詞";
    else if (prev_pos == 'P' || prev_pos == 'A') prefix = "助詞";

    std::string chosen;
    std::stringstream ss(rule_str);
    std::string item;
    while (std::getline(ss, item, '/')) {
        if (item == "C1" || item == "C2" || item == "C3" || item == "C4") {
            chosen = item;
            break;
        }
        const size_t pct = item.find('%');
        if (pct != std::string::npos) {
            if (item.compare(0, pct, prefix) == 0) {
                chosen = item.substr(pct + 1);
                break;
            }
            if (chosen.empty()) {
                chosen = item.substr(pct + 1);
            }
        } else if (chosen.empty()) {
            chosen = item;
        }
    }

    if (chosen == "C1") return prev_acc == 0 ? (prev_mora + curr_acc) : prev_acc;
    if (chosen == "C2") return prev_acc == 0 ? (prev_mora + 1) : prev_acc;
    if (chosen == "C3") return prev_acc == 0 ? prev_mora : prev_acc;
    if (chosen == "C4") return 0;

    if (!chosen.empty() && chosen[0] == 'F' && chosen.size() >= 2) {
        const int ftype = chosen[1] - '0';
        int m_off = 0;
        const size_t at = chosen.find('@');
        if (at != std::string::npos && at + 1 < chosen.size()) {
            try {
                m_off = std::stoi(chosen.substr(at + 1));
            } catch (...) {
                m_off = 0;
            }
        }
        switch (ftype) {
            case 1: return prev_acc;
            case 2: return (prev_acc == 0) ? (prev_mora + m_off) : prev_acc;
            case 3: return (prev_acc != 0) ? (prev_mora + m_off) : prev_acc;
            case 4: return prev_mora + m_off;
            case 5: return 0;
            default: return prev_acc;
        }
    }
    return prev_acc;
}

} // namespace

bool JapaneseG2P::load(const std::string& dict_path) {
    dict_.clear();
    max_key_len_ = 1;

    std::ifstream ifs(dict_path);
    if (!ifs.is_open()) {
        return false;
    }

    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) continue;

        // surface\tpron\tacc\tpos_tag\tchain_rule\twcost
        size_t p1 = line.find('\t');
        if (p1 == std::string::npos) continue;
        size_t p2 = line.find('\t', p1 + 1);
        if (p2 == std::string::npos) continue;
        size_t p3 = line.find('\t', p2 + 1);
        if (p3 == std::string::npos) continue;
        size_t p4 = line.find('\t', p3 + 1);
        if (p4 == std::string::npos) continue;
        size_t p5 = line.find('\t', p4 + 1);
        if (p5 == std::string::npos) continue;

        std::u32string surf = utf8_to_utf32(line.substr(0, p1));
        if (surf.empty()) continue;

        LexEntry e;
        e.pron = line.substr(p1 + 1, p2 - p1 - 1);
        e.acc_spec = line.substr(p2 + 1, p3 - p2 - 1);
        const std::string pos_s = line.substr(p3 + 1, p4 - p3 - 1);
        e.pos_tag = pos_s.empty() ? 'N' : pos_s[0];
        e.chain_rule = line.substr(p4 + 1, p5 - p4 - 1);
        try {
            e.wcost = std::stoi(line.substr(p5 + 1));
        } catch (...) {
            e.wcost = 8000;
        }

        max_key_len_ = std::max(max_key_len_, surf.size());
        dict_.emplace(std::move(surf), std::move(e));
    }
    return !dict_.empty();
}

std::vector<std::string> JapaneseG2P::process(
    const std::string& text,
    const std::unordered_set<std::string>& symbols
) const {
    // 1. Replace consecutive punctuation, normalize ％ -> パーセント, lowercase ASCII
    std::u32string raw_u32 = utf8_to_utf32(text);
    std::u32string prep_u32;
    prep_u32.reserve(raw_u32.size());
    for (size_t i = 0; i < raw_u32.size();) {
        char32_t cp = raw_u32[i];
        if (cp == U'％') {
            prep_u32 += U"パーセント";
            ++i;
            continue;
        }
        if (cp >= U'A' && cp <= U'Z') {
            cp = cp - U'A' + U'a';
        }
        prep_u32.push_back(cp);
        if (is_punctuation_for_collapse(cp)) {
            size_t j = i + 1;
            while (j < raw_u32.size() && is_punctuation_for_collapse(raw_u32[j])) {
                ++j;
            }
            i = j;
        } else {
            ++i;
        }
    }

    // 2. Process alternating runs of Japanese characters and punctuation marks
    std::vector<std::string> out_phones;
    size_t pos = 0;
    while (pos < prep_u32.size()) {
        if (!is_japanese_char_cp(prep_u32[pos])) {
            const size_t mark_start = pos;
            while (pos < prep_u32.size() && !is_japanese_char_cp(prep_u32[pos])) {
                ++pos;
            }
            // Strip spaces matching japanese.py:168-170
            std::u32string mark_clean;
            for (size_t k = mark_start; k < pos; ++k) {
                if (prep_u32[k] != U' ') mark_clean.push_back(prep_u32[k]);
            }
            if (!mark_clean.empty()) {
                // Handle "..." -> "…"
                std::string ms = utf32_to_utf8(mark_clean);
                if (ms == "...") ms = "…";
                else if (ms == "：" || ms == "；" || ms == "，" || ms == "·" || ms == "、") ms = ",";
                else if (ms == "。" || ms == "\n") ms = ".";
                else if (ms == "！") ms = "!";
                else if (ms == "？") ms = "?";
                out_phones.push_back(symbols.count(ms) ? ms : "UNK");
            }
            continue;
        }

        const size_t seg_start = pos;
        while (pos < prep_u32.size() && is_japanese_char_cp(prep_u32[pos])) {
            ++pos;
        }
        std::u32string seg = prep_u32.substr(seg_start, pos - seg_start);
        for (char32_t& cp : seg) {
            cp = to_halfwidth_ja(cp);
        }

        // Split seg into numeric tokens vs lexical spans for Viterbi DP
        std::vector<AccentToken> tokens;
        size_t sidx = 0;
        while (sidx < seg.size()) {
            if (seg[sidx] >= U'0' && seg[sidx] <= U'9') {
                size_t num_end = sidx;
                while (num_end < seg.size() && seg[num_end] >= U'0' && seg[num_end] <= U'9') {
                    ++num_end;
                }
                int64_t val = 0;
                for (size_t k = sidx; k < num_end; ++k) {
                    val = val * 10 + (seg[k] - U'0');
                }
                char32_t counter = 0;
                if (num_end < seg.size() && (seg[num_end] == U'年' || seg[num_end] == U'月' || seg[num_end] == U'日')) {
                    counter = seg[num_end];
                    ++num_end;
                }
                append_japanese_number(val, counter, tokens);
                sidx = num_end;
                continue;
            }

            // Collect non-digit span [span_start .. span_end)
            const size_t span_start = sidx;
            while (sidx < seg.size() && !(seg[sidx] >= U'0' && seg[sidx] <= U'9')) {
                ++sidx;
            }
            const std::u32string span = seg.substr(span_start, sidx - span_start);
            const size_t m = span.size();

            // Viterbi minimum-cost segmentation DP
            struct DPEdge {
                size_t prev = 0;
                const LexEntry* entry = nullptr;
                int64_t cost = std::numeric_limits<int64_t>::max() / 4;
            };
            std::vector<DPEdge> dp(m + 1);
            dp[0].cost = 0;
            dp[0].prev = 0;

            for (size_t i = 0; i < m; ++i) {
                if (dp[i].cost >= std::numeric_limits<int64_t>::max() / 4) continue;
                const char prev_pos = (dp[i].entry) ? dp[i].entry->pos_tag : 'N';
                const size_t max_l = std::min(max_key_len_, m - i);

                for (size_t l = max_l; l >= 1; --l) {
                    auto it = dict_.find(span.substr(i, l));
                    if (it == dict_.end()) continue;
                    const LexEntry& e = it->second;
                    int64_t step_cost = static_cast<int64_t>(e.wcost);
                    // Prefer longer lexical units when costs are comparable & functional attachments after N/V
                    if (l > 1) step_cost -= static_cast<int64_t>(l - 1) * 400;
                    if ((e.pos_tag == 'P' || e.pos_tag == 'A' || e.pos_tag == 'S') &&
                        (prev_pos == 'N' || prev_pos == 'V' || prev_pos == 'A')) {
                        step_cost -= 2500;
                    }
                    const int64_t cand = dp[i].cost + step_cost;
                    if (cand < dp[i + l].cost) {
                        dp[i + l].cost = cand;
                        dp[i + l].prev = i;
                        dp[i + l].entry = &e;
                    }
                }

                // Fallback 1-char step when missing or high-cost unknown
                const int64_t fb_cost = dp[i].cost + 14000;
                if (fb_cost < dp[i + 1].cost) {
                    dp[i + 1].cost = fb_cost;
                    dp[i + 1].prev = i;
                    dp[i + 1].entry = nullptr;
                }
            }

            // Reconstruct DP path forward
            std::vector<std::pair<size_t, const LexEntry*>> path;
            for (size_t cur = m; cur > 0; cur = dp[cur].prev) {
                path.emplace_back(dp[cur].prev, dp[cur].entry);
            }
            std::reverse(path.begin(), path.end());

            for (size_t pidx = 0; pidx < path.size(); ++pidx) {
                const size_t start = path[pidx].first;
                const size_t end = (pidx + 1 < path.size()) ? path[pidx + 1].first : m;
                const LexEntry* e = path[pidx].second;

                if (e != nullptr) {
                    const std::u32string surf = span.substr(start, end - start);
                    char effective_pos = e->pos_tag;
                    if (surf == U"ござい") {
                        effective_pos = 'V';
                    }
                    // Split compound sys.dic entries (e.g. "アリガトー:ゴザイマス’", "2:4")
                    if (e->pron.find(':') != std::string::npos) {
                        std::vector<std::string> p_parts;
                        std::vector<std::string> a_parts;
                        {
                            std::stringstream ss(e->pron);
                            std::string item;
                            while (std::getline(ss, item, ':')) p_parts.push_back(item);
                        }
                        {
                            std::stringstream ss(e->acc_spec);
                            std::string item;
                            while (std::getline(ss, item, ':')) a_parts.push_back(item);
                        }
                        for (size_t k = 0; k < p_parts.size(); ++k) {
                            AccentToken sub;
                            sub.pron_kana = p_parts[k];
                            try {
                                sub.acc = (k < a_parts.size()) ? std::stoi(a_parts[k]) : 0;
                            } catch (...) {
                                sub.acc = 0;
                            }
                            sub.pos_tag = (k == 0) ? effective_pos : 'N';
                            sub.chain_rule = (k + 1 == p_parts.size()) ? e->chain_rule : "*";
                            sub.force_break_before = (k > 0);
                            tokens.push_back(std::move(sub));
                        }
                    } else {
                        AccentToken tok;
                        tok.pron_kana = e->pron;
                        try {
                            tok.acc = e->acc_spec.empty() ? 0 : std::stoi(e->acc_spec);
                        } catch (...) {
                            tok.acc = 0;
                        }
                        tok.pos_tag = effective_pos;
                        tok.chain_rule = e->chain_rule;
                        tokens.push_back(std::move(tok));
                    }
                } else {
                    AccentToken tok;
                    const char32_t cp = span[start];
                    if ((cp >= U'a' && cp <= U'z') || (cp >= U'A' && cp <= U'Z')) {
                        tok.pron_kana = ascii_letter_to_kana(cp);
                    } else if (cp == 0x3005 && start > 0) {
                        tok.pron_kana = utf32_to_utf8(hiragana_to_katakana(span.substr(start - 1, 1)));
                    } else {
                        tok.pron_kana = utf32_to_utf8(hiragana_to_katakana(span.substr(start, end - start)));
                    }
                    tok.acc = 0;
                    tok.pos_tag = 'N';
                    tok.chain_rule = "*";
                    tokens.push_back(std::move(tok));
                }
            }
        }

        // 3. Group tokens into AccentPhrases and apply accent chain rules
        std::vector<AccentPhrase> phrases;
        for (const AccentToken& tok : tokens) {
            std::vector<std::string> tok_morae = katakana_to_mora_phones(tok.pron_kana);
            if (tok_morae.empty()) continue;

            const bool can_chain =
                !phrases.empty() &&
                !tok.force_break_before &&
                (tok.pos_tag == 'P' || tok.pos_tag == 'A' || tok.pos_tag == 'S');

            if (can_chain) {
                AccentPhrase& cur = phrases.back();
                const int prev_mora = static_cast<int>(cur.morae.size());
                cur.acc = parse_chain_accent(cur.acc, prev_mora, tok.acc, cur.last_pos, tok.chain_rule);
                cur.morae.insert(cur.morae.end(), tok_morae.begin(), tok_morae.end());
                cur.last_pos = tok.pos_tag;
            } else {
                AccentPhrase p;
                p.morae = std::move(tok_morae);
                p.acc = tok.acc;
                p.last_pos = tok.pos_tag;
                phrases.push_back(std::move(p));
            }
        }

        // 4. Emit phones + OpenJTalk prosody markers ('[', ']', '#')
        for (size_t pi = 0; pi < phrases.size(); ++pi) {
            if (pi > 0) {
                out_phones.push_back(symbols.count("#") ? "#" : "UNK");
            }
            const AccentPhrase& phrase = phrases[pi];
            const int num_morae = static_cast<int>(phrase.morae.size());
            for (int mi = 0; mi < num_morae; ++mi) {
                std::istringstream iss(phrase.morae[mi]);
                std::vector<std::string> sub_ph;
                std::string tok_ph;
                while (iss >> tok_ph) sub_ph.push_back(tok_ph);

                for (size_t si = 0; si < sub_ph.size(); ++si) {
                    const std::string& ph = sub_ph[si];
                    out_phones.push_back(symbols.count(ph) ? ph : "UNK");

                    // In OpenJTalk prosody, `[` / `]` are attached right after the vowel/syllabic mora tail,
                    // except notice `]`/`[` in `pyopenjtalk` appears right AFTER the onset consonant? NO! Look closely:
                    // `こんにちは` -> ['k', 'o', '[', 'N', ...] (after mora 1 vowel `o`!)
                    // `今日は` -> ['ky', 'o', ']', 'o', ...] (after mora 1 vowel `o`, BEFORE mora 2 vowel `o`!)
                    // `行き+ます` -> ['i', '[', 'k', 'i', 'm', 'a', ']', 's', 'u'] (after mora 1 vowel `i` and mora 3 vowel `a`!)
                    const bool is_mora_end = (si + 1 == sub_ph.size());
                    if (is_mora_end && (mi + 1 < num_morae)) {
                        const int mora_idx_1 = mi + 1;
                        if (phrase.acc == mora_idx_1) {
                            out_phones.push_back(symbols.count("]") ? "]" : "UNK");
                        } else if (mora_idx_1 == 1) {
                            out_phones.push_back(symbols.count("[") ? "[" : "UNK");
                        }
                    }
                }
            }
        }
    }

    return out_phones;
}

bool JapaneseG2P::is_plausible_ja_kanji_run(const std::u32string& han_run) const {
    if (han_run.empty() || dict_.empty()) {
        return false;
    }
    static const std::unordered_set<char32_t> kCantoneseExclusive = {
        U'佢', U'哋', U'唔', U'嘅', U'喺', U'咁', U'啲', U'咗', U'嘢', U'嚟', U'冇', U'睇', U'靚'
    };
    for (char32_t cp : han_run) {
        if (kCantoneseExclusive.count(cp) > 0) {
            return false;
        }
    }
    if (dict_.count(han_run) > 0) {
        return true;
    }
    for (char32_t cp : han_run) {
        if (dict_.count(std::u32string(1, cp)) == 0) {
            return false;
        }
    }
    return true;
}

} // namespace phonemizer
