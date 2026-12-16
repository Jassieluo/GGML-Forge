#include "korean_g2p.h"
#include "utf8_utils.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace phonemizer {

namespace {

constexpr char32_t HANGUL_START = 0xAC00;
constexpr char32_t HANGUL_END = 0xD7A3;
constexpr char32_t JAMO_L_START = 0x1100;
constexpr char32_t JAMO_L_END = 0x1112;
constexpr char32_t JAMO_V_START = 0x1161;
constexpr char32_t JAMO_V_END = 0x1175;
constexpr char32_t JAMO_T_START = 0x11A8;
constexpr char32_t JAMO_T_END = 0x11C2;

const char32_t kCompatL[] = {
    U'ㄱ', U'ㄲ', U'ㄴ', U'ㄷ', U'ㄸ', U'ㄹ', U'ㅁ', U'ㅂ', U'ㅃ',
    U'ㅅ', U'ㅆ', U'ㅇ', U'ㅈ', U'ㅉ', U'ㅊ', U'ㅋ', U'ㅌ', U'ㅍ', U'ㅎ'
};
const char32_t kCompatV[] = {
    U'ㅏ', U'ㅐ', U'ㅑ', U'ㅒ', U'ㅓ', U'ㅔ', U'ㅕ', U'ㅖ', U'ㅗ', U'ㅘ',
    U'ㅙ', U'ㅚ', U'ㅛ', U'ㅜ', U'ㅝ', U'ㅞ', U'ㅟ', U'ㅠ', U'ㅡ', U'ㅢ', U'ㅣ'
};
const char32_t kCompatT[] = {
    0,
    U'ㄱ', U'ㄲ', U'ㄳ', U'ㄴ', U'ㄵ', U'ㄶ', U'ㄷ', U'ㄹ', U'ㄺ', U'ㄻ',
    U'ㄼ', U'ㄽ', U'ㄾ', U'ㄿ', U'ㅀ', U'ㅁ', U'ㅂ', U'ㅄ', U'ㅅ', U'ㅆ',
    U'ㅇ', U'ㅈ', U'ㅊ', U'ㅋ', U'ㅌ', U'ㅍ', U'ㅎ'
};

bool is_hangul_syllable(char32_t cp) {
    return cp >= HANGUL_START && cp <= HANGUL_END;
}

bool is_compat_jamo(char32_t cp) {
    return cp >= 0x3131 && cp <= 0x3163;
}

bool is_word_char_for_table(char32_t cp) {
    if (cp == U'_') return true;
    if (cp >= U'0' && cp <= U'9') return true;
    if ((cp >= U'A' && cp <= U'Z') || (cp >= U'a' && cp <= U'z')) return true;
    if (is_hangul_syllable(cp)) return true;
    if (cp >= 0x1100 && cp <= 0x11FF) return true;
    if (cp >= 0x3130 && cp <= 0x318F) return true;
    return false;
}

std::u32string replace_all_u32(std::u32string s, const std::u32string& from, const std::u32string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::u32string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string trim_cr(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
    return s;
}

std::string latin_to_hangul(const std::string& input) {
    static const char* kLetters[26] = {
        "에이", "비", "시", "디", "이", "에프", "지", "에이치", "아이", "제이",
        "케이", "엘", "엠", "엔", "오", "피", "큐", "아르", "에스", "티",
        "유", "브이", "더블유", "엑스", "와이", "제트"
    };
    std::string out;
    out.reserve(input.size() * 2);
    for (unsigned char c : input) {
        if (c >= 'A' && c <= 'Z') {
            out += kLetters[c - 'A'];
        } else if (c >= 'a' && c <= 'z') {
            out += kLetters[c - 'a'];
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

std::string process_num(const std::string& raw_num, bool sino) {
    std::string num;
    num.reserve(raw_num.size());
    for (char c : raw_num) {
        if (c >= '0' && c <= '9') num.push_back(c);
    }
    if (num.empty()) return "";
    if (num == "0") return "영";
    if (!sino && num == "20") return "스무";

    static const char* kSinoDigits[9] = {"일", "이", "삼", "사", "오", "육", "칠", "팔", "구"};
    static const char* kMods[9] = {"한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"};
    static const char* kDecs[9] = {"열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"};

    std::vector<std::string> spelled;
    spelled.reserve(num.size());

    const size_t n = num.size();
    for (size_t idx = 0; idx < n; ++idx) {
        const size_t pos = n - idx - 1;
        const int d = num[idx] - '0';
        std::string name;

        if (d > 0) {
            const std::string d_sino = kSinoDigits[d - 1];
            if (sino) {
                if (pos == 0) name = d_sino;
                else if (pos == 1) name = (d == 1 ? "십" : d_sino + "십");
            } else {
                if (pos == 0) name = kMods[d - 1];
                else if (pos == 1) name = kDecs[d - 1];
            }
            if (pos == 2) name = (d == 1 ? "백" : d_sino + "백");
            else if (pos == 3) name = (d == 1 ? "천" : d_sino + "천");
            else if (pos == 4) name = (d == 1 ? "만" : d_sino + "만");
            else if (pos == 5) name = (d == 1 ? "십" : d_sino + "십");
            else if (pos == 6) name = (d == 1 ? "백" : d_sino + "백");
            else if (pos == 7) name = (d == 1 ? "천" : d_sino + "천");
            else if (pos == 8) name = d_sino + "억";
            else if (pos == 9) name = d_sino + "십";
            else if (pos == 10) name = d_sino + "백";
            else if (pos == 11) name = d_sino + "천";
            else if (pos == 12) name = d_sino + "조";
            else if (pos == 13) name = d_sino + "십";
            else if (pos == 14) name = d_sino + "백";
            else if (pos == 15) name = d_sino + "천";
        } else if (pos % 4 == 0 && pos >= 4) {
            bool any_nonzero = false;
            const size_t check_start = spelled.size() >= 3 ? spelled.size() - 3 : 0;
            for (size_t k = check_start; k < spelled.size(); ++k) {
                if (!spelled[k].empty()) {
                    any_nonzero = true;
                    break;
                }
            }
            if (any_nonzero) {
                if (pos == 4) name = "만";
                else if (pos == 8) name = "억";
                else if (pos == 12) name = "조";
            }
        }
        spelled.push_back(std::move(name));
    }

    std::string out;
    for (const auto& s : spelled) out += s;
    return out;
}

bool starts_with_bound_noun(const std::u32string& text, size_t pos) {
    static const std::vector<std::u32string> kBoundNouns = {
        U"군데", U"발짝", U"마리", U"모금", U"보루", U"움큼", U"켤레",
        U"권", U"개", U"그루", U"닢", U"대", U"두", U"모", U"뭇", U"발",
        U"방", U"번", U"벌", U"살", U"수", U"술", U"시", U"쌈", U"정",
        U"짝", U"채", U"척", U"첩", U"축", U"톨", U"통"
    };
    for (const auto& bn : kBoundNouns) {
        if (pos + bn.size() <= text.size() &&
            text.compare(pos, bn.size(), bn) == 0) {
            return true;
        }
    }
    return false;
}

std::u32string convert_num_u32(const std::u32string& in) {
    std::u32string out;
    out.reserve(in.size() * 2);

    size_t i = 0;
    while (i < in.size()) {
        if (in[i] >= U'0' && in[i] <= U'9') {
            size_t j = i;
            while (j < in.size() && ((in[j] >= U'0' && in[j] <= U'9') || in[j] == U',')) {
                ++j;
            }
            while (j > i && in[j - 1] == U',') --j;
            const std::string num_str = utf32_to_utf8(in.substr(i, j - i));
            if (j < in.size() && is_hangul_syllable(in[j])) {
                const bool sino = !starts_with_bound_noun(in, j);
                out += utf8_to_utf32(process_num(num_str, sino));
                i = j;
                continue;
            }
            for (size_t k = i; k < j; ++k) {
                if (in[k] >= U'0' && in[k] <= U'9') {
                    static const char32_t kDigitNames[10] = {
                        U'영', U'일', U'이', U'삼', U'사', U'오', U'육', U'칠', U'팔', U'구'
                    };
                    out.push_back(kDigitNames[in[k] - U'0']);
                } else {
                    out.push_back(in[k]);
                }
            }
            i = j;
        } else {
            out.push_back(in[i]);
            ++i;
        }
    }
    return out;
}

std::u32string h2j_u32(const std::u32string& in) {
    std::u32string out;
    out.reserve(in.size() * 3);
    for (char32_t cp : in) {
        if (is_hangul_syllable(cp)) {
            const uint32_t s = static_cast<uint32_t>(cp - HANGUL_START);
            const uint32_t l = s / (21 * 28);
            const uint32_t v = (s % (21 * 28)) / 28;
            const uint32_t t = s % 28;
            out.push_back(JAMO_L_START + l);
            out.push_back(JAMO_V_START + v);
            if (t > 0) {
                out.push_back(JAMO_T_START + t - 1);
            }
        } else {
            out.push_back(cp);
        }
    }
    return out;
}

std::u32string apply_special_rules(std::u32string s) {
    // 1. jyeo: ([ᄌᄍᄎ])ᅧ -> \1ᅥ
    for (size_t i = 0; i + 1 < s.size(); ++i) {
        if ((s[i] == U'ᄌ' || s[i] == U'ᄍ' || s[i] == U'ᄎ') && s[i + 1] == U'ᅧ') {
            s[i + 1] = U'ᅥ';
        }
    }
    // 2. consonant_ui: any consonant L except ㅇ followed by ᅴ -> \1ᅵ
    for (size_t i = 0; i + 1 < s.size(); ++i) {
        if (s[i] >= JAMO_L_START && s[i] <= JAMO_L_END && s[i] != U'ᄋ' && s[i + 1] == U'ᅴ') {
            s[i + 1] = U'ᅵ';
        }
    }
    // 3. jamo: ([그])ᆮᄋ -> \1ᄉ, ([으])[ᆽᆾᇀᇂ]ᄋ -> \1ᄉ, ([으])ᆿᄋ -> \1ᄀ, ([으])ᇁᄋ -> \1ᄇ
    {
        std::u32string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            if (i + 2 < s.size() && s[i + 2] == U'ᄋ') {
                if ((s[i] == U'ᄀ' || s[i] == U'ᅳ') && s[i + 1] == U'ᆮ') {
                    out.push_back(s[i]);
                    out.push_back(U'ᄉ');
                    i += 3;
                    continue;
                }
                if ((s[i] == U'ᄋ' || s[i] == U'ᅳ') &&
                    (s[i + 1] == U'ᆽ' || s[i + 1] == U'ᆾ' || s[i + 1] == U'ᇀ' || s[i + 1] == U'ᇂ')) {
                    out.push_back(s[i]);
                    out.push_back(U'ᄉ');
                    i += 3;
                    continue;
                }
                if ((s[i] == U'ᄋ' || s[i] == U'ᅳ') && s[i + 1] == U'ᆿ') {
                    out.push_back(s[i]);
                    out.push_back(U'ᄀ');
                    i += 3;
                    continue;
                }
                if ((s[i] == U'ᄋ' || s[i] == U'ᅳ') && s[i + 1] == U'ᇁ') {
                    out.push_back(s[i]);
                    out.push_back(U'ᄇ');
                    i += 3;
                    continue;
                }
            }
            out.push_back(s[i]);
            ++i;
        }
        s = std::move(out);
    }
    // 4. balb: (바)ᆲ($|[^ᄋᄒ]) -> 밥\2, (너)ᆲ([ᄌᄍ]ᅮ|[ᄃᄄ]ᅮ) -> 넙\2
    for (size_t i = 0; i + 2 < s.size(); ++i) {
        if (s[i] == U'ᄇ' && s[i + 1] == U'ᅡ' && s[i + 2] == U'ᆲ') {
            if (i + 3 == s.size() || (s[i + 3] != U'ᄋ' && s[i + 3] != U'ᄒ')) {
                s[i + 2] = U'ᆸ';
            }
        } else if (i + 4 < s.size() && s[i] == U'ᄂ' && s[i + 1] == U'ᅥ' && s[i + 2] == U'ᆲ') {
            if ((s[i + 3] == U'ᄌ' || s[i + 3] == U'ᄍ' || s[i + 3] == U'ᄃ' || s[i + 3] == U'ᄄ') &&
                s[i + 4] == U'ᅮ') {
                s[i + 2] = U'ᆸ';
            }
        }
    }
    // 5. palatalize
    s = replace_all_u32(s, U"ᆮ이", U"지");
    s = replace_all_u32(s, U"ᆮ여", U"져");
    s = replace_all_u32(s, U"ᇀ이", U"치");
    s = replace_all_u32(s, U"ᇀ여", U"쳐");
    s = replace_all_u32(s, U"ᆴ이", U"ᆯ치");
    s = replace_all_u32(s, U"ᆴ여", U"ᆯ쳐");
    s = replace_all_u32(s, U"ᆮ히", U"치");
    // 6. modifying_rieul (unconditional suffix phrases)
    s = replace_all_u32(s, U"ᆯ걸", U"ᆯ껄");
    s = replace_all_u32(s, U"ᆯ밖에", U"ᆯ빠께");
    s = replace_all_u32(s, U"ᆯ세라", U"ᆯ쎄라");
    s = replace_all_u32(s, U"ᆯ수록", U"ᆯ쑤록");
    s = replace_all_u32(s, U"ᆯ지라도", U"ᆯ찌라도");
    s = replace_all_u32(s, U"ᆯ지언정", U"ᆯ찌언정");
    s = replace_all_u32(s, U"ᆯ진대", U"ᆯ찐대");
    return s;
}

std::u32string apply_links(std::u32string s) {
    static const std::pair<const char32_t*, const char32_t*> kPairs[] = {
        // link1
        {U"ᆨᄋ", U"ᄀ"}, {U"ᆩᄋ", U"ᄁ"}, {U"ᆫᄋ", U"ᄂ"}, {U"ᆮᄋ", U"ᄃ"},
        {U"ᆯᄋ", U"ᄅ"}, {U"ᆷᄋ", U"ᄆ"}, {U"ᆸᄋ", U"ᄇ"}, {U"ᆺᄋ", U"ᄉ"},
        {U"ᆻᄋ", U"ᄊ"}, {U"ᆽᄋ", U"ᄌ"}, {U"ᆾᄋ", U"ᄎ"}, {U"ᆿᄋ", U"ᄏ"},
        {U"ᇀᄋ", U"ᄐ"}, {U"ᇁᄋ", U"ᄑ"},
        // link2
        {U"ᆪᄋ", U"ᆨᄊ"}, {U"ᆬᄋ", U"ᆫᄌ"}, {U"ᆰᄋ", U"ᆯᄀ"}, {U"ᆱᄋ", U"ᆯᄆ"},
        {U"ᆲᄋ", U"ᆯᄇ"}, {U"ᆳᄋ", U"ᆯᄊ"}, {U"ᆴᄋ", U"ᆯᄐ"}, {U"ᆵᄋ", U"ᆯᄑ"},
        {U"ᆹᄋ", U"ᆸᄊ"},
        // link4
        {U"ᇂᄋ", U"ᄋ"}, {U"ᆭᄋ", U"ᄂ"}, {U"ᆶᄋ", U"ᄅ"},
    };
    for (const auto& kv : kPairs) {
        s = replace_all_u32(std::move(s), kv.first, kv.second);
    }
    return s;
}

std::u32string compose_u32(const std::u32string& raw) {
    // Insert ㅇ before bare V if not preceded by L
    std::u32string letters;
    letters.reserve(raw.size() + 4);
    for (char32_t cp : raw) {
        if (cp >= JAMO_V_START && cp <= JAMO_V_END) {
            if (letters.empty() || letters.back() < JAMO_L_START || letters.back() > JAMO_L_END) {
                letters.push_back(U'ᄋ');
            }
        }
        letters.push_back(cp);
    }

    std::u32string out;
    out.reserve(letters.size());
    for (size_t i = 0; i < letters.size();) {
        if (i + 1 < letters.size() &&
            letters[i] >= JAMO_L_START && letters[i] <= JAMO_L_END &&
            letters[i + 1] >= JAMO_V_START && letters[i + 1] <= JAMO_V_END) {
            const uint32_t l = static_cast<uint32_t>(letters[i] - JAMO_L_START);
            const uint32_t v = static_cast<uint32_t>(letters[i + 1] - JAMO_V_START);
            uint32_t t = 0;
            size_t adv = 2;
            if (i + 2 < letters.size() &&
                letters[i + 2] >= JAMO_T_START && letters[i + 2] <= JAMO_T_END) {
                t = static_cast<uint32_t>(letters[i + 2] - JAMO_T_START + 1);
                adv = 3;
            }
            out.push_back(HANGUL_START + (l * 21 + v) * 28 + t);
            i += adv;
        } else {
            out.push_back(letters[i]);
            ++i;
        }
    }
    return out;
}

std::u32string divide_hangul_u32(const std::u32string& in) {
    // h2j then j2hcj + split 13 compound vowels
    const std::u32string j = h2j_u32(in);
    std::u32string out;
    out.reserve(j.size() * 2);

    auto emit_v = [&](char32_t compat_v) {
        switch (compat_v) {
            case U'ㅘ': out += U"ㅗㅏ"; break;
            case U'ㅙ': out += U"ㅗㅐ"; break;
            case U'ㅚ': out += U"ㅗㅣ"; break;
            case U'ㅝ': out += U"ㅜㅓ"; break;
            case U'ㅞ': out += U"ㅜㅔ"; break;
            case U'ㅟ': out += U"ㅜㅣ"; break;
            case U'ㅢ': out += U"ㅡㅣ"; break;
            case U'ㅑ': out += U"ㅣㅏ"; break;
            case U'ㅒ': out += U"ㅣㅐ"; break;
            case U'ㅕ': out += U"ㅣㅓ"; break;
            case U'ㅖ': out += U"ㅣㅔ"; break;
            case U'ㅛ': out += U"ㅣㅗ"; break;
            case U'ㅠ': out += U"ㅣㅜ"; break;
            default: out.push_back(compat_v); break;
        }
    };

    for (char32_t cp : j) {
        if (cp >= JAMO_L_START && cp <= JAMO_L_END) {
            out.push_back(kCompatL[cp - JAMO_L_START]);
        } else if (cp >= JAMO_V_START && cp <= JAMO_V_END) {
            emit_v(kCompatV[cp - JAMO_V_START]);
        } else if (cp >= JAMO_T_START && cp <= JAMO_T_END) {
            out.push_back(kCompatT[cp - JAMO_T_START + 1]);
        } else {
            emit_v(cp);
        }
    }
    return out;
}

std::u32string fix_g2pk2_error_u32(const std::u32string& in) {
    std::u32string out;
    out.reserve(in.size());
    size_t i = 0;
    while (i + 4 < in.size()) {
        if ((in.compare(i, 3, U"ㅇㅡㄹ") == 0 || in.compare(i, 3, U"ㄹㅡㄹ") == 0) &&
            in[i + 3] == U' ' && in[i + 4] == U'ㄹ') {
            out.append(in, i, 3);
            out.push_back(U' ');
            out.push_back(U'ㄴ');
            i += 5;
        } else {
            out.push_back(in[i]);
            ++i;
        }
    }
    while (i < in.size()) {
        out.push_back(in[i]);
        ++i;
    }
    return out;
}

} // namespace

bool KoreanG2P::load(const std::string& idioms_path, const std::string& table_path) {
    idioms_.clear();
    table_rules_.clear();

    // 1. Load idioms.txt
    {
        std::ifstream ifs(idioms_path);
        if (!ifs.is_open()) {
            return false;
        }
        std::string line;
        while (std::getline(ifs, line)) {
            line = trim_cr(line);
            const size_t hash_pos = line.find('#');
            if (hash_pos != std::string::npos) {
                line = line.substr(0, hash_pos);
            }
            while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) line.erase(line.begin());
            while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.pop_back();
            const size_t eq_pos = line.find("===");
            if (eq_pos == std::string::npos) continue;
            std::u32string lhs = utf8_to_utf32(line.substr(0, eq_pos));
            std::u32string rhs = utf8_to_utf32(line.substr(eq_pos + 3));
            if (!lhs.empty()) {
                idioms_.emplace_back(std::move(lhs), std::move(rhs));
            }
        }
    }

    // 2. Load table.csv
    {
        std::ifstream ifs(table_path);
        if (!ifs.is_open()) {
            return false;
        }
        std::string header_line;
        if (!std::getline(ifs, header_line)) {
            return false;
        }
        header_line = trim_cr(header_line);

        std::vector<std::string> onsets;
        {
            std::stringstream ss(header_line);
            std::string col;
            while (std::getline(ss, col, ',')) {
                onsets.push_back(col);
            }
        }

        std::string row_line;
        while (std::getline(ifs, row_line)) {
            row_line = trim_cr(row_line);
            if (row_line.empty()) continue;

            std::vector<std::string> cols;
            std::stringstream ss(row_line);
            std::string col;
            while (std::getline(ss, col, ',')) {
                cols.push_back(col);
            }
            if (cols.size() < onsets.size()) {
                cols.resize(onsets.size());
            }

            const std::u32string coda_u32 = utf8_to_utf32(cols[0]);
            if (coda_u32.empty()) continue;

            for (size_t i = 1; i < onsets.size(); ++i) {
                if (cols[i].empty()) continue;
                std::string cell = cols[i];
                const size_t paren = cell.find('(');
                if (paren != std::string::npos) {
                    cell = cell.substr(0, paren);
                }
                if (cell.empty()) continue;

                // Replace "\1" in cell with U'\1' sentinel
                std::string cell_encoded;
                for (size_t k = 0; k < cell.size(); ++k) {
                    if (cell[k] == '\\' && k + 1 < cell.size() && cell[k + 1] == '1') {
                        cell_encoded.push_back('\x01');
                        ++k;
                    } else {
                        cell_encoded.push_back(cell[k]);
                    }
                }

                TableRule rule;
                rule.coda = coda_u32[0];
                rule.replacement = utf8_to_utf32(cell_encoded);

                if (onsets[i] == "(\\W|$)") {
                    rule.is_nonword_end = true;
                } else {
                    const std::u32string onset_u32 = utf8_to_utf32(onsets[i]);
                    // Format is "( ?)<onset>"
                    const size_t rparen = onset_u32.find(U')');
                    if (rparen != std::u32string::npos && rparen + 1 < onset_u32.size()) {
                        rule.optional_space = true;
                        rule.onset = onset_u32[rparen + 1];
                    } else if (!onset_u32.empty()) {
                        rule.onset = onset_u32.back();
                    }
                }
                table_rules_.push_back(std::move(rule));
            }
        }
    }

    return !table_rules_.empty();
}

std::vector<std::string> KoreanG2P::process(
    const std::string& text,
    const std::unordered_set<std::string>& symbols
) const {
    if (text.empty()) return {};

    // 1. latin_to_hangul
    std::u32string u32 = utf8_to_utf32(latin_to_hangul(text));

    // 2. idioms.txt
    for (const auto& kv : idioms_) {
        u32 = replace_all_u32(std::move(u32), kv.first, kv.second);
    }

    // 3. convert_num
    u32 = convert_num_u32(u32);

    // 4. decompose (h2j)
    u32 = h2j_u32(u32);

    // 5. special phonological rules (descriptive=False)
    u32 = apply_special_rules(std::move(u32));

    // 6. regular table.csv assimilation rules
    for (const TableRule& rule : table_rules_) {
        if (u32.empty()) break;
        std::u32string next;
        next.reserve(u32.size());
        for (size_t i = 0; i < u32.size();) {
            if (u32[i] == rule.coda) {
                if (rule.is_nonword_end) {
                    const bool at_end = (i + 1 == u32.size());
                    const bool next_nonword = !at_end && !is_word_char_for_table(u32[i + 1]);
                    if (at_end || next_nonword) {
                        for (char32_t rc : rule.replacement) {
                            if (rc == U'\x01') {
                                if (!at_end) next.push_back(u32[i + 1]);
                            } else {
                                next.push_back(rc);
                            }
                        }
                        i += at_end ? 1 : 2;
                        continue;
                    }
                } else if (rule.onset != 0) {
                    size_t onset_pos = i + 1;
                    bool has_space = false;
                    if (rule.optional_space && onset_pos < u32.size() && u32[onset_pos] == U' ') {
                        has_space = true;
                        ++onset_pos;
                    }
                    if (onset_pos < u32.size() && u32[onset_pos] == rule.onset) {
                        for (char32_t rc : rule.replacement) {
                            if (rc == U'\x01') {
                                if (has_space) next.push_back(U' ');
                            } else {
                                next.push_back(rc);
                            }
                        }
                        i = onset_pos + 1;
                        continue;
                    }
                }
            }
            next.push_back(u32[i]);
            ++i;
        }
        u32 = std::move(next);
    }

    // 7. link1 / link2 / link4
    u32 = apply_links(std::move(u32));

    // 8. compose -> divide_hangul -> fix_g2pk2_error
    u32 = compose_u32(u32);
    u32 = divide_hangul_u32(u32);
    u32 = fix_g2pk2_error_u32(u32);

    // 9. Append '.' if ending with compatibility Jamo [\u3131-\u3163]
    if (!u32.empty() && is_compat_jamo(u32.back())) {
        u32.push_back(U'.');
    }

    // 10. post_replace_ph per codepoint (handling "..." -> "…" if present)
    u32 = replace_all_u32(std::move(u32), U"...", U"…");
    std::vector<std::string> phones;
    phones.reserve(u32.size());
    for (char32_t cp : u32) {
        std::string ph;
        switch (cp) {
            case U'：':
            case U'；':
            case U'，':
            case U'·':
            case U'、':
                ph = ",";
                break;
            case U'。':
            case U'\n':
                ph = ".";
                break;
            case U'！':
                ph = "!";
                break;
            case U'？':
                ph = "?";
                break;
            case U' ':
                ph = "空";
                break;
            default:
                ph = utf32_char_to_utf8(cp);
                break;
        }
        if (symbols.find(ph) == symbols.end()) {
            ph = "停";
        }
        phones.push_back(std::move(ph));
    }
    return phones;
}

} // namespace phonemizer
