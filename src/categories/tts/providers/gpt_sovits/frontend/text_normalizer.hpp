#pragma once

// Text normalization rules owned by the GPT-SoVITS frontend.
#include <algorithm>
#include <cctype>
#include <iostream>
#include <regex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "utf8_utils.hpp"
#include "char_convert.hpp"

namespace phonemizer {

class TextNormalizer {
private:
    std::unordered_map<char32_t, char32_t> t2s_map;
    std::unordered_map<char, std::string> digits_map;
    std::vector<std::pair<int, std::string>> units;
    std::vector<std::string> sorted_quantifiers;

    static void replace_all(std::string& text, const std::string& from, const std::string& to) {
        if (from.empty()) return;
        size_t pos = 0;
        while ((pos = text.find(from, pos)) != std::string::npos) {
            text.replace(pos, from.size(), to);
            pos += to.size();
        }
    }

    template <typename Fn>
    static std::string regex_replace_fn(const std::string& input, const std::regex& re, Fn&& fn) {
        std::string result;
        std::sregex_iterator it(input.begin(), input.end(), re);
        std::sregex_iterator end;
        size_t last_pos = 0;
        for (; it != end; ++it) {
            const std::smatch& match = *it;
            const size_t pos = static_cast<size_t>(match.position());
            result.append(input, last_pos, pos - last_pos);
            result.append(fn(match, input));
            last_pos = pos + static_cast<size_t>(match.length());
        }
        result.append(input, last_pos, input.size() - last_pos);
        return result;
    }

    std::string time_num2str(const std::string& num_string) const {
        size_t first_non_zero = num_string.find_first_not_of('0');
        std::string stripped = (first_non_zero == std::string::npos) ? "" : num_string.substr(first_non_zero);
        std::string result = num2str(stripped);
        if (!num_string.empty() && num_string[0] == '0') {
            auto it = digits_map.find('0');
            if (it != digits_map.end()) {
                result = it->second + result;
            }
        }
        return result;
    }

    std::string format_time_part(const std::string& hour, const std::string& minute, const std::string& second) const {
        std::string result = num2str(hour) + "点";
        if (minute.find_first_not_of('0') != std::string::npos) {
            if (std::stoi(minute) == 30) {
                result += "半";
            } else {
                result += time_num2str(minute) + "分";
            }
        }
        if (!second.empty() && second.find_first_not_of('0') != std::string::npos) {
            result += time_num2str(second) + "秒";
        }
        return result;
    }

    void init_quantifiers() {
        static const std::vector<std::string> base_quantifiers = {
            "处", "台", "架", "枚", "趟", "幅", "平", "方", "堵", "间", "床", "株", "批", "项", "例", "列",
            "篇", "栋", "注", "亩", "封", "艘", "把", "目", "套", "段", "人", "所", "朵", "匹", "张", "座",
            "回", "场", "尾", "条", "个", "首", "阙", "阵", "网", "炮", "顶", "丘", "棵", "只", "支", "袭",
            "辆", "挑", "担", "颗", "壳", "窠", "曲", "墙", "群", "腔", "砣", "客", "贯", "扎", "捆", "刀",
            "令", "打", "手", "罗", "坡", "山", "岭", "江", "溪", "钟", "队", "单", "双", "对", "出", "口",
            "头", "脚", "板", "跳", "枝", "件", "贴", "针", "线", "管", "名", "位", "身", "堂", "课", "本",
            "页", "家", "户", "层", "丝", "毫", "厘", "分", "钱", "两", "斤", "担", "铢", "石", "钧", "锱",
            "忽", "千克", "毫克", "微克", "公分", "寸", "尺", "丈", "里", "寻", "常", "铺", "程", "千米",
            "分米", "厘米", "毫米", "微米", "米", "撮", "勺", "合", "升", "斗", "盘", "碗", "碟", "叠", "桶",
            "笼", "盆", "盒", "杯", "斛", "锅", "簋", "篮", "罐", "瓶", "壶", "卮", "盏", "箩", "箱", "煲",
            "啖", "袋", "钵", "年", "月", "日", "季", "刻", "时", "周", "天", "秒", "小时", "旬", "纪", "岁",
            "世", "更", "夜", "春", "夏", "秋", "冬", "代", "伏", "辈", "丸", "泡", "粒", "幢", "堆", "根",
            "道", "面", "片", "块", "元", "角", "毛",
            "亿美元", "千万元", "百万元", "万元", "千元", "百元", "美元",
            "亿吨", "千万吨", "百万吨", "万吨", "千吨", "百吨", "十吨", "吨",
            "亿块", "千万块", "百万块", "万块", "千块", "百块",
            "亿", "千万", "百万", "万", "千", "百"
        };
        sorted_quantifiers = base_quantifiers;
        std::sort(sorted_quantifiers.begin(), sorted_quantifiers.end(),
            [](const std::string& a, const std::string& b) {
                if (a.size() != b.size()) return a.size() > b.size();
                return a < b;
            });
    }

public:
    TextNormalizer() {
        std::u32string simp = utf8_to_utf32(SIMPLIFIED_CHARS);
        std::u32string trad = utf8_to_utf32(TRADITIONAL_CHARS);
        for (size_t i = 0; i < simp.size() && i < trad.size(); ++i) {
            t2s_map[trad[i]] = simp[i];
        }

        std::u32string d_u32 = utf8_to_utf32("零一二三四五六七八九");
        for (int i = 0; i < 10; ++i) {
            digits_map['0' + i] = utf32_char_to_utf8(d_u32[i]);
        }

        units = {
            {1, "十"},
            {2, "百"},
            {3, "千"},
            {4, "万"},
            {8, "亿"}
        };

        init_quantifiers();
    }

    std::u32string to_simplified(const std::u32string& text) const {
        std::u32string result;
        result.reserve(text.size());
        for (char32_t cp : text) {
            auto it = t2s_map.find(cp);
            result.push_back(it != t2s_map.end() ? it->second : cp);
        }
        return result;
    }

    std::u32string fullwidth_to_halfwidth(const std::u32string& text) const {
        std::u32string result;
        result.reserve(text.size());
        for (char32_t cp : text) {
            if (cp == 0x3000) {
                result.push_back(0x0020);
            } else if (cp >= 0xFF01 && cp <= 0xFF5E) {
                result.push_back(cp - 0xFEE0);
            } else {
                result.push_back(cp);
            }
        }
        return result;
    }

    std::u32string fullwidth_to_halfwidth_alnum_space(const std::u32string& text) const {
        std::u32string result;
        result.reserve(text.size());
        for (char32_t cp : text) {
            if (cp == 0x3000) {
                result.push_back(0x0020);
            } else if ((cp >= 0xFF10 && cp <= 0xFF19) ||
                       (cp >= 0xFF21 && cp <= 0xFF3A) ||
                       (cp >= 0xFF41 && cp <= 0xFF5A)) {
                result.push_back(cp - 0xFEE0);
            } else {
                result.push_back(cp);
            }
        }
        return result;
    }

    std::string verbalize_digit(const std::string& num_str, bool alt_one = false) const {
        std::string result;
        for (char c : num_str) {
            if (c >= '0' && c <= '9') {
                const std::string& digit = digits_map.at(c);
                if (alt_one && digit == "一") {
                    result += "幺";
                } else {
                    result += digit;
                }
            }
        }
        return result;
    }

    std::vector<std::string> get_cardinal_value(const std::string& num_str, bool use_zero = true) const {
        size_t first_non_zero = num_str.find_first_not_of('0');
        if (first_non_zero == std::string::npos) {
            return {};
        }
        std::string stripped = num_str.substr(first_non_zero);
        if (stripped.size() == 1) {
            if (use_zero && stripped.size() < num_str.size()) {
                return {digits_map.at('0'), digits_map.at(stripped[0])};
            }
            return {digits_map.at(stripped[0])};
        }

        int largest_unit = 0;
        std::string largest_unit_str;
        for (auto it = units.rbegin(); it != units.rend(); ++it) {
            if (it->first < static_cast<int>(stripped.size())) {
                largest_unit = it->first;
                largest_unit_str = it->second;
                break;
            }
        }

        std::string first_part = num_str.substr(0, num_str.size() - largest_unit);
        std::string second_part = num_str.substr(num_str.size() - largest_unit);

        std::vector<std::string> result = get_cardinal_value(first_part, true);
        std::vector<std::string> second_val = get_cardinal_value(second_part, true);
        result.push_back(largest_unit_str);
        result.insert(result.end(), second_val.begin(), second_val.end());
        return result;
    }

    std::string verbalize_cardinal(const std::string& num_str) const {
        if (num_str.empty()) return "";
        size_t first_non_zero = num_str.find_first_not_of('0');
        if (first_non_zero == std::string::npos) {
            return digits_map.at('0');
        }
        std::string stripped = num_str.substr(first_non_zero);
        std::vector<std::string> result_symbols = get_cardinal_value(stripped, true);
        if (result_symbols.size() >= 2 && result_symbols[0] == "一" && result_symbols[1] == "十") {
            result_symbols.erase(result_symbols.begin());
        }
        std::string result;
        for (const auto& sym : result_symbols) {
            result += sym;
        }
        return result;
    }

    std::string num2str(const std::string& num_str) const {
        if (num_str.empty()) return "";
        size_t dot_pos = num_str.find('.');
        std::string integer;
        std::string decimal;
        if (dot_pos == std::string::npos) {
            integer = num_str;
        } else {
            integer = num_str.substr(0, dot_pos);
            decimal = num_str.substr(dot_pos + 1);
        }

        std::string result = verbalize_cardinal(integer);

        if (!decimal.empty()) {
            const bool had_trailing_zero = (decimal.back() == '0');
            while (!decimal.empty() && decimal.back() == '0') {
                decimal.pop_back();
            }
            if (had_trailing_zero) {
                decimal.push_back('0');
            }
            if (!decimal.empty()) {
                if (result.empty()) result = "零";
                result += "点" + verbalize_digit(decimal);
            }
        }

        return result;
    }

    std::string normalize_sentence(const std::string& sentence_utf8, bool is_cantonese = false) const {
        // Stage 0: traditional->simplified, fullwidth alnum/space->halfwidth, strip spaces & zh._split chars
        std::u32string text_u32 = utf8_to_utf32(sentence_utf8);
        text_u32 = to_simplified(text_u32);
        text_u32 = fullwidth_to_halfwidth_alnum_space(text_u32);

        std::u32string stage0_u32;
        stage0_u32.reserve(text_u32.size());
        for (char32_t cp : text_u32) {
            if (cp == U' ' || cp == U'《' || cp == U'》' || cp == U'【' || cp == U'】' ||
                cp == U'<' || cp == U'>' || cp == U'{' || cp == U'}' || cp == U'(' || cp == U')' ||
                cp == U'（' || cp == U'）' || cp == U'#' || cp == U'&' || cp == U'@' ||
                cp == U'“' || cp == U'”' || cp == U'^' || cp == U'_' || cp == U'|' || cp == U'\\') {
                continue;
            }
            stage0_u32.push_back(cp);
        }
        std::string text = utf32_to_utf8(stage0_u32);
        replace_all(text, "——", "");

        // Stage 1: Chronology (Dates & Times)
        static const std::regex re_date(
            R"((\d{4}|\d{2})年((0?[1-9]|1[0-2])月)?((0?[1-9]|[12][0-9]|30|31)(日|号))?)"
        );
        text = regex_replace_fn(text, re_date, [&](const std::smatch& m, const std::string&) {
            std::string res = verbalize_digit(m[1].str()) + "年";
            if (m[3].matched && !m[3].str().empty()) {
                res += verbalize_cardinal(m[3].str()) + "月";
            }
            if (m[5].matched && !m[5].str().empty()) {
                res += verbalize_cardinal(m[5].str()) + m[6].str();
            }
            return res;
        });

        static const std::regex re_date2(R"((\d{4})([- /.])(0[1-9]|1[012])\2(0[1-9]|[12][0-9]|3[01]))");
        text = regex_replace_fn(text, re_date2, [&](const std::smatch& m, const std::string&) {
            return verbalize_digit(m[1].str()) + "年" +
                   verbalize_cardinal(m[3].str()) + "月" +
                   verbalize_cardinal(m[4].str()) + "日";
        });

        static const std::regex re_time_range(
            R"(([0-1]?[0-9]|2[0-3]):([0-5][0-9])(:([0-5][0-9]))?(~|-)([0-1]?[0-9]|2[0-3]):([0-5][0-9])(:([0-5][0-9]))?)"
        );
        text = regex_replace_fn(text, re_time_range, [&](const std::smatch& m, const std::string&) {
            return format_time_part(m[1].str(), m[2].str(), m[4].str()) + "至" +
                   format_time_part(m[6].str(), m[7].str(), m[9].str());
        });

        static const std::regex re_time(R"(([0-1]?[0-9]|2[0-3]):([0-5][0-9])(:([0-5][0-9]))?)");
        text = regex_replace_fn(text, re_time, [&](const std::smatch& m, const std::string&) {
            return format_time_part(m[1].str(), m[2].str(), m[4].str());
        });

        // Stage 2: Unit ranges, temperature, measures
        static const std::regex re_to_range(
            R"((-?(?:\d+(?:\.\d+)?|\.\d+))(%|°C|℃|度|摄氏度|cm2|cm²|cm3|cm³|cm|db|ds|kg|km|m2|m²|m³|m3|ml|m|mm|s)~(-?(?:\d+(?:\.\d+)?|\.\d+))(%|°C|℃|度|摄氏度|cm2|cm²|cm3|cm³|cm|db|ds|kg|km|m2|m²|m³|m3|ml|m|mm|s))"
        );
        text = regex_replace_fn(text, re_to_range, [&](const std::smatch& m, const std::string&) {
            std::string full = m[0].str();
            replace_all(full, "~", "至");
            return full;
        });

        static const std::regex re_temperature(R"((-?)(\d+(?:\.\d+)?)(°C|℃|度|摄氏度))");
        text = regex_replace_fn(text, re_temperature, [&](const std::smatch& m, const std::string&) {
            std::string sign = m[1].str().empty() ? "" : "零下";
            std::string temp = num2str(m[2].str());
            std::string unit = (m[3].str() == "摄氏度") ? "摄氏度" : "度";
            return sign + temp + unit;
        });

        static const std::vector<std::pair<std::string, std::string>> multi_measures = {
            {"cm2", "平方厘米"}, {"cm²", "平方厘米"},
            {"cm3", "立方厘米"}, {"cm³", "立方厘米"},
            {"cm", "厘米"},
            {"db", "分贝"}, {"ds", "毫秒"},
            {"kg", "千克"}, {"km", "千米"},
            {"m2", "平方米"}, {"m²", "平方米"},
            {"m³", "立方米"}, {"m3", "立方米"},
            {"ml", "毫升"}, {"mm", "毫米"}
        };
        for (const auto& kv : multi_measures) {
            replace_all(text, kv.first, kv.second);
        }
        // Replace single-letter m and s matching upstream measure_dict order (after multi-char units)
        replace_all(text, "m", "米");
        replace_all(text, "s", "秒");

        // Stage 3: Math (ASMD, powers), fractions, percentages
        static const std::regex re_asmd(
            R"(((-?(?:\d+(?:\.\d+)?|\.\d+)|[A-Za-z])(?:⁰|¹|²|³|⁴|⁵|⁶|⁷|⁸|⁹|ˣ|ʸ|ⁿ)*)([+\-×÷=])((-?(?:\d+(?:\.\d+)?|\.\d+)|[A-Za-z])(?:⁰|¹|²|³|⁴|⁵|⁶|⁷|⁸|⁹|ˣ|ʸ|ⁿ)*))"
        );
        while (std::regex_search(text, re_asmd)) {
            std::smatch m;
            std::regex_search(text, m, re_asmd);
            std::string op = m[3].str();
            std::string op_zh;
            if (op == "+") op_zh = "加";
            else if (op == "-") op_zh = "减";
            else if (op == "×") op_zh = "乘";
            else if (op == "÷") op_zh = "除";
            else op_zh = "等于";
            std::string replacement = m[1].str() + op_zh + m[4].str();
            text.replace(static_cast<size_t>(m.position()), static_cast<size_t>(m.length()), replacement);
        }

        // RE_POWER via UTF-32 scan
        {
            static const std::unordered_map<char32_t, char32_t> power_map = {
                {U'⁰', U'0'}, {U'¹', U'1'}, {U'²', U'2'}, {U'³', U'3'}, {U'⁴', U'4'},
                {U'⁵', U'5'}, {U'⁶', U'6'}, {U'⁷', U'7'}, {U'⁸', U'8'}, {U'⁹', U'9'},
                {U'ˣ', U'x'}, {U'ʸ', U'y'}, {U'ⁿ', U'n'}
            };
            std::u32string u32 = utf8_to_utf32(text);
            std::u32string out_u32;
            out_u32.reserve(u32.size());
            for (size_t i = 0; i < u32.size();) {
                if (power_map.find(u32[i]) != power_map.end()) {
                    out_u32 += U"的";
                    while (i < u32.size()) {
                        auto it = power_map.find(u32[i]);
                        if (it == power_map.end()) break;
                        out_u32.push_back(it->second);
                        ++i;
                    }
                    out_u32 += U"次方";
                } else {
                    out_u32.push_back(u32[i]);
                    ++i;
                }
            }
            text = utf32_to_utf8(out_u32);
        }

        static const std::regex re_frac(R"((-?)(\d+)/(\d+))");
        text = regex_replace_fn(text, re_frac, [&](const std::smatch& m, const std::string&) {
            std::string sign = m[1].str().empty() ? "" : "负";
            return sign + num2str(m[3].str()) + "分之" + num2str(m[2].str());
        });

        static const std::regex re_percent(R"((-?)(\d+(?:\.\d+)?)%)");
        text = regex_replace_fn(text, re_percent, [&](const std::smatch& m, const std::string&) {
            std::string sign = m[1].str().empty() ? "" : "负";
            return sign + "百分之" + num2str(m[2].str());
        });

        // Stage 4: Phones
        auto phone2str = [&](std::string phone_string, bool mobile) {
            std::vector<std::string> parts;
            if (mobile) {
                if (!phone_string.empty() && phone_string.front() == '+') phone_string.erase(phone_string.begin());
                if (!phone_string.empty() && phone_string.back() == '+') phone_string.pop_back();
                std::string cur;
                for (char c : phone_string) {
                    if (std::isspace(static_cast<unsigned char>(c))) {
                        if (!cur.empty()) {
                            parts.push_back(verbalize_digit(cur, true));
                            cur.clear();
                        }
                    } else {
                        cur.push_back(c);
                    }
                }
                if (!cur.empty()) parts.push_back(verbalize_digit(cur, true));
            } else {
                size_t start = 0;
                while (start <= phone_string.size()) {
                    size_t dash = phone_string.find('-', start);
                    std::string part = (dash == std::string::npos)
                        ? phone_string.substr(start)
                        : phone_string.substr(start, dash - start);
                    parts.push_back(verbalize_digit(part, true));
                    if (dash == std::string::npos) break;
                    start = dash + 1;
                }
            }
            std::string joined;
            for (size_t i = 0; i < parts.size(); ++i) {
                if (i > 0) joined += "，";
                joined += parts[i];
            }
            return joined;
        };

        auto is_digit_at = [](const std::string& s, size_t idx) {
            return idx < s.size() && s[idx] >= '0' && s[idx] <= '9';
        };

        static const std::regex re_mobile(R"((\+?86 ?)?1([38]\d|5[0-35-9]|7[678]|9[89])\d{8})");
        text = regex_replace_fn(text, re_mobile, [&](const std::smatch& m, const std::string& src) {
            const size_t pos = static_cast<size_t>(m.position());
            const size_t end = pos + static_cast<size_t>(m.length());
            if ((pos > 0 && is_digit_at(src, pos - 1)) || is_digit_at(src, end)) {
                return m[0].str();
            }
            return phone2str(m[0].str(), true);
        });

        static const std::regex re_telephone(R"((0(10|2[1-3]|[3-9]\d{2})-?)?[1-9]\d{6,7})");
        text = regex_replace_fn(text, re_telephone, [&](const std::smatch& m, const std::string& src) {
            const size_t pos = static_cast<size_t>(m.position());
            const size_t end = pos + static_cast<size_t>(m.length());
            if ((pos > 0 && is_digit_at(src, pos - 1)) || is_digit_at(src, end)) {
                return m[0].str();
            }
            return phone2str(m[0].str(), false);
        });

        static const std::regex re_national(R"(400-?\d{3}-?\d{4})");
        text = regex_replace_fn(text, re_national, [&](const std::smatch& m, const std::string&) {
            return phone2str(m[0].str(), false);
        });

        // Stage 5: Ranges, negative integers, versions, decimals, quantifiers, default codes, fallback numbers
        auto is_range_boundary_op = [](const std::string& s, size_t idx, bool before) -> bool {
            if (idx >= s.size()) return false;
            char c = s[idx];
            if ((c >= '0' && c <= '9') || c == '+' || c == '-' || c == '=') return true;
            if (before) {
                if (idx >= 1) {
                    const std::string two = s.substr(idx - 1, 2);
                    if (two == "×" || two == "÷") return true;
                }
            } else {
                if (s.compare(idx, 2, "×") == 0 || s.compare(idx, 2, "÷") == 0) return true;
            }
            return false;
        };

        static const std::regex re_range(R"((-?\d+(?:\.\d+)?)[-~](-?\d+(?:\.\d+)?))");
        text = regex_replace_fn(text, re_range, [&](const std::smatch& m, const std::string& src) {
            const size_t pos = static_cast<size_t>(m.position());
            const size_t end = pos + static_cast<size_t>(m.length());
            if ((pos > 0 && is_range_boundary_op(src, pos - 1, true)) || is_range_boundary_op(src, end, false)) {
                return m[0].str();
            }
            auto conv = [&](const std::string& s) {
                if (!s.empty() && s[0] == '-') return std::string("负") + num2str(s.substr(1));
                return num2str(s);
            };
            return conv(m[1].str()) + "到" + conv(m[2].str());
        });

        static const std::regex re_neg_int(R"(-(\d+))");
        text = regex_replace_fn(text, re_neg_int, [&](const std::smatch& m, const std::string&) {
            return std::string("负") + num2str(m[1].str());
        });

        static const std::regex re_version(R"((\d+(?:\.\d+){2,}))");
        text = regex_replace_fn(text, re_version, [&](const std::smatch& m, const std::string&) {
            std::string res;
            for (char c : m[1].str()) {
                if (c == '.') res += "点";
                else res += num2str(std::string(1, c));
            }
            return res;
        });

        static const std::regex re_decimal(R"((-?\d+\.\d+)|(\.\d+))");
        text = regex_replace_fn(text, re_decimal, [&](const std::smatch& m, const std::string&) {
            std::string s = m[0].str();
            if (!s.empty() && s[0] == '-') return std::string("负") + num2str(s.substr(1));
            return num2str(s);
        });

        // Positive quantifiers: (\d+)([多余几+])?<quantifier>
        {
            std::string q_out;
            size_t pos = 0;
            while (pos < text.size()) {
                if (text[pos] >= '0' && text[pos] <= '9') {
                    size_t num_end = pos;
                    while (num_end < text.size() && text[num_end] >= '0' && text[num_end] <= '9') {
                        ++num_end;
                    }
                    std::string num_part = text.substr(pos, num_end - pos);
                    std::string approx;
                    size_t after_approx = num_end;
                    if (after_approx < text.size()) {
                        if (text[after_approx] == '+') {
                            approx = "多";
                            after_approx += 1;
                        } else if (text.compare(after_approx, 3, "多") == 0 ||
                                   text.compare(after_approx, 3, "余") == 0 ||
                                   text.compare(after_approx, 3, "几") == 0) {
                            approx = text.substr(after_approx, 3);
                            after_approx += 3;
                        }
                    }
                    std::string matched_q;
                    for (const auto& q : sorted_quantifiers) {
                        if (text.compare(after_approx, q.size(), q) == 0) {
                            matched_q = q;
                            break;
                        }
                    }
                    if (!matched_q.empty()) {
                        std::string spoken = num2str(num_part);
                        if (spoken == "二") spoken = "两";
                        q_out += spoken + approx + matched_q;
                        pos = after_approx + matched_q.size();
                        continue;
                    }
                }
                q_out.push_back(text[pos]);
                ++pos;
            }
            text = std::move(q_out);
        }

        static const std::regex re_default_num(R"(\d{3,})");
        text = regex_replace_fn(text, re_default_num, [&](const std::smatch& m, const std::string&) {
            return verbalize_digit(m[0].str(), true);
        });

        static const std::regex re_number(R"((-?\d+(?:\.\d+)?)|(\.\d+))");
        text = regex_replace_fn(text, re_number, [&](const std::smatch& m, const std::string&) {
            std::string s = m[0].str();
            if (!s.empty() && s[0] == '-') return std::string("负") + num2str(s.substr(1));
            return num2str(s);
        });

        // Stage 6: _post_replace + chinese2.replace_punctuation + replace_consecutive_punctuation
        replace_all(text, "/", "每");

        static const std::vector<std::pair<std::string, std::string>> greek_and_symbols = {
            {"①", "一"}, {"②", "二"}, {"③", "三"}, {"④", "四"}, {"⑤", "五"},
            {"⑥", "六"}, {"⑦", "七"}, {"⑧", "八"}, {"⑨", "九"}, {"⑩", "十"},
            {"α", "阿尔法"}, {"β", "贝塔"}, {"γ", "伽玛"}, {"Γ", "伽玛"},
            {"δ", "德尔塔"}, {"Δ", "德尔塔"}, {"ε", "艾普西龙"}, {"ζ", "捷塔"},
            {"η", "依塔"}, {"θ", "西塔"}, {"Θ", "西塔"}, {"ι", "艾欧塔"},
            {"κ", "喀帕"}, {"λ", "拉姆达"}, {"Λ", "拉姆达"}, {"μ", "缪"},
            {"ν", "拗"}, {"ξ", "克西"}, {"Ξ", "克西"}, {"ο", "欧米克伦"},
            {"π", "派"}, {"Π", "派"}, {"ρ", "肉"}, {"ς", "西格玛"},
            {"Σ", "西格玛"}, {"σ", "西格玛"}, {"τ", "套"}, {"υ", "宇普西龙"},
            {"φ", "服艾"}, {"Φ", "服艾"}, {"χ", "器"}, {"ψ", "普赛"},
            {"Ψ", "普赛"}, {"ω", "欧米伽"}, {"Ω", "欧米伽"},
            {"+", "加"}, {"-", "减"}, {"×", "乘"}, {"÷", "除"}, {"=", "等"}
        };
        for (const auto& pair : greek_and_symbols) {
            replace_all(text, pair.first, pair.second);
        }

        // Strip special chars matching _post_replace, map 嗯->恩 / 呣->母, ellipsis & punctuation map
        if (!is_cantonese) {
            replace_all(text, "嗯", "恩");
            replace_all(text, "呣", "母");
        }
        replace_all(text, "...", "…");
        replace_all(text, "……", "…");

        std::u32string final_u32 = utf8_to_utf32(text);
        std::u32string mapped_u32;
        mapped_u32.reserve(final_u32.size());

        static const std::unordered_map<char32_t, char32_t> rep_punc = {
            {U'：', U','}, {U'；', U','}, {U'，', U','}, {U'。', U'.'},
            {U'！', U'!'}, {U'？', U'?'}, {U'\n', U'.'}, {U'·', U','},
            {U'、', U','}, {U'$', U'.'}, {U'/', U','}, {U'—', U'-'},
            {U'~', U'…'}, {U'～', U'…'}
        };

        for (char32_t cp : final_u32) {
            if (!is_cantonese &&
                (cp == U'-' || cp == U'—' || cp == U'<' || cp == U'=' || cp == U'>' ||
                 cp == U'{' || cp == U'}' || cp == U'#' || cp == U'&' || cp == U'@' ||
                 cp == U'^' || cp == U'_' || cp == U'|' || cp == U'\\' || cp == 0x2502)) {
                continue;
            }
            if (cp == U'《' || cp == U'》' || cp == U'【' || cp == U'】' ||
                cp == U'(' || cp == U')' || cp == U'（' || cp == U'）' ||
                cp == U'“' || cp == U'”') {
                continue;
            }
            if (is_cantonese && (cp == U'—' || cp == U'～' || cp == U'~')) {
                cp = U'-';
            } else {
                auto pit = rep_punc.find(cp);
                if (pit != rep_punc.end()) {
                    cp = pit->second;
                }
            }
            // Strict whitelist matching chinese2.py / cantonese.py: [\u4e00-\u9fa5!?,.\-…]
            if ((cp >= 0x4E00 && cp <= 0x9FA5) ||
                cp == U'!' || cp == U'?' || cp == U',' || cp == U'.' || cp == U'-' || cp == U'…') {
                mapped_u32.push_back(cp);
            }
        }

        // Collapse consecutive punctuation matching chinese2.replace_consecutive_punctuation
        static const std::unordered_set<char32_t> consec_puncs = {
            U'!', U'?', U'…', U',', U'.', U'-'
        };
        std::u32string collapsed_u32;
        collapsed_u32.reserve(mapped_u32.size());
        for (size_t i = 0; i < mapped_u32.size();) {
            char32_t cp = mapped_u32[i];
            collapsed_u32.push_back(cp);
            if (consec_puncs.find(cp) != consec_puncs.end()) {
                size_t j = i + 1;
                while (j < mapped_u32.size() && consec_puncs.find(mapped_u32[j]) != consec_puncs.end()) {
                    ++j;
                }
                i = j;
            } else {
                ++i;
            }
        }

        return utf32_to_utf8(collapsed_u32);
    }
};

} // namespace phonemizer
