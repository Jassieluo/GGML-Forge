#include "cantonese_g2p.h"
#include "text_normalizer.hpp"
#include "utf8_utils.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace phonemizer {

namespace {

bool is_cantonese_punct_cp(char32_t cp) {
    return cp == U'!' || cp == U'?' || cp == U'…' || cp == U',' || cp == U'.' || cp == U'-';
}

const std::vector<std::string>& cantonese_initials() {
    static const std::vector<std::string> kInitials = {
        "aa", "aai", "aak", "aap", "aat", "aau", "ai", "au", "ap", "at", "ak", "a",
        "p", "b", "e", "ts", "t", "dz", "d", "kw", "k", "gw", "g", "f", "h", "l",
        "m", "ng", "n", "s", "y", "w", "c", "z", "j",
        "ong", "on", "ou", "oi", "ok", "o", "uk", "ung",
        "sp", "spl", "spn", "sil"
    };
    return kInitials;
}

std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream iss(s);
    std::string tok;
    while (iss >> tok) {
        out.push_back(tok);
    }
    return out;
}

} // namespace

bool CantoneseG2P::load(const std::string& dict_path) {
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
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;
        std::u32string key = utf8_to_utf32(line.substr(0, tab));
        std::vector<std::string> syls = split_ws(line.substr(tab + 1));
        if (key.empty() || syls.empty()) continue;
        max_key_len_ = std::max(max_key_len_, key.size());
        dict_.emplace(std::move(key), std::move(syls));
    }
    return !dict_.empty();
}

CantoneseG2PResult CantoneseG2P::process(
    const std::string& text,
    const TextNormalizer& normalizer,
    const std::unordered_set<std::string>& symbols
) const {
    CantoneseG2PResult res;
    res.norm_text = normalizer.normalize_sentence(text, /*is_cantonese=*/true);
    const std::u32string u32 = utf8_to_utf32(res.norm_text);
    if (u32.empty()) {
        return res;
    }

    std::vector<std::string> syllables;
    syllables.reserve(u32.size());

    size_t i = 0;
    while (i < u32.size()) {
        if (is_cantonese_punct_cp(u32[i])) {
            syllables.push_back(utf32_char_to_utf8(u32[i]));
            ++i;
            continue;
        }

        bool matched = false;
        const size_t max_l = std::min(max_key_len_, u32.size() - i);
        for (size_t l = max_l; l >= 1; --l) {
            auto it = dict_.find(u32.substr(i, l));
            if (it != dict_.end()) {
                for (const auto& s : it->second) {
                    syllables.push_back(s);
                }
                i += l;
                matched = true;
                break;
            }
        }
        if (!matched) {
            syllables.push_back("_");
            ++i;
        }
    }

    const auto& initials = cantonese_initials();
    res.phones.reserve(syllables.size() * 2);
    res.word2ph.reserve(syllables.size());

    for (const std::string& syl : syllables) {
        if (syl.empty()) {
            res.phones.push_back("UNK");
            res.word2ph.push_back(1);
            continue;
        }
        if (syl == "!" || syl == "?" || syl == "…" || syl == "," || syl == "." || syl == "-") {
            res.phones.push_back(symbols.count(syl) ? syl : "UNK");
            res.word2ph.push_back(1);
            continue;
        }
        if (syl == "_") {
            const std::string p = "Y_";
            res.phones.push_back(symbols.count(p) ? p : "UNK");
            res.word2ph.push_back(1);
            continue;
        }

        int tone = 0;
        std::string body = syl;
        if (syl.back() >= '1' && syl.back() <= '6') {
            tone = syl.back() - '0';
            body = syl.substr(0, syl.size() - 1);
        }

        std::string ph_init;
        std::string ph_fin;
        bool found_initial = false;
        for (const std::string& initial : initials) {
            if (body.size() >= initial.size() && body.compare(0, initial.size(), initial) == 0) {
                if (body.compare(0, 3, "nga") == 0) {
                    ph_init = body.substr(0, 2);
                    ph_fin = (body.size() > 2) ? body.substr(2) : body.substr(body.size() - 1);
                } else {
                    ph_init = initial;
                    ph_fin = (body.size() > initial.size())
                        ? body.substr(initial.size())
                        : std::string(1, initial.back());
                }
                found_initial = true;
                break;
            }
        }

        if (!found_initial) {
            std::string p = "Y" + syl;
            res.phones.push_back(symbols.count(p) ? p : "UNK");
            res.word2ph.push_back(1);
            continue;
        }

        std::string out_init = "Y" + ph_init;
        std::string out_fin = "Y" + ph_fin + (tone > 0 ? std::to_string(tone) : "");
        res.phones.push_back(symbols.count(out_init) ? out_init : "UNK");
        res.phones.push_back(symbols.count(out_fin) ? out_fin : "UNK");
        res.word2ph.push_back(2);
    }

    return res;
}

} // namespace phonemizer
