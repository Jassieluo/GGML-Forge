#include "providers/gpt_sovits/frontend/phonemizer.h"
#include "providers/gpt_sovits/frontend/cantonese_g2p.h"
#include "providers/gpt_sovits/frontend/japanese_g2p.h"
#include "providers/gpt_sovits/frontend/korean_g2p.h"
#include "providers/gpt_sovits/models/g2p_en/g2p_en.h"
#include "providers/gpt_sovits/models/g2pw/g2pw.h"
#include "nn/core/workspace.h"
#include "cppjieba/Jieba.hpp"
#include "ggml-backend.h"
#include "ops/ops.h"
#include "symbols.h"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <regex>
#include <sstream>

namespace ggml_ops_ext::cpu { void register_backend(); }

namespace phonemizer {

namespace {

std::once_flag g_frontend_backend_init_flag;

void ensure_cpu_backend_registered() {
    std::call_once(g_frontend_backend_init_flag, []() {
        if (ggml_backend_reg_count() == 0) {
            ggml_backend_load_all();
        }
        ggml_ops_ext::cpu::register_backend();
    });
}

bool is_title_case_ascii(const std::string& word) {
    bool seen_alpha = false;
    for (unsigned char ch : word) {
        if (!std::isalpha(ch)) continue;
        if (!seen_alpha) {
            if (!std::isupper(ch)) return false;
            seen_alpha = true;
        } else if (std::isupper(ch)) {
            return false;
        }
    }
    return seen_alpha;
}

std::string trim_ascii(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(start, end - start);
}

std::string normalize_pinyin_syllable(std::string py) {
    size_t pos = 0;
    while ((pos = py.find("u:", pos)) != std::string::npos) {
        py.replace(pos, 2, "v");
        pos += 1;
    }
    if (!py.empty() && (py.back() < '1' || py.back() > '5')) {
        py.push_back('5');
    }
    return py;
}

} // namespace

Phonemizer::Phonemizer(
    const std::string& dict_dir,
    const std::string& g2p_en_model_path,
    const std::string& g2pw_model_path
) {
    // 1. Initialize cppjieba
    jieba = std::make_unique<cppjieba::Jieba>(
        dict_dir + "/jieba.dict.utf8",
        dict_dir + "/hmm_model.utf8",
        dict_dir + "/user.dict.utf8",
        dict_dir + "/idf.utf8",
        dict_dir + "/stop_words.utf8"
    );

    // 2. Initialize TextNormalizer and ToneSandhi
    normalizer = std::make_unique<TextNormalizer>();
    tone_modifier = std::make_unique<ToneSandhi>();

    // 3. Load dictionaries & frontend neural models
    load_pinyin_dicts(dict_dir);
    load_opencpop_strict(dict_dir);
    set_symbol_version(2);
    load_chinese_g2pw(dict_dir, g2pw_model_path);
    load_english_dict(dict_dir);
    load_english_models(dict_dir, g2p_en_model_path);

    cantonese_g2p_ = std::make_unique<CantoneseG2P>();
    if (!cantonese_g2p_->load(dict_dir + "/jyutping_dict.txt")) {
        std::cerr << "[Phonemizer] Warning: failed to load jyutping_dict.txt from " << dict_dir << "\n";
    }
    korean_g2p_ = std::make_unique<KoreanG2P>();
    if (!korean_g2p_->load(dict_dir + "/ko_idioms.txt", dict_dir + "/ko_table.csv")) {
        std::cerr << "[Phonemizer] Warning: failed to load ko_idioms.txt / ko_table.csv from " << dict_dir << "\n";
    }
    japanese_g2p_ = std::make_unique<JapaneseG2P>();
    if (!japanese_g2p_->load(dict_dir + "/ja_dict.txt")) {
        std::cerr << "[Phonemizer] Warning: failed to load ja_dict.txt from " << dict_dir << "\n";
    }

    // 4. Connect ToneSandhi with pinyin maps
    tone_modifier->init(&phrase_pinyin_map, &single_pinyin_map);

    // 5. Setup Erhua word lists
    must_erhua = {U"小院儿", U"胡同儿", U"范儿", U"老汉儿", U"撒欢儿", U"寻老礼儿", U"妥妥儿", U"媳妇儿"};
    not_erhua = {
        U"虐儿", U"为儿", U"护儿", U"瞒儿", U"救儿", U"替儿", U"有儿", U"一儿", U"我儿", U"俺儿",
        U"妻儿", U"拐儿", U"聋儿", U"乞儿", U"患儿", U"幼儿", U"孤儿", U"婴儿", U"婴幼儿", U"连体儿",
        U"脑瘫儿", U"流浪儿", U"体弱儿", U"混血儿", U"蜜雪儿", U"舫儿", U"祖儿", U"美儿", U"应采儿", U"可儿",
        U"侄儿", U"孙儿", U"侄孙儿", U"女儿", U"男儿", U"红孩儿", U"花儿", U"虫儿", U"马儿", U"鸟儿",
        U"猪儿", U"猫儿", U"狗儿", U"少儿"
    };
}

Phonemizer::~Phonemizer() {
    g2p_en_runner_.reset();
    g2p_en_model_.reset();
    g2pw_runner_.reset();
    g2pw_model_.reset();
    frontend_cpu_workspace_.reset();
    if (frontend_cpu_backend_) {
        ggml_backend_free(frontend_cpu_backend_);
        frontend_cpu_backend_ = nullptr;
    }
    if (owns_ops_hook_) {
        ggml_ops_ext::release_ops_hook();
        owns_ops_hook_ = false;
    }
}

void Phonemizer::load_polyphonic_rep(const std::string& path, bool register_jieba_words) {
    if (!std::filesystem::exists(path)) return;
    std::ifstream in(path);
    if (!in.is_open()) return;

    std::string line;
    int phrase_count = 0;
    int single_count = 0;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;

        const std::string key = trim_ascii(line.substr(0, colon));
        if (key.empty()) continue;

        std::vector<std::string> pinyins;
        const std::string rhs = line.substr(colon + 1);
        for (size_t i = 0; i < rhs.size(); ++i) {
            if (rhs[i] == '\'' || rhs[i] == '"') {
                const char quote = rhs[i];
                size_t j = rhs.find(quote, i + 1);
                if (j == std::string::npos) break;
                std::string py = normalize_pinyin_syllable(trim_ascii(rhs.substr(i + 1, j - i - 1)));
                if (!py.empty()) {
                    pinyins.push_back(std::move(py));
                }
                i = j;
            }
        }
        if (pinyins.empty()) continue;

        const std::u32string key_u32 = utf8_to_utf32(key);
        if (key_u32.size() == 1) {
            single_pinyin_map[key_u32[0]] = pinyins;
            pp_dict_singles_[key_u32[0]] = std::move(pinyins);
            ++single_count;
        } else if (key_u32.size() > 1 && pinyins.size() == key_u32.size()) {
            phrase_pinyin_map[key] = pinyins;
            pp_dict_phrases_[key] = std::move(pinyins);
            if (register_jieba_words && jieba && !jieba->Find(key)) {
                jieba->InsertUserWord(key);
            }
            ++phrase_count;
        }
    }
    std::cout << "[Phonemizer] Loaded polyphonic overrides from: " << path
              << " (phrases=" << phrase_count << ", singles=" << single_count << ")" << std::endl;
}

void Phonemizer::load_pinyin_dicts(const std::string& dict_dir) {
    // Load single characters
    std::string single_path = dict_dir + "/pinyin_single.txt";
    std::ifstream sf(single_path);
    if (sf.is_open()) {
        std::string line;
        while (std::getline(sf, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            size_t tab_pos = line.find('\t');
            if (tab_pos != std::string::npos) {
                std::string char_utf8 = line.substr(0, tab_pos);
                std::string pinyins_str = line.substr(tab_pos + 1);
                
                std::u32string char_u32 = utf8_to_utf32(char_utf8);
                if (!char_u32.empty()) {
                     char32_t cp = char_u32[0];
                     std::vector<std::string> pinyins;
                     std::stringstream ss(pinyins_str);
                     std::string item;
                     while (std::getline(ss, item, ',')) {
                         pinyins.push_back(item);
                     }
                     single_pinyin_map[cp] = pinyins;
                }
            }
        }
        sf.close();
    } else {
        std::cerr << "Warning: Failed to load single character dict from: " << single_path << std::endl;
    }

    // Load phrases
    std::string phrase_path = dict_dir + "/pinyin_phrase.txt";
    std::ifstream pf(phrase_path);
    if (pf.is_open()) {
        std::string line;
        while (std::getline(pf, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            size_t tab_pos = line.find('\t');
            if (tab_pos != std::string::npos) {
                std::string phrase = line.substr(0, tab_pos);
                std::string pinyins_str = line.substr(tab_pos + 1);
                
                std::vector<std::string> pinyins;
                std::stringstream ss(pinyins_str);
                std::string item;
                while (std::getline(ss, item, ' ')) {
                    pinyins.push_back(item);
                }
                phrase_pinyin_map[phrase] = pinyins;
            }
        }
        pf.close();
    } else {
        std::cerr << "Warning: Failed to load phrase dict from: " << phrase_path << std::endl;
    }

    // Apply upstream G2PW polyphonic dictionaries (polyphonic.rep then polyphonic-fix.rep matches g2pw.py)
    // For dictionary-only fallback, polyphonic-fix.rep loads before polyphonic.rep; record pp_dict overrides too.
    load_polyphonic_rep(dict_dir + "/polyphonic.rep", true);
    load_polyphonic_rep(dict_dir + "/polyphonic-fix.rep", false);
}

void Phonemizer::load_chinese_g2pw(const std::string& dict_dir, const std::string& g2pw_model_path) {
    std::string resolved_model = g2pw_model_path;
    if (resolved_model.empty()) {
        const std::filesystem::path base = std::filesystem::u8path(dict_dir);
        const std::filesystem::path candidates[] = {
            base / ".." / ".." / "weights" / "g2pw" / "g2pw_q4_0.gguf",
            base / ".." / ".." / "weights" / "g2pw" / "g2pw_q8_0.gguf",
            base / ".." / ".." / "weights" / "g2pw" / "g2pw_f16.gguf",
            base / "g2pw_q4_0.gguf"
        };
        for (const auto& cand : candidates) {
            std::error_code ec;
            if (std::filesystem::exists(cand, ec)) {
                resolved_model = cand.lexically_normal().u8string();
                break;
            }
        }
    }
    if (resolved_model.empty() || !std::filesystem::exists(std::filesystem::u8path(resolved_model))) {
        return;
    }

    // 1. Load BERT vocab (exact 0-indexed line order matching bert_vocab.txt)
    {
        const std::string vocab_path = dict_dir + "/bert_vocab.txt";
        std::ifstream vf(vocab_path);
        if (!vf.is_open()) {
            std::cerr << "[Phonemizer] Warning: G2PW skipped because bert_vocab.txt could not open: "
                      << vocab_path << std::endl;
            return;
        }
        g2pw_bert_vocab_.clear();
        std::string line;
        int32_t idx = 0;
        while (std::getline(vf, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) {
                g2pw_bert_vocab_[line] = idx;
            }
            ++idx;
        }
    }

    // 2. Load G2PW monophonic table (optional but recommended for full upstream fidelity)
    {
        const std::string mono_path = dict_dir + "/g2pw_monophonic.txt";
        if (std::filesystem::exists(mono_path)) {
            std::ifstream mf(mono_path);
            std::string line;
            while (std::getline(mf, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                const size_t tab = line.find('\t');
                if (tab == std::string::npos) continue;
                const std::u32string ch = utf8_to_utf32(line.substr(0, tab));
                const std::string py = line.substr(tab + 1);
                if (!ch.empty() && !py.empty()) {
                    g2pw_monophonic_[ch[0]] = py;
                }
            }
        }
    }

    // 3. Load s2tw conversion table
    {
        const std::string s2tw_path = dict_dir + "/s2tw.txt";
        if (std::filesystem::exists(s2tw_path)) {
            std::ifstream sf(s2tw_path);
            std::string line;
            while (std::getline(sf, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                const size_t tab = line.find('\t');
                if (tab == std::string::npos) continue;
                const std::u32string src = utf8_to_utf32(line.substr(0, tab));
                const std::u32string dst = utf8_to_utf32(line.substr(tab + 1));
                if (!src.empty() && src.size() == dst.size()) {
                    s2tw_max_len_ = std::max(s2tw_max_len_, src.size());
                    s2tw_map_[src] = dst;
                }
            }
        }
    }

    // 4. Load GGML G2pWModel on shared frontend CPU backend
    ensure_cpu_backend_registered();
    if (!owns_ops_hook_) {
        ggml_ops_ext::acquire_ops_hook();
        owns_ops_hook_ = true;
    }
    if (!frontend_cpu_backend_) {
        frontend_cpu_backend_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    if (!frontend_cpu_backend_) return;
    if (!frontend_cpu_workspace_) {
        frontend_cpu_workspace_ = std::make_unique<nn::Workspace>(frontend_cpu_backend_);
    }

    auto model = std::make_unique<gpt_sovits::G2pWModel>();
    if (model->load(resolved_model, frontend_cpu_backend_)) {
        g2pw_model_ = std::move(model);
        g2pw_runner_ = std::make_unique<gpt_sovits::G2pWRunner>(
            *g2pw_model_, frontend_cpu_backend_, frontend_cpu_workspace_.get());
        std::cout << "[Phonemizer] Loaded GGML G2PW model: " << resolved_model << std::endl;
    } else {
        std::cerr << "[Phonemizer] Warning: Failed to load GGML G2PW model: " << resolved_model << std::endl;
    }
}

void Phonemizer::load_opencpop_strict(const std::string& dict_dir) {
    std::string path = dict_dir + "/opencpop-strict.txt";
    std::ifstream f(path);
    if (f.is_open()) {
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            size_t tab_pos = line.find('\t');
            if (tab_pos != std::string::npos) {
                std::string py = line.substr(0, tab_pos);
                std::string syms_str = line.substr(tab_pos + 1);
                
                size_t space_pos = syms_str.find(' ');
                if (space_pos != std::string::npos) {
                    std::string init = syms_str.substr(0, space_pos);
                    std::string fin = syms_str.substr(space_pos + 1);
                    pinyin_to_symbol_map[py] = {init, fin};
                }
            }
        }
        f.close();
    } else {
        std::cerr << "Warning: Failed to load opencpop-strict from: " << path << std::endl;
    }
}

void Phonemizer::load_symbols() {
    symbols.clear();
    const auto& syms = get_phone_symbols(version_);
    symbols.insert(syms.begin(), syms.end());
}

void Phonemizer::set_symbol_version(int version) {
    version_ = version;
    load_symbols();
}

void Phonemizer::load_english_dict(const std::string& dict_dir) {
    // Load cmudict.rep (optional, matching read_dict_new lines >= 57)
    {
        const std::string cmu_path = dict_dir + "/cmudict.rep";
        if (std::filesystem::exists(cmu_path)) {
            std::ifstream f(cmu_path);
            std::string line;
            int line_index = 1;
            int loaded = 0;
            while (std::getline(f, line)) {
                if (line_index++ < 57) continue;
                if (!line.empty() && line.back() == '\r') line.pop_back();
                size_t sep = line.find("  ");
                if (sep == std::string::npos) continue;
                std::string word = line.substr(0, sep);
                std::transform(word.begin(), word.end(), word.begin(), ::tolower);
                std::vector<std::string> phones;
                std::istringstream pss(line.substr(sep + 2));
                std::string ph;
                while (pss >> ph) {
                    phones.push_back(ph);
                }
                if (!phones.empty()) {
                    english_dict[word] = std::move(phones);
                    ++loaded;
                }
            }
            std::cout << "[Phonemizer] Loaded " << loaded << " entries from: " << cmu_path << std::endl;
        }
    }

    auto load_rep_file = [this](const std::string& path, bool overwrite) {
        std::ifstream f(path);
        if (!f.is_open()) {
            std::cerr << "[Phonemizer] Warning: Failed to load English dict from: " << path << std::endl;
            return;
        }
        std::string line;
        int loaded = 0;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == ';' || line[0] == '#') continue;

            size_t space_pos = line.find(' ');
            if (space_pos == std::string::npos) continue;

            std::string word = line.substr(0, space_pos);
            std::transform(word.begin(), word.end(), word.begin(), ::tolower);
            if (word.find('(') != std::string::npos) continue;
            if (!overwrite && english_dict.find(word) != english_dict.end()) continue;

            std::vector<std::string> phones;
            std::istringstream pss(line.substr(space_pos + 1));
            std::string ph;
            while (pss >> ph) {
                phones.push_back(ph);
            }
            if (!phones.empty()) {
                english_dict[word] = std::move(phones);
                ++loaded;
            }
        }
        f.close();
        std::cout << "[Phonemizer] Loaded " << loaded << " entries from: " << path << std::endl;
    };

    load_rep_file(dict_dir + "/cmudict-fast.rep", false);
    load_rep_file(dict_dir + "/engdict-hot.rep", true);

    // Match GPT_SoVITS/text/english.py:259 removal of mispronounced abbreviations
    for (const char* abbr : {"ae", "ai", "ar", "ios", "hud", "os"}) {
        english_dict.erase(abbr);
    }

    // Load optional namedict.rep (TitleCase personal/proper names)
    {
        const std::string name_path = dict_dir + "/namedict.rep";
        if (std::filesystem::exists(name_path)) {
            std::ifstream nf(name_path);
            std::string line;
            int loaded = 0;
            while (std::getline(nf, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                size_t sp = line.find(' ');
                if (sp == std::string::npos) continue;
                std::string word = line.substr(0, sp);
                std::transform(word.begin(), word.end(), word.begin(), ::tolower);
                std::vector<std::string> phones;
                std::istringstream pss(line.substr(sp + 1));
                std::string ph;
                while (pss >> ph) phones.push_back(ph);
                if (!phones.empty()) {
                    name_dict[std::move(word)] = std::move(phones);
                    ++loaded;
                }
            }
            std::cout << "[Phonemizer] Loaded " << loaded << " entries from: " << name_path << std::endl;
        }
    }

    // Load optional homographs.en and apply GPT_SoVITS/text/english.py:263-268 overrides
    {
        const std::string homo_path = dict_dir + "/homographs.en";
        if (std::filesystem::exists(homo_path)) {
            std::ifstream hf(homo_path);
            std::string line;
            while (std::getline(hf, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty() || line[0] == '#') continue;
                size_t p1 = line.find('|');
                size_t p2 = (p1 != std::string::npos) ? line.find('|', p1 + 1) : std::string::npos;
                size_t p3 = (p2 != std::string::npos) ? line.find('|', p2 + 1) : std::string::npos;
                if (p1 == std::string::npos || p2 == std::string::npos || p3 == std::string::npos) continue;
                std::string word = line.substr(0, p1);
                std::transform(word.begin(), word.end(), word.begin(), ::tolower);
                HomographEntry entry;
                {
                    std::istringstream ss(line.substr(p1 + 1, p2 - p1 - 1));
                    std::string ph;
                    while (ss >> ph) entry.pron1.push_back(ph);
                }
                {
                    std::istringstream ss(line.substr(p2 + 1, p3 - p2 - 1));
                    std::string ph;
                    while (ss >> ph) entry.pron2.push_back(ph);
                }
                entry.pos1 = trim_ascii(line.substr(p3 + 1));
                homograph_map[std::move(word)] = std::move(entry);
            }
        }
        homograph_map["read"] = {{"R", "IY1", "D"}, {"R", "EH1", "D"}, "VBP"};
        homograph_map["complex"] = {
            {"K", "AH0", "M", "P", "L", "EH1", "K", "S"},
            {"K", "AA1", "M", "P", "L", "EH0", "K", "S"},
            "JJ"
        };
    }

    std::cout << "[Phonemizer] English dict total entries: " << english_dict.size() << std::endl;
}

void Phonemizer::load_english_models(const std::string& dict_dir, const std::string& g2p_en_model_path) {
    // 1. Averaged Perceptron POS tagger
    const std::string pos_path = dict_dir + "/pos_tagger_en.bin";
    if (std::filesystem::exists(pos_path)) {
        if (en_pos_tagger.load(pos_path)) {
            std::cout << "[Phonemizer] Loaded English POS tagger: " << pos_path << std::endl;
        } else {
            std::cerr << "[Phonemizer] Warning: Failed to load POS tagger: " << pos_path << std::endl;
        }
    }

    // 2. wordsegment unigrams/bigrams
    const std::string uni_path = dict_dir + "/wordsegment/unigrams.txt";
    const std::string bi_path = dict_dir + "/wordsegment/bigrams.txt";
    if (std::filesystem::exists(uni_path) && std::filesystem::exists(bi_path)) {
        if (en_word_segmenter.load(uni_path, bi_path)) {
            std::cout << "[Phonemizer] Loaded wordsegment tables from: " << dict_dir << "/wordsegment" << std::endl;
        } else {
            std::cerr << "[Phonemizer] Warning: Failed to load wordsegment tables.\n";
        }
    }

    // 3. GGML g2p_en Seq2Seq GRU model
    std::string resolved_model = g2p_en_model_path;
    if (resolved_model.empty()) {
        const std::filesystem::path base = std::filesystem::u8path(dict_dir);
        const std::filesystem::path candidates[] = {
            base / ".." / ".." / "weights" / "g2p_en" / "g2p_en_f16.gguf",
            base / ".." / ".." / "weights" / "g2p_en" / "g2p_en_f32.gguf",
            base / "g2p_en_f16.gguf"
        };
        for (const auto& cand : candidates) {
            std::error_code ec;
            if (std::filesystem::exists(cand, ec)) {
                resolved_model = cand.lexically_normal().u8string();
                break;
            }
        }
    }

    if (!resolved_model.empty() && std::filesystem::exists(std::filesystem::u8path(resolved_model))) {
        ensure_cpu_backend_registered();
        if (!owns_ops_hook_) {
            ggml_ops_ext::acquire_ops_hook();
            owns_ops_hook_ = true;
        }
        if (!frontend_cpu_backend_) {
            frontend_cpu_backend_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        }
        if (frontend_cpu_backend_) {
            if (!frontend_cpu_workspace_) {
                frontend_cpu_workspace_ = std::make_unique<nn::Workspace>(frontend_cpu_backend_);
            }
            auto model = std::make_unique<gpt_sovits::G2pEnModel>();
            if (model->load(resolved_model, frontend_cpu_backend_)) {
                g2p_en_model_ = std::move(model);
                g2p_en_runner_ = std::make_unique<gpt_sovits::G2pEnRunner>(
                    *g2p_en_model_, frontend_cpu_backend_, frontend_cpu_workspace_.get());
                std::cout << "[Phonemizer] Loaded GGML g2p_en model: " << resolved_model << std::endl;
            } else {
                std::cerr << "[Phonemizer] Warning: Failed to load GGML g2p_en model: " << resolved_model << std::endl;
            }
        }
    }
}

std::pair<std::vector<std::string>, std::vector<std::string>> Phonemizer::split_pinyins_to_initials_finals(
    const std::vector<std::string>& base_pinyins
) const {
    std::vector<std::string> initials;
    std::vector<std::string> finals;

    for (const auto& py : base_pinyins) {
        if (py.empty()) {
            initials.push_back("");
            finals.push_back("");
            continue;
        }

        char tone = py.back();
        std::string pinyin_no_tone = py;
        if (tone >= '1' && tone <= '5') {
            pinyin_no_tone = py.substr(0, py.size() - 1);
        } else {
            tone = '5'; // fallback neutral tone
        }

        // Apply pypinyin post process replacements matching chinese2.py lines 268-293
        std::string initial = "";
        std::string final_val = pinyin_no_tone;

        if (pinyin_no_tone == "er") {
            initial = "";
            final_val = "er";
        } else {
            // Approximate initials split: check first 2 characters, then first 1
            static const std::vector<std::string> possible_initials = {
                "ch", "sh", "zh", "b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "q", "r", "s", "t", "w", "x", "y", "z"
            };
            for (const auto& init : possible_initials) {
                if (pinyin_no_tone.rfind(init, 0) == 0) {
                    initial = init;
                    final_val = pinyin_no_tone.substr(init.size());
                    break;
                }
            }
        }

        // chinese2.py mapping rules
        if (pinyin_no_tone != "er") {
            if (!initial.empty()) {
                static const std::unordered_map<std::string, std::string> v_rep_map = {
                    {"uei", "ui"}, {"iou", "iu"}, {"uen", "un"}
                };
                if (v_rep_map.find(final_val) != v_rep_map.end()) {
                    final_val = v_rep_map.at(final_val);
                }
            } else {
                static const std::unordered_map<std::string, std::string> pinyin_rep_map = {
                    {"ing", "ying"}, {"i", "yi"}, {"in", "yin"}, {"u", "wu"}
                };
                std::string py_full = final_val;
                if (pinyin_rep_map.find(py_full) != pinyin_rep_map.end()) {
                    std::string mapped = pinyin_rep_map.at(py_full);
                    initial = mapped.substr(0, 1); // approximate split
                    final_val = mapped.substr(1);
                } else {
                    static const std::unordered_map<char, std::string> single_rep_map = {
                        {'v', "yu"}, {'e', "e"}, {'i', "y"}, {'u', "w"}
                    };
                    if (!py_full.empty() && single_rep_map.find(py_full[0]) != single_rep_map.end()) {
                        std::string mapped = single_rep_map.at(py_full[0]) + py_full.substr(1);
                        if (mapped.rfind("yu", 0) == 0) {
                            initial = "y";
                            final_val = mapped.substr(1);
                        } else {
                            initial = mapped.substr(0, 1);
                            final_val = mapped.substr(1);
                        }
                    }
                }
            }
        }

        initials.push_back(initial);
        finals.push_back(final_val + tone);
    }
    return {initials, finals};
}

std::pair<std::vector<std::string>, std::vector<std::string>> Phonemizer::get_initials_finals(const std::string& word) const {
    return split_pinyins_to_initials_finals(tone_modifier->get_base_pinyins(word));
}

std::u32string Phonemizer::convert_s2tw(const std::u32string& text) const {
    if (s2tw_map_.empty()) return text;
    std::u32string out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        bool matched = false;
        const size_t try_len = std::min(s2tw_max_len_, text.size() - i);
        for (size_t len = try_len; len >= 1; --len) {
            auto it = s2tw_map_.find(text.substr(i, len));
            if (it != s2tw_map_.end()) {
                out += it->second;
                i += len;
                matched = true;
                break;
            }
        }
        if (!matched) {
            out.push_back(text[i]);
            ++i;
        }
    }
    return out;
}

std::vector<std::string> Phonemizer::predict_zh_g2pw(const std::string& seg_norm) const {
    const std::u32string seg_u32 = utf8_to_utf32(seg_norm);
    std::vector<std::string> pinyins(seg_u32.size());
    if (seg_u32.empty()) return pinyins;

    const std::u32string tw_u32 = convert_s2tw(seg_u32);

    static const std::unordered_set<char32_t> kNonPolyphonic = {
        U'一', U'不', U'和', U'咋', U'嗲', U'剖', U'差', U'攢', U'倒', U'難',
        U'奔', U'勁', U'拗', U'肖', U'瘙', U'誒', U'泊', U'听', U'噢'
    };

    auto lookup_single_fallback = [this](char32_t orig_ch, char32_t tw_ch) -> std::string {
        auto it = single_pinyin_map.find(orig_ch);
        if (it != single_pinyin_map.end() && !it->second.empty()) {
            return it->second[0];
        }
        auto it_tw = single_pinyin_map.find(tw_ch);
        if (it_tw != single_pinyin_map.end() && !it_tw->second.empty()) {
            return it_tw->second[0];
        }
        return "";
    };

    std::vector<size_t> poly_indices;
    for (size_t i = 0; i < seg_u32.size(); ++i) {
        const char32_t orig_ch = seg_u32[i];
        const char32_t tw_ch = tw_u32[i];
        if (is_punctuation(orig_ch) || orig_ch == U' ') {
            continue;
        }
        if (g2pw_model_ && g2pw_runner_ &&
            g2pw_model_->char_to_id.find(tw_ch) != g2pw_model_->char_to_id.end() &&
            kNonPolyphonic.find(tw_ch) == kNonPolyphonic.end()) {
            poly_indices.push_back(i);
            continue;
        }
        auto mono_it = g2pw_monophonic_.find(tw_ch);
        if (mono_it != g2pw_monophonic_.end()) {
            pinyins[i] = mono_it->second;
        } else {
            pinyins[i] = lookup_single_fallback(orig_ch, tw_ch);
        }
    }

    if (!poly_indices.empty() && g2pw_model_ && g2pw_runner_) {
        constexpr size_t kContextChars = 16;
        constexpr size_t kMaxWindow = 510;

        auto run_window = [&](size_t left, size_t right, size_t q_begin, size_t q_end) {
            std::vector<int32_t> input_ids;
            std::vector<int32_t> char_to_token(right - left, -1);
            input_ids.reserve((right - left) + 2);
            input_ids.push_back(101); // [CLS]
            for (size_t pos = left; pos < right; ++pos) {
                char32_t ch = tw_u32[pos];
                if (ch == U' ') {
                    continue;
                }
                if (ch >= U'A' && ch <= U'Z') {
                    ch = ch + (U'a' - U'A');
                }
                const std::string utf8_ch = utf32_char_to_utf8(ch);
                auto vit = g2pw_bert_vocab_.find(utf8_ch);
                const int32_t tid = (vit != g2pw_bert_vocab_.end()) ? vit->second : 100; // [UNK]
                char_to_token[pos - left] = static_cast<int32_t>(input_ids.size());
                input_ids.push_back(tid);
            }
            input_ids.push_back(102); // [SEP]

            std::vector<int32_t> query_positions;
            std::vector<int32_t> char_ids;
            std::vector<size_t> target_indices;
            for (size_t qi = q_begin; qi < q_end; ++qi) {
                const size_t idx = poly_indices[qi];
                const int32_t tok_pos = char_to_token[idx - left];
                if (tok_pos < 0) continue;
                query_positions.push_back(tok_pos);
                char_ids.push_back(g2pw_model_->char_to_id.at(tw_u32[idx]));
                target_indices.push_back(idx);
            }
            if (query_positions.empty()) return;

            const std::vector<std::string> preds = g2pw_runner_->predict(input_ids, query_positions, char_ids);
            for (size_t k = 0; k < target_indices.size() && k < preds.size(); ++k) {
                const size_t idx = target_indices[k];
                pinyins[idx] = preds[k].empty()
                    ? lookup_single_fallback(seg_u32[idx], tw_u32[idx])
                    : preds[k];
            }
        };

        const size_t full_left = (poly_indices.front() > kContextChars) ? (poly_indices.front() - kContextChars) : 0;
        const size_t full_right = std::min(tw_u32.size(), poly_indices.back() + kContextChars + 1);
        if (full_right - full_left <= kMaxWindow) {
            run_window(full_left, full_right, 0, poly_indices.size());
        } else {
            size_t q_start = 0;
            while (q_start < poly_indices.size()) {
                size_t q_end = q_start + 1;
                while (q_end < poly_indices.size()) {
                    const size_t span = poly_indices[q_end] - poly_indices[q_start] + 1 + 2 * kContextChars;
                    if (span > kMaxWindow) break;
                    ++q_end;
                }
                const size_t center_left = (poly_indices[q_start] + poly_indices[q_end - 1]) / 2;
                size_t w_left = (center_left > kMaxWindow / 2) ? (center_left - kMaxWindow / 2) : 0;
                size_t w_right = std::min(tw_u32.size(), w_left + kMaxWindow);
                if (w_right - w_left < kMaxWindow && w_left > 0) {
                    w_left = (w_right > kMaxWindow) ? (w_right - kMaxWindow) : 0;
                }
                run_window(w_left, w_right, q_start, q_end);
                q_start = q_end;
            }
        }
    }

    for (size_t i = 0; i < seg_u32.size(); ++i) {
        if (!is_punctuation(seg_u32[i]) && seg_u32[i] != U' ' && pinyins[i].empty()) {
            pinyins[i] = lookup_single_fallback(seg_u32[i], tw_u32[i]);
        }
    }
    return pinyins;
}

std::vector<std::string> Phonemizer::predict_zh_pinyins(const std::string& text) const {
    return predict_zh_g2pw(text);
}

std::pair<std::vector<std::string>, std::vector<std::string>> Phonemizer::merge_erhua(
    const std::vector<std::string>& initials,
    const std::vector<std::string>& finals,
    const std::string& word,
    const std::string& pos) const {

    std::vector<std::string> adj_finals = finals;

    // fix er1
    std::u32string word_u32 = utf8_to_utf32(word);
    for (size_t i = 0; i < adj_finals.size(); ++i) {
        if (i == adj_finals.size() - 1 && word_u32[i] == U'儿' && adj_finals[i] == "er1") {
            adj_finals[i] = "er2";
        }
    }

    if (must_erhua.find(word_u32) == must_erhua.end() && (not_erhua.find(word_u32) != not_erhua.end() || pos == "a" || pos == "j" || pos == "nr")) {
        return {initials, adj_finals};
    }

    if (adj_finals.size() != word_u32.size()) {
        return {initials, adj_finals};
    }

    std::vector<std::string> new_initials;
    std::vector<std::string> new_finals;
    new_initials.reserve(initials.size());
    new_finals.reserve(adj_finals.size());

    for (size_t i = 0; i < adj_finals.size(); ++i) {
        std::string phn = adj_finals[i];
        if (i == adj_finals.size() - 1 && word_u32[i] == U'儿' && (phn == "er2" || phn == "er5") &&
            word_u32.size() >= 2 && not_erhua.find(word_u32.substr(word_u32.size() - 2)) == not_erhua.end() &&
            !new_finals.empty() && !new_finals.back().empty()) {
            
            char prev_tone = new_finals.back().back();
            phn = "er";
            phn.push_back(prev_tone);
        }
        new_initials.push_back(initials[i]);
        new_finals.push_back(phn);
    }

    return {new_initials, new_finals};
}

namespace {

template <typename Fn>
std::string en_regex_replace_fn(const std::string& input, const std::regex& re, Fn&& fn) {
    std::string result;
    std::sregex_iterator it(input.begin(), input.end(), re);
    std::sregex_iterator end;
    size_t last_pos = 0;
    for (; it != end; ++it) {
        const std::smatch& m = *it;
        const size_t pos = static_cast<size_t>(m.position());
        result.append(input, last_pos, pos - last_pos);
        result.append(fn(m, input));
        last_pos = pos + static_cast<size_t>(m.length());
    }
    result.append(input, last_pos, input.size() - last_pos);
    return result;
}

std::string en_below_1000(int n) {
    static const char* ones[] = {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen"
    };
    static const char* tens[] = {
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
    };
    std::string out;
    if (n >= 100) {
        out += ones[n / 100];
        out += " hundred";
        n %= 100;
        if (n > 0) out += " ";
    }
    if (n >= 20) {
        out += tens[n / 10];
        if (n % 10 > 0) {
            out += "-";
            out += ones[n % 10];
        }
    } else if (n > 0 || out.empty()) {
        out += ones[n];
    }
    return out;
}

std::string en_int_to_words(long long n) {
    if (n == 0) return "zero";
    if (n < 0) return "minus " + en_int_to_words(-n);
    struct Scale { long long value; const char* name; };
    static const Scale scales[] = {
        {1000000000000LL, "trillion"},
        {1000000000LL, "billion"},
        {1000000LL, "million"},
        {1000LL, "thousand"},
    };
    std::string out;
    for (const auto& scale : scales) {
        if (n >= scale.value) {
            long long q = n / scale.value;
            n %= scale.value;
            if (!out.empty()) out += " ";
            out += en_int_to_words(q) + " " + scale.name;
        }
    }
    if (n > 0) {
        if (!out.empty()) out += " ";
        out += en_below_1000(static_cast<int>(n));
    }
    return out;
}

std::string en_ordinal_words(long long n) {
    std::string card = en_int_to_words(n);
    static const std::vector<std::pair<std::string, std::string>> irreg = {
        {"twelve", "twelfth"},
        {"three", "third"},
        {"eight", "eighth"},
        {"five", "fifth"},
        {"nine", "ninth"},
        {"one", "first"},
        {"two", "second"},
    };
    for (const auto& kv : irreg) {
        if (card.size() >= kv.first.size() &&
            card.compare(card.size() - kv.first.size(), kv.first.size(), kv.first) == 0 &&
            (card.size() == kv.first.size() || card[card.size() - kv.first.size() - 1] == ' ' ||
             card[card.size() - kv.first.size() - 1] == '-')) {
            return card.substr(0, card.size() - kv.first.size()) + kv.second;
        }
    }
    if (!card.empty() && card.back() == 'y') {
        card.pop_back();
        return card + "ieth";
    }
    return card + "th";
}

std::string en_expand_number_str(const std::string& s) {
    if (s.empty()) return "";
    if (s.size() > 12) {
        std::string res;
        for (size_t i = 0; i < s.size(); ++i) {
            if (i > 0) res += " ";
            res += en_int_to_words(s[i] - '0');
        }
        return res;
    }
    long long num = std::stoll(s);
    if (num > 1000 && num < 3000) {
        if (num == 2000) return "two thousand";
        if (num > 2000 && num < 2010) return "two thousand " + en_int_to_words(num % 100);
        if (num % 100 == 0) return en_int_to_words(num / 100) + " hundred";
        long long hi = num / 100;
        long long lo = num % 100;
        return en_int_to_words(hi) + " " + (lo < 10 ? "oh " : "") + en_int_to_words(lo);
    }
    return en_int_to_words(num);
}

std::string replace_case_insensitive_literal(std::string text, const std::string& from, const std::string& to) {
    if (from.empty()) return text;
    std::string lower_from = from;
    std::transform(lower_from.begin(), lower_from.end(), lower_from.begin(), ::tolower);
    size_t pos = 0;
    while (pos + from.size() <= text.size()) {
        bool match = true;
        for (size_t k = 0; k < from.size(); ++k) {
            if (std::tolower(static_cast<unsigned char>(text[pos + k])) != lower_from[k]) {
                match = false;
                break;
            }
        }
        if (match) {
            text.replace(pos, from.size(), to);
            pos += to.size();
        } else {
            ++pos;
        }
    }
    return text;
}

std::string en_expand_currency(const std::string& match_str, const char* singular_major,
                               const char* plural_major, const char* singular_minor,
                               const char* plural_minor) {
    std::string cleaned = match_str;
    cleaned.erase(std::remove(cleaned.begin(), cleaned.end(), ','), cleaned.end());
    size_t dot = cleaned.find('.');
    if (dot != std::string::npos && cleaned.find('.', dot + 1) != std::string::npos) {
        return match_str + " " + plural_major;
    }
    std::string major_s = (dot == std::string::npos) ? cleaned : cleaned.substr(0, dot);
    std::string minor_s = (dot == std::string::npos) ? "" : cleaned.substr(dot + 1);
    long long major = major_s.empty() ? 0 : std::stoll(major_s);
    long long minor = 0;
    if (!minor_s.empty()) {
        std::string padded = minor_s;
        if (padded.size() == 1) padded.push_back('0');
        else if (padded.size() > 2) padded = padded.substr(0, 2);
        minor = std::stoll(padded);
    }
    if (major > 0 && minor > 0) {
        return std::to_string(major) + " " + (major == 1 ? singular_major : plural_major) +
               " and " + std::to_string(minor) + " " + (minor == 1 ? singular_minor : plural_minor);
    } else if (major > 0) {
        return std::to_string(major) + " " + (major == 1 ? singular_major : plural_major);
    } else if (minor > 0) {
        return std::to_string(minor) + " " + (minor == 1 ? singular_minor : plural_minor);
    }
    return std::string("zero ") + plural_major;
}

} // namespace

std::string Phonemizer::normalize_en(const std::string& text) {
    // 1. Punctuation mapping matching english.py:27-33
    std::u32string u32 = utf8_to_utf32(text);
    std::u32string mapped;
    mapped.reserve(u32.size());
    for (char32_t cp : u32) {
        if (cp == U';' || cp == U'：' || cp == U'，' || cp == U'；') mapped.push_back(U',');
        else if (cp == U'"' || cp == U'’' || cp == U'‘') mapped.push_back(U'\'');
        else if (cp == U'。' || cp == U'…') mapped.push_back(U'.');
        else if (cp == U'！') mapped.push_back(U'!');
        else if (cp == U'？') mapped.push_back(U'?');
        else if (cp == U'—' || cp == U'–') mapped.push_back(U'-');
        else mapped.push_back(cp);
    }
    std::string s = utf32_to_utf8(mapped);

    // 2. Leading list ordinals: \b([0-9]+)\.
    static const std::regex re_ord_num(R"((\d+)\. )");
    s = en_regex_replace_fn(s, re_ord_num, [&](const std::smatch& m, const std::string& src) {
        const size_t pos = static_cast<size_t>(m.position());
        if (pos > 0 && (std::isalnum(static_cast<unsigned char>(src[pos - 1])) || src[pos - 1] == '.')) {
            return m[0].str();
        }
        return en_ordinal_words(std::stoll(m[1].str())) + ", ";
    });

    // 3. Spaced math ops
    static const std::regex re_asmd(
        R"(((-?(?:\d+(?:\.\d+)?|\.\d+)|[A-Za-z]))\s+(\+|-|×|÷|=)\s+((-?(?:\d+(?:\.\d+)?|\.\d+)|[A-Za-z])))"
    );
    while (std::regex_search(s, re_asmd)) {
        std::smatch m;
        std::regex_search(s, m, re_asmd);
        const std::string op = m[3].str();
        std::string word_op = " Equals ";
        if (op == "+") word_op = " plus ";
        else if (op == "-") word_op = " minus ";
        else if (op == "×") word_op = " times ";
        else if (op == "÷") word_op = " divided by ";
        std::string repl = m[1].str() + word_op + m[4].str();
        s.replace(static_cast<size_t>(m.position()), static_cast<size_t>(m.length()), repl);
    }

    // 4. Negative integers: (?:^|\s+)-(\d+)
    static const std::regex re_neg_int(R"((^|\s+)-(\d+))");
    s = en_regex_replace_fn(s, re_neg_int, [&](const std::smatch& m, const std::string&) {
        return m[1].str() + "negative " + m[2].str();
    });

    // 5. Remove commas in numbers: 12,000 -> 12000
    static const std::regex re_comma_num(R"(([0-9][0-9,]+[0-9]))");
    s = en_regex_replace_fn(s, re_comma_num, [&](const std::smatch& m, const std::string&) {
        std::string v = m[1].str();
        v.erase(std::remove(v.begin(), v.end(), ','), v.end());
        return v;
    });

    // 6. 24h -> 12h time, then normalize any remaining ':' -> ','
    static const std::regex re_time(R"(\b([01]?[0-9]|2[0-3]):([0-5][0-9])\b)");
    s = en_regex_replace_fn(s, re_time, [&](const std::smatch& m, const std::string&) {
        int hours = std::stoi(m[1].str());
        int minutes = std::stoi(m[2].str());
        const std::string period = (hours < 12) ? "a.m." : "p.m.";
        if (hours > 12) hours -= 12;
        std::string hour_word = en_int_to_words(hours);
        if (minutes == 0) {
            return hour_word + " o'clock " + period;
        }
        return hour_word + " " + en_int_to_words(minutes) + " " + period;
    });
    std::replace(s.begin(), s.end(), ':', ',');

    // 7. Measurements (must stay before decimal expansion!)
    struct MeasEntry { const char* unit; const char* singular; const char* plural; };
    static const MeasEntry meas_table[] = {
        {"km/h", "kilometer per hour", "kilometers per hour"},
        {"tbsp", "tablespoon", "tablespoons"},
        {"tsp", "teaspoon", "teaspoons"},
        {"min", "minute", "minutes"},
        {"km", "kilometer", "kilometers"},
        {"ft", "feet", "feet"},
        {"°C", "degree celsius", "degrees celsius"},
        {"°F", "degree fahrenheit", "degrees fahrenheit"},
        {"L", "liter", "liters"},
        {"m", "meter", "meters"},
        {"h", "hour", "hours"},
        {"s", "second", "seconds"},
    };
    static const std::regex re_meas(R"(\b([0-9]+)(\.[0-9]+)?(km/h|tbsp|tsp|min|km|ft|°C|°F|L|m|h|s)\b)");
    s = en_regex_replace_fn(s, re_meas, [&](const std::smatch& m, const std::string&) {
        const std::string int_part = m[1].str();
        const std::string frac_part = m[2].str();
        const std::string unit = m[3].str();
        const bool is_singular = frac_part.empty() && int_part == "1";
        for (const auto& entry : meas_table) {
            if (unit == entry.unit) {
                return int_part + frac_part + " " + (is_singular ? entry.singular : entry.plural);
            }
        }
        return m[0].str();
    });

    // 8. Pounds & Dollars
    static const std::regex re_pounds_start(R"(£([0-9.,]*[0-9]+))");
    s = en_regex_replace_fn(s, re_pounds_start, [&](const std::smatch& m, const std::string&) {
        return en_expand_currency(m[1].str(), "pound", "pounds", "penny", "pence");
    });
    static const std::regex re_pounds_end(R"(([0-9.,]*[0-9]+)£)");
    s = en_regex_replace_fn(s, re_pounds_end, [&](const std::smatch& m, const std::string&) {
        return en_expand_currency(m[1].str(), "pound", "pounds", "penny", "pence");
    });
    static const std::regex re_dollars_start(R"(\$([0-9.,]*[0-9]+))");
    s = en_regex_replace_fn(s, re_dollars_start, [&](const std::smatch& m, const std::string&) {
        return en_expand_currency(m[1].str(), "dollar", "dollars", "cent", "cents");
    });
    static const std::regex re_dollars_end(R"(([0-9.,]*[0-9]+)\$)");
    s = en_regex_replace_fn(s, re_dollars_end, [&](const std::smatch& m, const std::string&) {
        return en_expand_currency(m[1].str(), "dollar", "dollars", "cent", "cents");
    });

    // 9. Decimals
    static const std::regex re_decimal(R"(([0-9]+)\.\s*([0-9]+))");
    s = en_regex_replace_fn(s, re_decimal, [&](const std::smatch& m, const std::string&) {
        std::string res = m[1].str() + " point";
        for (char c : m[2].str()) {
            res.push_back(' ');
            res.push_back(c);
        }
        return res;
    });

    // 10. Fractions
    static const std::regex re_frac(R"(([0-9]+)/([0-9]+))");
    s = en_regex_replace_fn(s, re_frac, [&](const std::smatch& m, const std::string&) {
        long long numer = std::stoll(m[1].str());
        long long denom = std::stoll(m[2].str());
        std::string numer_word = en_int_to_words(numer);
        if (denom == 1) return numer_word;
        if (denom == 2) return numer_word + " " + (numer == 1 ? "half" : "halves");
        if (denom == 0) return m[0].str();
        std::string denom_word = en_ordinal_words(denom);
        if (numer > 1) denom_word += "s";
        return numer_word + " " + denom_word;
    });

    // 11. Ordinals
    static const std::regex re_ord(R"(\b([0-9]+)(st|nd|rd|th)\b)");
    s = en_regex_replace_fn(s, re_ord, [&](const std::smatch& m, const std::string&) {
        return en_ordinal_words(std::stoll(m[1].str()));
    });

    // 12. Remaining integers
    static const std::regex re_num(R"([0-9]+)");
    s = en_regex_replace_fn(s, re_num, [&](const std::smatch& m, const std::string&) {
        return en_expand_number_str(m[0].str());
    });

    // 13. % -> percent, strip non-[ A-Za-z'.,?!-]
    std::string pct_expanded;
    pct_expanded.reserve(s.size());
    for (char c : s) {
        if (c == '%') pct_expanded += " percent";
        else if (c == ' ' || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                 c == '\'' || c == '.' || c == ',' || c == '?' || c == '!' || c == '-') {
            pct_expanded.push_back(c);
        }
    }
    s = std::move(pct_expanded);

    // 14. i.e. / e.g.
    s = replace_case_insensitive_literal(std::move(s), "i.e.", "that is");
    s = replace_case_insensitive_literal(std::move(s), "e.g.", "for example");

    // 15. Uppercase boundary split (?<!^)(?<![\s])([A-Z]) -> " \1"
    std::string spaced;
    spaced.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (i > 0 && std::isupper(static_cast<unsigned char>(c)) &&
            !std::isspace(static_cast<unsigned char>(s[i - 1]))) {
            spaced.push_back(' ');
        }
        spaced.push_back(c);
    }

    // 16. Collapse consecutive punctuation: ([!?,.\-\s])([!?,.\-])+\ -> \1
    auto is_en_punc = [](char c) {
        return c == '!' || c == '?' || c == ',' || c == '.' || c == '-';
    };
    std::string collapsed;
    collapsed.reserve(spaced.size());
    for (size_t i = 0; i < spaced.size();) {
        char c = spaced[i];
        collapsed.push_back(c);
        if (is_en_punc(c) || std::isspace(static_cast<unsigned char>(c))) {
            size_t j = i + 1;
            while (j < spaced.size() && is_en_punc(spaced[j])) {
                ++j;
            }
            if (j > i + 1) {
                i = j;
                continue;
            }
        }
        ++i;
    }
    return collapsed;
}

std::vector<std::string> Phonemizer::spell_en_letters(const std::string& lower) const {
    std::vector<std::string> phones;
    for (char ch : lower) {
        if (!std::isalpha(static_cast<unsigned char>(ch))) {
            phones.emplace_back(1, ch);
            continue;
        }
        if (ch == 'a') {
            phones.push_back("EY1");
            continue;
        }
        std::string letter(1, ch);
        auto lit = english_dict.find(letter);
        if (lit != english_dict.end()) {
            phones.insert(phones.end(), lit->second.begin(), lit->second.end());
        } else {
            phones.push_back("UNK");
        }
    }
    return phones;
}

std::vector<std::string> Phonemizer::predict_en_oov(const std::string& word) const {
    if (!g2p_en_runner_) {
        std::string lower = word;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
        return spell_en_letters(lower);
    }
    std::vector<std::string> raw = g2p_en_runner_->predict(word);
    std::vector<std::string> filtered;
    filtered.reserve(raw.size());
    for (const auto& ph : raw) {
        if (ph == " " || ph == "<pad>" || ph == "UW" || ph == "</s>" || ph == "<s>") {
            continue;
        }
        filtered.push_back(ph == "<unk>" ? "UNK" : ph);
    }
    return filtered;
}

std::vector<std::string> Phonemizer::query_en_word(const std::string& o_word) const {
    if (o_word.empty()) return {};
    std::string lower = o_word;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

    // 1. Direct dictionary lookup (multi-letter words)
    if (lower.size() > 1) {
        auto dict_it = english_dict.find(lower);
        if (dict_it != english_dict.end()) {
            return dict_it->second;
        }
    }

    // 2. TitleCase personal/proper name dictionary lookup
    if (is_title_case_ascii(o_word)) {
        auto nit = name_dict.find(lower);
        if (nit != name_dict.end()) {
            return nit->second;
        }
    }

    // 3. Hyphenated words (e.g. "twenty-five", "GAN-based")
    if (o_word.find('-') != std::string::npos) {
        std::vector<std::string> combined;
        size_t start = 0;
        while (start <= o_word.size()) {
            size_t dash = o_word.find('-', start);
            std::string part = (dash == std::string::npos)
                ? o_word.substr(start)
                : o_word.substr(start, dash - start);
            if (!part.empty()) {
                auto part_phones = query_en_word(part);
                combined.insert(combined.end(), part_phones.begin(), part_phones.end());
            }
            if (dash == std::string::npos) break;
            combined.push_back("-");
            start = dash + 1;
        }
        if (!combined.empty()) return combined;
    }

    // 4. Short OOV <= 3 chars: spell letters
    if (lower.size() <= 3) {
        return spell_en_letters(lower);
    }

    // 5. Possessive 's
    if (lower.size() > 2 && lower.compare(lower.size() - 2, 2, "'s") == 0) {
        bool all_alpha = true;
        for (size_t i = 0; i + 2 < lower.size(); ++i) {
            if (!std::isalpha(static_cast<unsigned char>(lower[i]))) {
                all_alpha = false;
                break;
            }
        }
        if (all_alpha) {
            std::vector<std::string> phones = query_en_word(o_word.substr(0, o_word.size() - 2));
            if (!phones.empty()) {
                const std::string& last = phones.back();
                if (last == "P" || last == "T" || last == "K" || last == "F" || last == "TH" || last == "HH") {
                    phones.push_back("S");
                } else if (last == "S" || last == "Z" || last == "SH" || last == "ZH" || last == "CH" || last == "JH") {
                    phones.push_back("AH0");
                    phones.push_back("Z");
                } else {
                    phones.push_back("Z");
                }
                return phones;
            }
        }
    }

    // 6. Compound word segmentation via wordsegment
    if (en_word_segmenter.is_loaded()) {
        std::vector<std::string> comps = en_word_segmenter.segment(lower);
        if (comps.size() > 1) {
            std::vector<std::string> combined;
            for (const auto& comp : comps) {
                if (comp.size() >= lower.size()) continue;
                auto part_phones = query_en_word(comp);
                combined.insert(combined.end(), part_phones.begin(), part_phones.end());
            }
            if (!combined.empty()) return combined;
        }
    }

    // 7. Neural OOV prediction via GGML g2p_en GRU
    if (g2p_en_runner_) {
        std::vector<std::string> pred = predict_en_oov(lower);
        if (!pred.empty()) return pred;
    }

    // 8. Final fallback: letter-by-letter spelling
    return spell_en_letters(lower);
}

PhonemizerResult Phonemizer::process_en(const std::string& text) {
    PhonemizerResult result;
    const std::string norm = normalize_en(text);
    result.norm_text = norm;

    struct Token {
        std::string text;
        bool is_word;
    };
    std::vector<Token> tokens;
    size_t i = 0;
    while (i < norm.size()) {
        char c = norm[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            ++i;
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(c))) {
            size_t start = i;
            while (i < norm.size() && (std::isalpha(static_cast<unsigned char>(norm[i])) || norm[i] == '\'' ||
                   (norm[i] == '-' && i + 1 < norm.size() && std::isalpha(static_cast<unsigned char>(norm[i + 1]))))) {
                ++i;
            }
            std::string word = norm.substr(start, i - start);
            while (!word.empty() && word.back() == '\'') word.pop_back();
            if (!word.empty()) {
                tokens.push_back({std::move(word), true});
            }
        } else {
            tokens.push_back({std::string(1, c), false});
            ++i;
        }
    }

    std::vector<std::string> pos_tags;
    if (en_pos_tagger.is_loaded() && !tokens.empty()) {
        std::vector<std::string> raw_toks;
        raw_toks.reserve(tokens.size());
        for (const auto& tok : tokens) raw_toks.push_back(tok.text);
        pos_tags = en_pos_tagger.tag(raw_toks);
    }

    static const std::unordered_map<std::string, std::string> punc_symbol_map = {
        {",", ","}, {".", "."}, {"!", "!"}, {"?", "?"}, {"-", "-"},
        {";", ","}, {":", ","}, {"'", "-"}, {"~", "…"}
    };

    for (size_t idx = 0; idx < tokens.size(); ++idx) {
        const auto& tok = tokens[idx];
        if (!tok.is_word) {
            auto pit = punc_symbol_map.find(tok.text);
            if (pit != punc_symbol_map.end() && symbols.find(pit->second) != symbols.end()) {
                result.phones.push_back(pit->second);
                result.word2ph.push_back(1);
            }
            continue;
        }

        std::string lower = tok.text;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

        std::vector<std::string> raw_phones;
        bool handled = false;
        if (lower.size() == 1) {
            if (tok.text == "A") {
                raw_phones = {"EY1"};
            } else {
                auto lit = english_dict.find(lower);
                raw_phones = (lit != english_dict.end()) ? lit->second : std::vector<std::string>{"UNK"};
            }
            handled = true;
        } else if (idx < pos_tags.size()) {
            auto hit = homograph_map.find(lower);
            if (hit != homograph_map.end()) {
                const std::string& pos = pos_tags[idx];
                const std::string& pos1 = hit->second.pos1;
                const bool matches =
                    (pos.rfind(pos1, 0) == 0) ||
                    (!pos.empty() && pos.size() < pos1.size() && pos1.rfind(pos, 0) == 0);
                raw_phones = matches ? hit->second.pron1 : hit->second.pron2;
                handled = true;
            }
        }
        if (!handled) {
            raw_phones = query_en_word(tok.text);
        }

        int count = 0;
        for (const auto& ph_raw : raw_phones) {
            std::string ph = (ph_raw == "'") ? "-" : ph_raw;
            if (symbols.find(ph) != symbols.end()) {
                result.phones.push_back(ph);
                ++count;
            }
        }
        if (count == 0) {
            result.phones.push_back("UNK");
            count = 1;
        }
        result.word2ph.push_back(count);
    }

    if (result.phones.size() < 4) {
        result.phones.insert(result.phones.begin(), ",");
        result.word2ph.insert(result.word2ph.begin(), 1);
    }

    return result;
}

void Phonemizer::process_zh_segment(const std::string& text, PhonemizerResult& result) {
    const std::string seg_norm = normalizer->normalize_sentence(text);
    if (seg_norm.empty()) return;

    result.norm_text += seg_norm;

    std::vector<std::pair<std::string, std::string>> tagged_words;
    jieba->Tag(seg_norm, tagged_words);
    std::vector<std::pair<std::string, std::string>> merged_seg = tone_modifier->pre_merge_for_modify(tagged_words);

    std::vector<std::string> sent_pinyins;
    const bool use_g2pw = (g2pw_runner_ != nullptr);
    if (use_g2pw) {
        sent_pinyins = predict_zh_g2pw(seg_norm);
    }

    static const std::unordered_map<std::string, std::string> punc_map = {
        {"：", ","}, {"；", ","}, {"，", ","}, {"。", "."}, {"！", "!"}, {"？", "?"},
        {"、", ","}, {"·", ","}, {"/", ","}, {"—", "-"}, {"~", "…"}, {"～", "…"}
    };

    size_t char_cursor = 0;
    for (const auto& pair : merged_seg) {
        const std::string& word = pair.first;
        const std::string& pos = pair.second;
        std::u32string word_u32 = utf8_to_utf32(word);
        if (word_u32.empty()) continue;

        if (is_punctuation(word_u32[0])) {
            for (char32_t cp : word_u32) {
                std::string punc_str = utf32_char_to_utf8(cp);
                auto pit = punc_map.find(punc_str);
                if (pit != punc_map.end()) {
                    punc_str = pit->second;
                }
                if (symbols.find(punc_str) == symbols.end()) {
                    punc_str = "UNK";
                }
                result.phones.push_back(punc_str);
                result.word2ph.push_back(1);
            }
            char_cursor += word_u32.size();
            continue;
        }

        std::pair<std::vector<std::string>, std::vector<std::string>> init_fin;
        if (use_g2pw && char_cursor + word_u32.size() <= sent_pinyins.size()) {
            std::vector<std::string> word_pinyins(
                sent_pinyins.begin() + static_cast<ptrdiff_t>(char_cursor),
                sent_pinyins.begin() + static_cast<ptrdiff_t>(char_cursor + word_u32.size()));
            // Apply upstream correct_pronunciation(word, word_pinyins) using polyphonic*.rep
            auto pp_it = pp_dict_phrases_.find(word);
            if (pp_it != pp_dict_phrases_.end() && pp_it->second.size() == word_u32.size()) {
                word_pinyins = pp_it->second;
            } else {
                for (size_t wi = 0; wi < word_u32.size(); ++wi) {
                    auto sp_it = pp_dict_singles_.find(word_u32[wi]);
                    if (sp_it != pp_dict_singles_.end() && !sp_it->second.empty()) {
                        word_pinyins[wi] = sp_it->second[0];
                    }
                }
            }
            init_fin = split_pinyins_to_initials_finals(word_pinyins);
        } else {
            init_fin = get_initials_finals(word);
        }
        char_cursor += word_u32.size();
        std::vector<std::string> initials = std::move(init_fin.first);
        std::vector<std::string> finals = tone_modifier->modified_tone(word, pos, std::move(init_fin.second));

        std::vector<std::string> new_initials = initials;
        std::vector<std::string> new_finals = finals;
        if (version_ != 1) {
            auto erhua_res = merge_erhua(initials, finals, word, pos);
            new_initials = std::move(erhua_res.first);
            new_finals = std::move(erhua_res.second);
        }

        for (size_t idx = 0; idx < word_u32.size(); ++idx) {
            const char32_t cp = word_u32[idx];
            if (is_punctuation(cp)) {
                std::string punc_str = utf32_char_to_utf8(cp);
                auto pit = punc_map.find(punc_str);
                if (pit != punc_map.end()) punc_str = pit->second;
                if (symbols.find(punc_str) == symbols.end()) punc_str = "UNK";
                result.phones.push_back(punc_str);
                result.word2ph.push_back(1);
                continue;
            }

            if (idx >= new_finals.size() || (new_initials[idx].empty() && new_finals[idx].empty()) || new_finals[idx].empty()) {
                result.phones.push_back("UNK");
                result.word2ph.push_back(1);
                continue;
            }

            const std::string& init = new_initials[idx];
            const std::string& fin = new_finals[idx];
            char tone = fin.back();
            if (tone < '1' || tone > '5') tone = '5';
            std::string fin_no_tone = (fin.back() >= '1' && fin.back() <= '5') ? fin.substr(0, fin.size() - 1) : fin;
            std::string py = init + fin_no_tone;

            std::string mapped_init = init;
            std::string mapped_fin = fin_no_tone;
            auto sym_it = pinyin_to_symbol_map.find(py);
            if (sym_it != pinyin_to_symbol_map.end()) {
                mapped_init = sym_it->second.first;
                mapped_fin = sym_it->second.second;
            }

            std::string final_phone = mapped_fin + tone;
            int word_ph_count = 0;
            if (symbols.find(mapped_init) != symbols.end()) {
                result.phones.push_back(mapped_init);
                word_ph_count++;
            }
            if (symbols.find(final_phone) != symbols.end()) {
                result.phones.push_back(final_phone);
                word_ph_count++;
            } else {
                result.phones.push_back("UNK");
                word_ph_count++;
            }
            result.word2ph.push_back(word_ph_count);
        }
    }
}

PhonemizerResult Phonemizer::process(const std::string& text, const std::string& lang) {
    std::string normalized_lang = lang;
    if (normalized_lang.rfind("all_", 0) == 0) {
        normalized_lang = normalized_lang.substr(4);
    }

    // Symbol version gating matching GPT_SoVITS/text/cleaner.py:24-33
    if (version_ == 1 &&
        normalized_lang != "zh" && normalized_lang != "en" && normalized_lang != "ja") {
        return process_en(" ");
    }

    if (normalized_lang == "en") {
        return process_en(text);
    }
    if (normalized_lang == "ja") {
        PhonemizerResult result;
        result.norm_text = text;
        if (japanese_g2p_) {
            result.phones = japanese_g2p_->process(text, symbols);
        }
        return result;
    }
    if (normalized_lang == "ko") {
        PhonemizerResult result;
        result.norm_text = text;
        if (korean_g2p_) {
            result.phones = korean_g2p_->process(text, symbols);
        }
        return result;
    }
    if (normalized_lang == "yue") {
        PhonemizerResult result;
        if (cantonese_g2p_) {
            CantoneseG2PResult yue_res = cantonese_g2p_->process(text, *normalizer, symbols);
            result.phones = std::move(yue_res.phones);
            result.word2ph = std::move(yue_res.word2ph);
            result.norm_text = std::move(yue_res.norm_text);
        }
        return result;
    }

    PhonemizerResult result;
    // Handle special pause markers matching GPT_SoVITS/text/cleaner.py: ￥ -> SP2, ^ -> SP3
    const std::u32string raw_u32 = utf8_to_utf32(text);
    size_t seg_start = 0;
    for (size_t idx = 0; idx <= raw_u32.size(); ++idx) {
        const bool is_end = (idx == raw_u32.size());
        const bool is_special = !is_end && (raw_u32[idx] == U'￥' || raw_u32[idx] == U'^');
        if (is_end || is_special) {
            if (idx > seg_start) {
                process_zh_segment(utf32_to_utf8(raw_u32.substr(seg_start, idx - seg_start)), result);
            }
            if (is_special) {
                result.norm_text += ",";
                result.phones.push_back(raw_u32[idx] == U'￥' ? "SP2" : "SP3");
                result.word2ph.push_back(1);
            }
            seg_start = idx + 1;
        }
    }
    return result;
}

bool Phonemizer::is_plausible_ja_kanji_run(const std::u32string& han_run) const {
    return japanese_g2p_ ? japanese_g2p_->is_plausible_ja_kanji_run(han_run) : false;
}

} // namespace phonemizer
