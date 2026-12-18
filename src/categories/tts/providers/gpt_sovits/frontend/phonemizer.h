#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include "providers/gpt_sovits/frontend/utf8_utils.hpp"
#include "providers/gpt_sovits/frontend/text_normalizer.hpp"
#include "providers/gpt_sovits/frontend/tone_sandhi.hpp"
#include "providers/gpt_sovits/frontend/en_pos_tagger.h"
#include "providers/gpt_sovits/frontend/en_word_segmenter.h"

#if defined(_WIN32)
#  if defined(PHONEMIZER_BUILD_SHARED)
#    define PHONEMIZER_API __declspec(dllexport)
#  elif defined(PHONEMIZER_USE_SHARED)
#    define PHONEMIZER_API __declspec(dllimport)
#  else
#    define PHONEMIZER_API
#  endif
#else
#  define PHONEMIZER_API
#endif

typedef struct ggml_backend* ggml_backend_t;

namespace runtime {
    class Workspace;
}

namespace cppjieba {
    class Jieba;
}

namespace gpt_sovits {
    struct G2pEnModel;
    class G2pEnRunner;
    struct G2pWModel;
    class G2pWRunner;
}

namespace phonemizer {

class CantoneseG2P;
class KoreanG2P;
class JapaneseG2P;

struct PhonemizerResult {
    std::vector<std::string> phones;
    std::vector<int> word2ph;
    std::string norm_text;
};

struct HomographEntry {
    std::vector<std::string> pron1;
    std::vector<std::string> pron2;
    std::string pos1;
};

class PHONEMIZER_API Phonemizer {
private:
    std::unique_ptr<cppjieba::Jieba> jieba;
    std::unique_ptr<TextNormalizer> normalizer;
    std::unique_ptr<ToneSandhi> tone_modifier;

    std::unordered_map<std::string, std::vector<std::string>> phrase_pinyin_map;
    std::unordered_map<char32_t, std::vector<std::string>> single_pinyin_map;
    std::unordered_map<std::string, std::vector<std::string>> pp_dict_phrases_;
    std::unordered_map<char32_t, std::vector<std::string>> pp_dict_singles_;
    std::unordered_map<std::string, std::pair<std::string, std::string>> pinyin_to_symbol_map;

    std::unordered_set<std::u32string> must_erhua;
    std::unordered_set<std::u32string> not_erhua;
    std::unordered_set<std::string> symbols;

    // Chinese G2PW disambiguation assets & GGML model
    std::unordered_map<char32_t, std::string> g2pw_monophonic_;
    std::unordered_map<std::u32string, std::u32string> s2tw_map_;
    size_t s2tw_max_len_ = 1;
    std::unordered_map<std::string, int32_t> g2pw_bert_vocab_;
    std::unique_ptr<gpt_sovits::G2pWModel> g2pw_model_;
    std::unique_ptr<gpt_sovits::G2pWRunner> g2pw_runner_;

    // English G2P dictionaries & models
    std::unordered_map<std::string, std::vector<std::string>> english_dict;
    std::unordered_map<std::string, std::vector<std::string>> name_dict;
    std::unordered_map<std::string, HomographEntry> homograph_map;
    EnPosTagger en_pos_tagger;
    EnWordSegmenter en_word_segmenter;

    ggml_backend_t frontend_cpu_backend_ = nullptr;
    std::unique_ptr<runtime::Workspace> frontend_cpu_workspace_;
    bool owns_ops_hook_ = false;
    std::unique_ptr<gpt_sovits::G2pEnModel> g2p_en_model_;
    std::unique_ptr<gpt_sovits::G2pEnRunner> g2p_en_runner_;

    std::unique_ptr<CantoneseG2P> cantonese_g2p_;
    std::unique_ptr<KoreanG2P> korean_g2p_;
    std::unique_ptr<JapaneseG2P> japanese_g2p_;

    void load_pinyin_dicts(const std::string& dict_dir);
    void load_polyphonic_rep(const std::string& path, bool register_jieba_words);
    void load_chinese_g2pw(const std::string& dict_dir, const std::string& g2pw_model_path);
    void load_opencpop_strict(const std::string& dict_dir);
    void load_symbols();
    void load_english_dict(const std::string& dict_dir);
    void load_english_models(const std::string& dict_dir, const std::string& g2p_en_model_path);

    std::u32string convert_s2tw(const std::u32string& text) const;
    std::vector<std::string> predict_zh_g2pw(const std::string& seg_norm) const;
    std::pair<std::vector<std::string>, std::vector<std::string>> split_pinyins_to_initials_finals(
        const std::vector<std::string>& base_pinyins) const;
    std::pair<std::vector<std::string>, std::vector<std::string>> get_initials_finals(const std::string& word) const;
    std::pair<std::vector<std::string>, std::vector<std::string>> merge_erhua(
        const std::vector<std::string>& initials,
        const std::vector<std::string>& finals,
        const std::string& word,
        const std::string& pos) const;

    std::vector<std::string> spell_en_letters(const std::string& lower) const;
    std::vector<std::string> query_en_word(const std::string& o_word) const;
    PhonemizerResult process_en(const std::string& text);
    void process_zh_segment(const std::string& text, PhonemizerResult& result);

public:
    Phonemizer(
        const std::string& dict_dir,
        const std::string& g2p_en_model_path = "",
        const std::string& g2pw_model_path = "");
    ~Phonemizer();

    static std::string normalize_en(const std::string& text);
    std::string normalize_zh(const std::string& text) const {
        return normalizer->normalize_sentence(text);
    }
    void set_symbol_version(int version);
    PhonemizerResult process(const std::string& text, const std::string& lang = "zh");
    std::vector<std::string> predict_en_oov(const std::string& word) const;
    bool has_g2pw() const { return g2pw_runner_ != nullptr; }
    std::vector<std::string> predict_zh_pinyins(const std::string& text) const;
    bool is_plausible_ja_kanji_run(const std::u32string& han_run) const;

private:
    int version_ = 2;
};

} // namespace phonemizer
