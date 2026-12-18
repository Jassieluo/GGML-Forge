#include "providers/gpt_sovits/frontend/gpt_sovits_frontend.h"
#include "text_utils.h"
#include "phonemizer.h"
#include "providers/gpt_sovits/models/bert/bert.h"
#include "symbols.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <cstring>
#include <algorithm>

namespace gpt_sovits {

// Helper: safe read tensor from backend
static void safe_ggml_backend_tensor_get(const struct ggml_tensor* tensor, void* data, size_t offset, size_t size) {
    if (!tensor) return;
    if (tensor->buffer == nullptr) {
        std::memcpy(data, (const char*)tensor->data + offset, size);
    } else {
        ggml_backend_tensor_get(tensor, data, offset, size);
    }
}

struct LangSegment {
    std::string text;
    std::string lang;
};

static bool is_hangul_split_char(char32_t cp) {
    return (cp >= 0xAC00 && cp <= 0xD7AF) ||
           (cp >= 0x1100 && cp <= 0x11FF) ||
           (cp >= 0x3130 && cp <= 0x318F);
}

static bool is_hiragana_char(char32_t cp) {
    return cp >= 0x3041 && cp <= 0x3096;
}

static bool is_kana_split_char(char32_t cp) {
    return (cp >= 0x3040 && cp <= 0x30FF) ||
           (cp >= 0x31F0 && cp <= 0x31FF) ||
           (cp >= 0xFF66 && cp <= 0xFF9F) ||
           cp == 0x3005 || cp == 0x30FC;
}

static bool is_ascii_alpha(char32_t cp) {
    return (cp >= U'A' && cp <= U'Z') || (cp >= U'a' && cp <= U'z');
}

static bool is_numeric_or_attach(char32_t cp) {
    return (cp >= U'0' && cp <= U'9') ||
           cp == U'.' || cp == U'%' || cp == U'/' || cp == U':' || cp == U'-' ||
           cp == U'+' || cp == U'°' || cp == U'℃' || cp == U'$' || cp == U'£' ||
           cp == U'^';
}

static bool is_space_cp(char32_t cp) {
    return cp == U' ' || cp == U'\t' || cp == 0x3000;
}

static bool is_sentence_or_comma_break(const std::u32string& s) {
    for (char32_t cp : s) {
        if (cp == U'。' || cp == U'！' || cp == U'？' || cp == U'.' || cp == U'!' || cp == U'?' ||
            cp == U',' || cp == U'，' || cp == U';' || cp == U'；' || cp == U'、') {
            return true;
        }
    }
    return false;
}

static bool is_ja_grammatical_kana_tail(char32_t cp) {
    static const std::u32string kTail = U"のはがをにでともへおごなたてだいっくしずれせ";
    return kTail.find(cp) != std::u32string::npos;
}

static std::vector<LangSegment> split_multilang(
    const std::u32string& text,
    const std::string& mode,
    const phonemizer::Phonemizer* phonemizer_ptr
) {
    if (text.empty()) return {};

    enum class RunKind { EN, KO, JA_KANA, HAN, DIGIT_ATTACH, SPACE, PUNCT };
    struct ScriptRun {
        RunKind kind;
        std::u32string text;
        std::string lang;
    };

    // Stage 1: Tokenize into atomic script runs
    std::vector<ScriptRun> runs;
    auto push_cp = [&](RunKind kind, char32_t cp) {
        if (!runs.empty() && runs.back().kind == kind) {
            runs.back().text.push_back(cp);
        } else {
            runs.push_back({kind, std::u32string(1, cp), ""});
        }
    };

    for (size_t i = 0; i < text.size(); ++i) {
        const char32_t cp = text[i];
        if (is_ascii_alpha(cp)) {
            push_cp(RunKind::EN, cp);
        } else if (cp == U'\'' && !runs.empty() && runs.back().kind == RunKind::EN &&
                   i + 1 < text.size() && is_ascii_alpha(text[i + 1])) {
            runs.back().text.push_back(cp);
        } else if (is_numeric_or_attach(cp) && !runs.empty() && runs.back().kind == RunKind::EN &&
                   !runs.back().text.empty() &&
                   (is_ascii_alpha(runs.back().text.back()) || is_numeric_or_attach(runs.back().text.back()))) {
            // Keep directly attached identifier suffixes like GPT-4, T60, v2 inside EN run
            runs.back().text.push_back(cp);
        } else if (is_hangul_split_char(cp)) {
            push_cp(RunKind::KO, cp);
        } else if (is_kana_split_char(cp)) {
            push_cp(RunKind::JA_KANA, cp);
        } else if (phonemizer::is_cjk_char(cp)) {
            push_cp(RunKind::HAN, cp);
        } else if (is_numeric_or_attach(cp)) {
            push_cp(RunKind::DIGIT_ATTACH, cp);
        } else if (is_space_cp(cp)) {
            push_cp(RunKind::SPACE, cp);
        } else {
            push_cp(RunKind::PUNCT, cp);
        }
    }

    const bool is_auto = (mode == "auto" || mode == "auto_yue");
    std::string default_han = "zh";
    if (mode == "auto_yue" || mode == "yue") default_han = "yue";
    else if (mode == "ja") default_han = "ja";

    // Stage 2: Assign languages to explicit script runs (EN, KO, JA_KANA, HAN)
    std::vector<bool> han_ja_plausible(runs.size(), false);
    for (size_t i = 0; i < runs.size(); ++i) {
        if (runs[i].kind == RunKind::HAN) {
            han_ja_plausible[i] = phonemizer_ptr ? phonemizer_ptr->is_plausible_ja_kanji_run(runs[i].text) : false;
        }
    }

    for (size_t i = 0; i < runs.size(); ++i) {
        switch (runs[i].kind) {
            case RunKind::EN:
                runs[i].lang = "en";
                break;
            case RunKind::KO:
                runs[i].lang = "ko";
                break;
            case RunKind::JA_KANA:
                runs[i].lang = "ja";
                break;
            case RunKind::HAN: {
                if (mode == "ja") {
                    runs[i].lang = "ja";
                    break;
                }
                if (mode == "yue") {
                    runs[i].lang = "yue";
                    break;
                }
                if (!is_auto) {
                    runs[i].lang = "zh";
                    break;
                }

                if (!han_ja_plausible[i]) {
                    runs[i].lang = default_han;
                    break;
                }

                // Rule (a): followed (skipping only DIGIT_ATTACH and other plausible-JA HAN) by Hiragana JA_KANA
                bool rule_a = false;
                for (size_t j = i + 1; j < runs.size(); ++j) {
                    if (runs[j].kind == RunKind::DIGIT_ATTACH) continue;
                    if (runs[j].kind == RunKind::HAN && han_ja_plausible[j]) continue;
                    if (runs[j].kind == RunKind::JA_KANA && !runs[j].text.empty() &&
                        is_hiragana_char(runs[j].text.front())) {
                        rule_a = true;
                    }
                    break;
                }

                // Rule (b): immediately preceded by JA_KANA ending with grammatical kana,
                // and NOT immediately followed by KO or non-JA-plausible HAN
                bool rule_b = false;
                if (i > 0 && runs[i - 1].kind == RunKind::JA_KANA && !runs[i - 1].text.empty() &&
                    is_ja_grammatical_kana_tail(runs[i - 1].text.back())) {
                    bool blocked_after = false;
                    if (i + 1 < runs.size()) {
                        if (runs[i + 1].kind == RunKind::KO) blocked_after = true;
                        if (runs[i + 1].kind == RunKind::HAN && !han_ja_plausible[i + 1]) blocked_after = true;
                    }
                    if (!blocked_after) {
                        rule_b = true;
                    }
                }

                // Rule (c): immediately followed by '、' and then JA_KANA or plausible-JA HAN
                // that has no EN / KO / non-JA-plausible HAN preceding in the same clause
                bool rule_c = false;
                if (i + 2 < runs.size() && runs[i + 1].kind == RunKind::PUNCT &&
                    runs[i + 1].text == U"、") {
                    bool next_is_ja_cue = (runs[i + 2].kind == RunKind::JA_KANA);
                    if (!next_is_ja_cue && runs[i + 2].kind == RunKind::HAN && han_ja_plausible[i + 2]) {
                        next_is_ja_cue = true;
                    }
                    bool clause_contaminated = false;
                    for (size_t k = i; k > 0; --k) {
                        const auto& pr = runs[k - 1];
                        if (pr.kind == RunKind::PUNCT && is_sentence_or_comma_break(pr.text)) break;
                        if (pr.kind == RunKind::EN || pr.kind == RunKind::KO ||
                            (pr.kind == RunKind::HAN && !han_ja_plausible[k - 1])) {
                            clause_contaminated = true;
                            break;
                        }
                    }
                    if (next_is_ja_cue && !clause_contaminated) {
                        rule_c = true;
                    }
                }

                runs[i].lang = (rule_a || rule_b || rule_c) ? "ja" : default_han;
                break;
            }
            case RunKind::DIGIT_ATTACH:
            case RunKind::SPACE:
            case RunKind::PUNCT:
                break;
        }
    }

    // Stage 3: Resolve DIGIT_ATTACH, SPACE, PUNCT runs
    for (size_t i = 0; i < runs.size(); ++i) {
        if (!runs[i].lang.empty()) continue;

        if (runs[i].kind == RunKind::DIGIT_ATTACH) {
            std::string lookahead_lang;
            for (size_t j = i + 1; j < runs.size(); ++j) {
                if (runs[j].kind == RunKind::DIGIT_ATTACH || runs[j].kind == RunKind::SPACE) continue;
                if (runs[j].kind == RunKind::PUNCT) {
                    if (is_sentence_or_comma_break(runs[j].text)) break;
                    continue;
                }
                if (!runs[j].lang.empty()) {
                    lookahead_lang = runs[j].lang;
                }
                break;
            }
            if (!lookahead_lang.empty()) {
                runs[i].lang = lookahead_lang;
            } else {
                std::string prev_lang;
                for (size_t k = i; k > 0; --k) {
                    if (!runs[k - 1].lang.empty()) {
                        prev_lang = runs[k - 1].lang;
                        break;
                    }
                }
                runs[i].lang = prev_lang.empty() ? default_han : prev_lang;
            }
        }
    }

    for (size_t i = 0; i < runs.size(); ++i) {
        if (!runs[i].lang.empty()) continue;
        std::string chosen;
        for (size_t k = i; k > 0; --k) {
            if (!runs[k - 1].lang.empty()) {
                chosen = runs[k - 1].lang;
                break;
            }
        }
        if (chosen.empty()) {
            for (size_t j = i + 1; j < runs.size(); ++j) {
                if (!runs[j].lang.empty()) {
                    chosen = runs[j].lang;
                    break;
                }
            }
        }
        runs[i].lang = chosen.empty() ? default_han : chosen;
    }

    // Stage 4: Merge adjacent runs with identical language
    std::vector<LangSegment> merged;
    for (const auto& r : runs) {
        std::string utf8 = phonemizer::utf32_to_utf8(r.text);
        if (!merged.empty() && merged.back().lang == r.lang) {
            merged.back().text += utf8;
        } else {
            merged.push_back({std::move(utf8), r.lang});
        }
    }
    return merged;
}

static std::string collapse_repeated_spaces(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    bool prev_space = false;
    for (char c : text) {
        if (c == ' ') {
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
        } else {
            out.push_back(c);
            prev_space = false;
        }
    }
    return out;
}

GPTSoVITSFrontend::GPTSoVITSFrontend(
    const std::string& dict_dir,
    const std::string& g2p_en_model_path,
    const std::string& g2pw_model_path
)
    : dict_dir_(dict_dir), g2p_en_model_path_(g2p_en_model_path), g2pw_model_path_(g2pw_model_path) {}

GPTSoVITSFrontend::~GPTSoVITSFrontend() = default;

bool GPTSoVITSFrontend::initialize() {
    phonemizer_ = std::make_unique<phonemizer::Phonemizer>(dict_dir_, g2p_en_model_path_, g2pw_model_path_);
    set_symbol_version(version_);

    std::string vocab_path = dict_dir_ + "/bert_vocab.txt";
    load_bert_vocab(vocab_path);

    if (GPT_SOVITS_DEBUG_ENABLED()) {
        std::cout << "[Frontend Debug] phone_to_id_map_ size: " << phone_to_id_map_.size() << "\n";
        std::cout << "[Frontend Debug] phone_to_id_map_['f'] = " << phone_to_id_map_["f"] << "\n";
        std::cout << "[Frontend Debug] phone_to_id_map_['an2'] = " << phone_to_id_map_["an2"] << "\n";
        std::fflush(stdout);
    }
    
    return true;
}

void GPTSoVITSFrontend::set_symbol_version(int version) {
    version_ = version;
    if (phonemizer_) {
        phonemizer_->set_symbol_version(version);
    }
    phone_to_id_map_.clear();
    const auto& syms = get_phone_symbols(version_);
    for (size_t i = 0; i < syms.size(); ++i) {
        phone_to_id_map_[syms[i]] = static_cast<int32_t>(i);
    }
}

int32_t GPTSoVITSFrontend::phone_to_id(const std::string& phone) const {
    auto it = phone_to_id_map_.find(phone);
    if (it != phone_to_id_map_.end()) {
        return it->second;
    }
    // Return UNK symbol index if not found (default is 93 or 0)
    auto unk_it = phone_to_id_map_.find("UNK");
    if (unk_it != phone_to_id_map_.end()) {
        return unk_it->second;
    }
    return 0;
}

bool GPTSoVITSFrontend::load_bert_vocab(const std::string& vocab_path) {
    std::ifstream file(vocab_path);
    if (!file.is_open()) {
        std::cerr << "[GPTSoVITSFrontend] Failed to open BERT vocabulary file: " << vocab_path << "\n";
        return false;
    }
    
    bert_vocab_.clear();
    std::string line;
    int32_t idx = 0;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        bert_vocab_[line] = idx++;
    }
    
    return true;
}

std::vector<int32_t> GPTSoVITSFrontend::bert_tokenize(const std::string& text) const {
    std::vector<int32_t> ids;
    std::u32string u32_chars = phonemizer::utf8_to_utf32(text);
    const size_t max_content = 510;
    const size_t count = std::min(u32_chars.size(), max_content);
    ids.reserve(count + 2);
    ids.push_back(101); // [CLS]

    for (size_t i = 0; i < count; ++i) {
        std::string utf8_char = phonemizer::utf32_char_to_utf8(u32_chars[i]);
        auto it = bert_vocab_.find(utf8_char);
        if (it != bert_vocab_.end()) {
            ids.push_back(it->second);
        } else {
            ids.push_back(100); // [UNK]
        }
    }

    ids.push_back(102); // [SEP]
    return ids;
}

std::vector<std::string> GPTSoVITSFrontend::split_text(
    const std::string& text,
    const std::string& split_method,
    const std::string& language
) const {
    std::u32string u32_text = phonemizer::utf8_to_utf32(text);
    std::vector<std::u32string> final_u32_segments = text::pre_seg_text(u32_text, language, split_method);

    std::vector<std::string> results;
    results.reserve(final_u32_segments.size());
    for (const auto& seg : final_u32_segments) {
        results.push_back(phonemizer::utf32_to_utf8(seg));
    }
    return results;
}

static bool process_frontend_impl(
    const std::string& text,
    const std::string& language,
    phonemizer::Phonemizer* phonemizer_ptr,
    const GPTSoVITSFrontend& frontend,
    BertModel* bert_model,
    struct ggml_context* ctx_graph,
    ggml_backend_t bert_backend,
    FrontendResult& out_result,
    runtime::Workspace* workspace,
    bool is_final
) {
    out_result.phones.clear();
    out_result.phone_ids.clear();
    out_result.word2ph.clear();
    out_result.bert_features.clear();

    if (!phonemizer_ptr) {
        std::cerr << "[GPTSoVITSFrontend] Error: Phonemizer is not initialized.\n";
        return false;
    }

    const std::string normalized_spaces = collapse_repeated_spaces(text);
    std::vector<LangSegment> segments;
    if (language == "all_zh" || language == "all_yue" || language == "all_ja" || language == "all_ko") {
        segments.push_back({normalized_spaces, language.substr(4)});
    } else if (language == "en") {
        segments.push_back({normalized_spaces, "en"});
    } else if (language == "zh" || language == "zh_en" || language == "auto" ||
               language == "auto_yue" || language == "yue" || language == "ja" ||
               language == "ko" || language.empty()) {
        std::u32string u32_text = phonemizer::utf8_to_utf32(normalized_spaces);
        const std::string mode = (language == "zh_en" || language.empty()) ? "zh" : language;
        segments = split_multilang(u32_text, mode, phonemizer_ptr);
    } else {
        segments.push_back({normalized_spaces, language});
    }

    std::vector<std::string> combined_phones;
    std::vector<int> combined_word2ph;
    std::vector<float> combined_bert_aligned;

    for (const auto& seg : segments) {
        int64_t t_phone_start = ggml_time_us();
        phonemizer::PhonemizerResult seg_res = phonemizer_ptr->process(seg.text, seg.lang);
        int64_t t_phone_end = ggml_time_us();
        if (GPT_SOVITS_DEBUG_ENABLED()) {
            std::cout << "[Frontend Debug] Phonemizer for lang " << seg.lang << " took: " << (t_phone_end - t_phone_start) / 1000.0 << " ms\n";
        }

        combined_phones.insert(combined_phones.end(), seg_res.phones.begin(), seg_res.phones.end());
        combined_word2ph.insert(combined_word2ph.end(), seg_res.word2ph.begin(), seg_res.word2ph.end());

        int seg_phone_len = static_cast<int>(seg_res.phones.size());

        if (seg.lang == "zh") {
            if (!bert_model) {
                std::cerr << "[GPTSoVITSFrontend] Warning: BERT model is null, filling zeroes for BERT features.\n";
                size_t start_idx = combined_bert_aligned.size();
                combined_bert_aligned.resize(start_idx + 1024 * seg_phone_len, 0.0f);
                continue;
            }

            std::vector<int32_t> target_bert_ids = frontend.bert_tokenize(seg_res.norm_text);
            if (GPT_SOVITS_DEBUG_ENABLED()) {
                std::cout << "[Frontend Debug] target_bert_ids: ";
                for (int32_t id : target_bert_ids) std::cout << id << " ";
                std::cout << "\n";
            }
            int64_t t_bert_start = ggml_time_us();
            BertRunner bert_runner(*bert_model, bert_backend, workspace);
            struct ggml_tensor* seg_bert_out = bert_runner.forward(ctx_graph, target_bert_ids);
            int64_t t_bert_end = ggml_time_us();
            if (GPT_SOVITS_DEBUG_ENABLED()) {
                std::cout << "[Frontend Debug] BERT model forward took: " << (t_bert_end - t_bert_start) / 1000.0 << " ms\n";
            }

            int seg_bert_len = seg_bert_out ? seg_bert_out->ne[1] : 0;
            std::vector<float> seg_bert_data(1024 * seg_bert_len, 0.0f);
            if (seg_bert_out) {
                safe_ggml_backend_tensor_get(seg_bert_out, seg_bert_data.data(), 0, 1024 * seg_bert_len * sizeof(float));
            }

            std::vector<int> seg_phone_to_word;
            for (size_t w_idx = 0; w_idx < seg_res.word2ph.size(); ++w_idx) {
                int num_phones = seg_res.word2ph[w_idx];
                for (int p = 0; p < num_phones; ++p) {
                    seg_phone_to_word.push_back(static_cast<int>(w_idx));
                }
            }

            for (int p_idx = 0; p_idx < seg_phone_len; ++p_idx) {
                int w_idx = 0;
                if (p_idx < static_cast<int>(seg_phone_to_word.size())) {
                    w_idx = seg_phone_to_word[p_idx] + 1; // +1 to skip [CLS]
                }
                if (w_idx >= seg_bert_len) w_idx = seg_bert_len - 1;
                if (w_idx < 0) w_idx = 0;

                if (p_idx == 0 && GPT_SOVITS_DEBUG_ENABLED()) {
                    std::cout << "[Frontend Debug] p_idx=0 maps to w_idx=" << w_idx << ", first 10 values: ";
                    for (int i = 0; i < 10; ++i) {
                        std::cout << seg_bert_data[w_idx * 1024 + i] << " ";
                    }
                    std::cout << "\n";
                }

                size_t start_idx = combined_bert_aligned.size();
                combined_bert_aligned.resize(start_idx + 1024);
                std::memcpy(combined_bert_aligned.data() + start_idx, seg_bert_data.data() + w_idx * 1024, 1024 * sizeof(float));
            }
        } else {
            size_t start_idx = combined_bert_aligned.size();
            combined_bert_aligned.resize(start_idx + 1024 * seg_phone_len, 0.0f);
        }
    }

    out_result.phones = std::move(combined_phones);
    out_result.word2ph = std::move(combined_word2ph);
    out_result.phone_ids.clear();
    out_result.phone_ids.reserve(out_result.phones.size());
    for (const auto& ph : out_result.phones) {
        out_result.phone_ids.push_back(frontend.phone_to_id(ph));
    }
    out_result.bert_features = std::move(combined_bert_aligned);

    if (!is_final && out_result.phones.size() < 6) {
        if (GPT_SOVITS_DEBUG_ENABLED()) {
            std::cout << "[Frontend Debug] Phone len " << out_result.phones.size() << " < 6, prepending '.' and reprocessing...\n";
        }
        return process_frontend_impl(
            "." + text, language, phonemizer_ptr, frontend, bert_model,
            ctx_graph, bert_backend, out_result, workspace, true);
    }

    return true;
}

bool GPTSoVITSFrontend::process(
    const std::string& text,
    const std::string& language,
    BertModel* bert_model,
    struct ggml_context* ctx_graph,
    ggml_backend_t bert_backend,
    FrontendResult& out_result,
    runtime::Workspace* workspace
) {
    return process_frontend_impl(
        text, language, phonemizer_.get(), *this, bert_model,
        ctx_graph, bert_backend, out_result, workspace, false);
}

} // namespace gpt_sovits
