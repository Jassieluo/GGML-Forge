#include "providers/gpt_sovits/frontend/gpt_sovits_frontend.h"
#include "providers/gpt_sovits/frontend/phonemizer.h"
#include "providers/gpt_sovits/frontend/text_normalizer.hpp"
#include "providers/gpt_sovits/frontend/text_utils.h"
#include "providers/gpt_sovits/frontend/tone_sandhi.hpp"
#include "providers/gpt_sovits/frontend/utf8_utils.hpp"

#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Frontend assertion failed: " + msg);
    }
}

std::string join_vec(const std::vector<std::string>& v) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "'" << v[i] << "'";
    }
    oss << "]";
    return oss.str();
}

void require_eq(const std::string& actual, const std::string& expected, const std::string& label) {
    if (actual != expected) {
        throw std::runtime_error(
            label + " mismatch: expected '" + expected + "', got '" + actual + "'");
    }
}

void require_vec_eq(
    const std::vector<std::string>& actual,
    const std::vector<std::string>& expected,
    const std::string& label
) {
    if (actual != expected) {
        auto join = [](const std::vector<std::string>& v) {
            std::ostringstream oss;
            oss << "[";
            for (size_t i = 0; i < v.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << "'" << v[i] << "'";
            }
            oss << "]";
            return oss.str();
        };
        throw std::runtime_error(
            label + " mismatch: expected " + join(expected) + ", got " + join(actual));
    }
}

bool contains_token(const std::vector<std::string>& vec, const std::string& token) {
    for (const auto& item : vec) {
        if (item == token) return true;
    }
    return false;
}

void verify_zh_invariants(const phonemizer::PhonemizerResult& res, const std::string& label) {
    const size_t char_len = phonemizer::utf8_to_utf32(res.norm_text).size();
    require(char_len == res.word2ph.size(),
            label + ": norm_text char len (" + std::to_string(char_len) +
            ") != word2ph size (" + std::to_string(res.word2ph.size()) + ")");
    const int sum_w2ph = std::accumulate(res.word2ph.begin(), res.word2ph.end(), 0);
    require(sum_w2ph == static_cast<int>(res.phones.size()),
            label + ": sum(word2ph) (" + std::to_string(sum_w2ph) +
            ") != phones size (" + std::to_string(res.phones.size()) + ")");
}

void test_zh_normalization() {
    phonemizer::TextNormalizer norm;

    require_eq(norm.normalize_sentence("3.14"), "三点一四", "zh decimal 3.14");
    require_eq(norm.normalize_sentence(".25"), "零点二五", "zh pure decimal .25");
    require_eq(norm.normalize_sentence("3.20"), "三点二零", "zh decimal trailing zero 3.20");
    require_eq(norm.normalize_sentence("-5"), "负五", "zh negative int -5");
    require_eq(norm.normalize_sentence("1+2=3"), "一加二等于三", "zh math add/eq");
    require_eq(norm.normalize_sentence("5-2=3"), "五减二等于三", "zh math sub/eq");
    require_eq(norm.normalize_sentence("-50%"), "负百分之五十", "zh negative percent");
    require_eq(norm.normalize_sentence("105%"), "百分之一百零五", "zh percent 105%");
    require_eq(norm.normalize_sentence("-3/4"), "负四分之三", "zh negative frac");
    require_eq(norm.normalize_sentence("2025年12月15日"), "二零二五年十二月十五日", "zh date1");
    require_eq(norm.normalize_sentence("2025-05-01"), "二零二五年五月一日", "zh date2");
    require_eq(norm.normalize_sentence("8:30"), "八点半", "zh time 8:30");
    require_eq(norm.normalize_sentence("09:05:10"), "九点零五分十秒", "zh time 09:05:10");
    require_eq(norm.normalize_sentence("8:30-12:30"), "八点半至十二点半", "zh time range");
    require_eq(norm.normalize_sentence("-3°C"), "零下三度", "zh temperature");
    require_eq(norm.normalize_sentence("100m"), "一百米", "zh measure 100m");
    require_eq(norm.normalize_sentence("5kg"), "五千克", "zh measure 5kg");
    require_eq(norm.normalize_sentence("2个"), "两个", "zh quantifier 2个");
    require_eq(norm.normalize_sentence("100元"), "一百元", "zh quantifier 100元");
    require_eq(norm.normalize_sentence("50+人"), "五十多人", "zh quantifier 50+人");
    require_eq(norm.normalize_sentence("10~20"), "十到二十", "zh tilde range");
    require_eq(norm.normalize_sentence("10-20"), "十减二十", "zh dash arithmetic range");
    require_eq(norm.normalize_sentence("1.2.3"), "一点二点三", "zh version 1.2.3");
    require_eq(norm.normalize_sentence("010-12345678"), "零幺零减幺二三四五六七八", "zh telephone");
    require_eq(norm.normalize_sentence("13800138000"), "幺三八零零幺三八零零零", "zh mobile");
    require_eq(norm.normalize_sentence("嗯呣，，！！"), "恩母,", "zh interjection + consec punc");
    require_eq(norm.normalize_sentence("《你好》(世界)"), "你好世界", "zh special char strip");
}

void test_tone_sandhi_and_zh_g2p(phonemizer::Phonemizer& ph) {
    // Verify ToneSandhi UTF-32 suffix check doesn't throw or misread UTF-8
    {
        std::unordered_map<std::string, std::vector<std::string>> pmap = {
            {"东西", {"dong1", "xi1"}},
            {"东西们", {"dong1", "xi1", "men2"}}
        };
        std::unordered_map<char32_t, std::vector<std::string>> smap = {
            {U'东', {"dong1"}}, {U'西', {"xi1"}}
        };
        phonemizer::ToneSandhi ts;
        ts.init(&pmap, &smap);
        auto out = ts.modified_tone("东西", "n", {"dong1", "xi1"});
        require(out.size() == 2 && out[1] == "xi5", "ToneSandhi 东西 should neutralize 2nd syllable");
        auto short_safe = ts.modified_tone("a", "", {"a1"});
        require(short_safe.size() == 1 && short_safe[0] == "a1", "ToneSandhi empty pos/short word safe");
    }

    for (const std::string& sample : {
             std::string("今天天气真不错，我们去散步吧！"),
             std::string("2025年12月15日，温度是-3°C。"),
             std::string("一点点小花儿在这里。"),
             std::string("你好￥世界^测试！"),
             std::string("嗯…好的，3.14米。")}) {
        auto res = ph.process(sample, "zh");
        verify_zh_invariants(res, "zh_g2p: " + sample);
    }

    auto sp = ph.process("你好￥世界^测试", "zh");
    require(contains_token(sp.phones, "SP2"), "￥ should produce SP2");
    require(contains_token(sp.phones, "SP3"), "^ should produce SP3");
    verify_zh_invariants(sp, "zh_g2p SP2/SP3");

    // Chinese polyphonic dictionary overrides (polyphonic.rep + polyphonic-fix.rep)
    require_vec_eq(ph.process("柏树", "zh").phones, {"b", "ai3", "sh", "u4"}, "polyphonic 柏树");
    require_vec_eq(ph.process("阿房宫", "zh").phones, {"EE", "e1", "p", "ang2", "g", "ong1"}, "polyphonic 阿房宫");
    require_vec_eq(ph.process("哪吒", "zh").phones, {"n", "e2", "zh", "a1"}, "polyphonic 哪吒");
    require_vec_eq(ph.process("挑剔", "zh").phones, {"t", "iao1", "t", "i5"}, "polyphonic + ToneSandhi 挑剔");
    require_vec_eq(ph.process("身无长物", "zh").phones, {"sh", "en1", "w", "u2", "ch", "ang2", "w", "u4"}, "polyphonic 身无长物");
    require_vec_eq(ph.process("口吃", "zh").phones, {"k", "ou3", "ch", "ir1"}, "polyphonic 口吃");
    require_vec_eq(ph.process("圈养", "zh").phones, {"j", "van4", "y", "ang3"}, "polyphonic 圈养");
    require_vec_eq(ph.process("撒切尔", "zh").phones, {"s", "a4", "q", "ie4", "EE", "er3"}, "polyphonic 撒切尔");
    require_vec_eq(ph.process("骨头", "zh").phones, {"g", "u3", "t", "ou5"}, "polyphonic 骨头");
    require_vec_eq(ph.process("差不多", "zh").phones, {"ch", "a4", "b", "u5", "d", "uo1"}, "polyphonic 差不多");
    require_vec_eq(ph.process("唉", "zh").phones, {"AA", "ai4"}, "polyphonic single-char 唉");

    // GGML G2PW neural contextual polyphonic disambiguation (verified against g2pW.onnx FP32)
    require(ph.has_g2pw(), "G2PW neural model (g2pw_q4_0.gguf) should be loaded");
    {
        auto p1 = ph.predict_zh_pinyins("我去银行取钱，然后步行回家。");
        require(p1.size() == 14 && p1[3] == "hang2" && p1[10] == "xing2",
                "G2PW 银行(hang2) vs 步行(xing2): got " +
                    (p1.size() > 10 ? (p1[3] + "/" + p1[10]) : "short"));

        auto p2 = ph.predict_zh_pinyins("我喜欢听音乐，因为音乐让我很快乐。");
        require(p2.size() == 17 && p2[5] == "yue4" && p2[10] == "yue4" && p2[15] == "le4",
                "G2PW 音乐(yue4) vs 快乐(le4)");

        auto p3 = ph.predict_zh_pinyins("这件事很重要，请不要重复。");
        require(p3.size() == 13 && p3[4] == "zhong4" && p3[10] == "chong2",
                "G2PW 重要(zhong4) vs 重复(chong2)");

        auto p4 = ph.predict_zh_pinyins("他长大了，但头发还不够长。");
        require(p4.size() == 13 && p4[1] == "zhang3" && p4[8] == "hai2" && p4[11] == "chang2",
                "G2PW 长大(zhang3) vs 还(hai2) vs 长(chang2)");

        auto p5 = ph.predict_zh_pinyins("他答应把钱还给我，而且还买了水果。");
        require(p5.size() == 17 && p5[5] == "huan2" && p5[11] == "hai2",
                "G2PW 还给(huan2) vs 还买(hai2)");

        auto p6 = ph.predict_zh_pinyins("这家店很便宜，交通也很方便。");
        require(p6.size() == 14 && p6[4] == "pian2" && p6[12] == "bian4",
                "G2PW 便宜(pian2) vs 方便(bian4)");

        auto p7 = ph.predict_zh_pinyins("他在公司当会计，今天要去开会。");
        require(p7.size() == 15 && p7[5] == "kuai4" && p7[13] == "hui4",
                "G2PW 会计(kuai4) vs 开会(hui4)");

        auto p8 = ph.predict_zh_pinyins("请尽快处理这个问题，不要到处乱跑。");
        require(p8.size() == 17 && p8[3] == "chu3" && p8[13] == "chu4",
                "G2PW 处理(chu3) vs 到处(chu4)");

        // End-to-end phoneme emission check for contextual polyphones
        auto ph1 = ph.process("我去银行步行", "zh");
        verify_zh_invariants(ph1, "G2PW e2e 银行步行");
        require_vec_eq(ph1.phones, {"w", "o3", "q", "v4", "y", "in2", "h", "ang2", "b", "u4", "x", "ing2"},
                       "G2PW e2e 银行步行 phonemes");
    }
}

void test_en_normalization_and_g2p(phonemizer::Phonemizer& ph) {
    require_eq(phonemizer::Phonemizer::normalize_en("e.g. I have $6.24."),
               "for example I have six dollars and twenty-four cents.", "en e.g. + dollars");
    require_eq(phonemizer::Phonemizer::normalize_en("i.e. 1st, 13:30, 20km, 50%."),
               "that is first, one thirty p.m. twenty kilometers, fifty percent.", "en i.e. + ord + time + km + %");
    require_eq(phonemizer::Phonemizer::normalize_en("3.14 and 1/2 and 3/4"),
               "three point one four and one half and three fourths", "en decimal + fractions");
    require_eq(phonemizer::Phonemizer::normalize_en("A tool for AI and OS."),
               "A tool for A I and O S.", "en abbreviation split");

    // Abbreviations & letter A
    {
        auto res_a = ph.process("A cat", "en");
        require(!res_a.phones.empty() && res_a.phones[0] == "EY1", "Uppercase A should be EY1");
        auto res_ai = ph.process("AI", "en");
        // Single short utterance (<4 phones) prepends ',' -> [",", "EY1", "AY1"]
        require(contains_token(res_ai.phones, "EY1") && contains_token(res_ai.phones, "AY1"),
                "AI should spell E-Y-1 A-Y-1");
        auto res_os = ph.process("OS", "en");
        require_vec_eq(res_os.phones, {",", "OW1", "EH1", "S"}, "OS should spell O S -> OW1 EH1 S with short pad");
    }

    // Possessives & hyphenation
    {
        auto cats = ph.process("the cat's toy", "en");
        require(contains_token(cats.phones, "S"), "cat's should have voiceless S");
        auto dogs = ph.process("the dog's bone", "en");
        require(contains_token(dogs.phones, "Z"), "dog's should have voiced Z");
        auto buses = ph.process("the bus's wheel", "en");
        require(contains_token(buses.phones, "AH0") && contains_token(buses.phones, "Z"),
                "bus's should end in AH0 Z");
        auto hyph = ph.process("GAN-based model", "en");
        require(contains_token(hyph.phones, "-"), "hyphenated word should keep '-' phone");
    }

    // namedict.rep TitleCase lookup (len < 4 prepends ',')
    require_vec_eq(ph.process("Aadi", "en").phones, {",", "AA1", "D", "IY0"}, "namedict TitleCase Aadi");

    // Homographs + Averaged Perceptron POS Tagger
    require_vec_eq(
        ph.process("I read books.", "en").phones,
        {"AY1", "R", "IY1", "D", "B", "UH1", "K", "S", "."},
        "homograph present-tense read (VBP)");
    require_vec_eq(
        ph.process("I have read books.", "en").phones,
        {"AY1", "HH", "AE1", "V", "R", "EH1", "D", "B", "UH1", "K", "S", "."},
        "homograph past-participle read (VBN)");
    require_vec_eq(
        ph.process("I refuse to collect the refuse.", "en").phones,
        {"AY1", "R", "IH0", "F", "Y", "UW1", "Z", "T", "UW1", "K", "AH0", "L", "EH1", "K", "T",
         "DH", "AH0", "R", "EH1", "F", "Y", "UW2", "Z", "."},
        "homograph verb refuse vs noun refuse");

    // wordsegment compound splitting
    require_vec_eq(
        ph.process("openai's", "en").phones,
        {"OW1", "P", "AH0", "N", "EY1", "AY1", "Z"},
        "wordsegment compound openai's");

    // GGML g2p_en Seq2Seq GRU OOV predictions (exact match with Python checkpoint20)
    require_vec_eq(
        ph.predict_en_oov("activationist"),
        {"AE2", "K", "T", "IH0", "V", "EY1", "SH", "AH0", "N", "IH0", "S", "T"},
        "GGML g2p_en OOV activationist");
    require_vec_eq(
        ph.predict_en_oov("quantization"),
        {"K", "W", "AA2", "N", "T", "AH0", "Z", "EY1", "SH", "AH0", "N"},
        "GGML g2p_en OOV quantization");
    require_vec_eq(
        ph.predict_en_oov("tokenizer"),
        {"T", "OW1", "K", "AH0", "N", "AY2", "Z", "ER0"},
        "GGML g2p_en OOV tokenizer");
    require_vec_eq(
        ph.predict_en_oov("sovits"),
        {"S", "OW1", "V", "IH0", "T", "S"},
        "GGML g2p_en OOV sovits");
    require_vec_eq(
        ph.process("quantization", "en").phones,
        {"K", "W", "AA2", "N", "T", "AH0", "Z", "EY1", "SH", "AH0", "N"},
        "process_en end-to-end OOV quantization");
}

void test_frontend_routing_and_segmentation(gpt_sovits::GPTSoVITSFrontend& frontend) {
    // Segmentation tests
    {
        const std::string two_sentences = "第一句很好。第二句也很好。";
        auto segs_cut0 = frontend.split_text(two_sentences, "cut0", "zh");
        require_vec_eq(segs_cut0, {"第一句很好。第二句也很好。"}, "cut0 must NOT split sentences");

        auto segs_cut3 = frontend.split_text("第一句很长。第二句也很长。", "cut3", "zh");
        require_vec_eq(segs_cut3, {"第一句很长。", "第二句也很长。"}, "cut3 splits on 。 and restores 。");

        auto segs_cut4 = frontend.split_text("Version 3.14 is out. Next sentence here.", "cut4", "en");
        require_vec_eq(segs_cut4, {"Version 3.14 is out.", "Next sentence here."}, "cut4 keeps 3.14 and splits on .");

        auto segs_cut5 = frontend.split_text("今天天气很好，温度3.14度！", "cut5", "zh");
        require_vec_eq(segs_cut5, {"今天天气很好，", "温度3.14度！"}, "cut5 splits on comma and keeps 3.14");

        // Short clause merge (<5 chars) & initial <4 prepending terminal punctuation
        auto segs_short_cut0 = frontend.split_text("嗯，今天的天气真是非常好！", "cut0", "zh");
        require(!segs_short_cut0.empty() && segs_short_cut0[0].rfind("。", 0) == 0,
                "cut0 with first clause < 4 chars should prepend 。");
        auto segs_short_cut5 = frontend.split_text("嗯，今天的天气真是非常好！", "cut5", "zh");
        require(segs_short_cut5.size() == 1, "cut5 short fragment < 5 chars merges with following clause");

        // cut1: <= 4 clauses stay together; 9 clauses -> 4 + 5
        auto segs_cut1 = frontend.split_text("一，二，三，四，五，六，七，八，九。", "cut1", "zh");
        require(segs_cut1.size() == 2, "cut1 with 9 clauses should yield 2 chunks (4+5)");

        // > 510 chars split_big_text
        std::string long_text;
        for (int i = 0; i < 60; ++i) long_text += "这是一段用来测试超长文本切分逻辑的句子，";
        auto segs_long = frontend.split_text(long_text, "cut0", "zh");
        require(segs_long.size() >= 2, "text > 510 chars must split via split_big_text");
        for (const auto& s : segs_long) {
            require(phonemizer::utf8_to_utf32(s).size() <= 510, "each big-text piece <= 510 chars");
        }

        // normalize_prompt_text
        require_eq(gpt_sovits::text::normalize_prompt_text("你好\n", "zh"), "你好。", "prompt zh append 。");
        require_eq(gpt_sovits::text::normalize_prompt_text("Hello\n", "en"), "Hello.", "prompt en append .");
        require_eq(gpt_sovits::text::normalize_prompt_text("你好！", "zh"), "你好！", "prompt keeps existing punc");
    }

    // Frontend routing & BERT tokenization
    {
        auto ids_long = frontend.bert_tokenize(std::string(600, 'a'));
        require(ids_long.size() == 512 && ids_long.front() == 101 && ids_long.back() == 102,
                "bert_tokenize must cap at 512 tokens with [CLS]/[SEP]");

        gpt_sovits::FrontendResult res_all_zh;
        require(frontend.process("你好世界测试文本", "all_zh", nullptr, nullptr, nullptr, res_all_zh),
                "all_zh should succeed");
        require(!res_all_zh.phones.empty() &&
                res_all_zh.bert_features.size() == 1024 * res_all_zh.phones.size(),
                "all_zh bert_features size must match phones");

        gpt_sovits::FrontendResult res_short;
        require(frontend.process("你好", "zh", nullptr, nullptr, nullptr, res_short), "short zh");
        require(res_short.phones.size() == 5,
                "short utterance < 6 phones should prepend '.' once (4 + 1 = 5)");
        require(!res_short.phones.empty() && res_short.phones.front() == ".",
                "short utterance should start with '.' after prepend");

        gpt_sovits::FrontendResult res_short_en;
        require(frontend.process("hi", "en", nullptr, nullptr, nullptr, res_short_en), "short en");
        require_vec_eq(res_short_en.phones, {",", ".", "HH", "AY1"},
                       "short English < 6 phones ('.' prepend + cleaner ',' < 4 guard)");

        gpt_sovits::FrontendResult res_mix1;
        require(frontend.process("Hello 2025年你好", "zh", nullptr, nullptr, nullptr, res_mix1),
                "mixed Hello 2025年你好");
        // Verify 2025年 was normalized in Chinese (er4 / ling2 / nian2), not English "twenty twenty-five"
        require(contains_token(res_mix1.phones, "n") && contains_token(res_mix1.phones, "ian2"),
                "2025年 in Hello 2025年你好 should be routed as zh");

        gpt_sovits::FrontendResult res_mix2;
        require(frontend.process("第3版GPT-4发布", "zh", nullptr, nullptr, nullptr, res_mix2),
                "mixed 第3版GPT-4发布");
        require(contains_token(res_mix2.phones, "s") && contains_token(res_mix2.phones, "an1") &&
                    contains_token(res_mix2.phones, "F") && contains_token(res_mix2.phones, "AO1"),
                "第3版 -> zh and GPT-4 -> en in mixed mode");
    }
}

void test_yue_g2p(phonemizer::Phonemizer& ph) {
    ph.set_symbol_version(2);

    auto check_yue = [&](const std::string& input, const std::vector<std::string>& expected) {
        auto res = ph.process(input, "yue");
        verify_zh_invariants(res, "yue_g2p: " + input);
        require_vec_eq(res.phones, expected, "yue_g2p: " + input);
    };

    check_yue("佢個鋤頭太短啦。",
              {"Yk", "Yeoi5", "Yg", "Yo3", "Yc", "Yo4", "Yt", "Yau2", "Yt", "Yaai3", "Yd", "Yyun2", "Yl", "Yaa1", "."});
    check_yue("我哋去飲茶好唔好？",
              {"Yng", "Yo5", "Yd", "Yei6", "Yh", "Yeoi3", "Yj", "Yam2", "Yc", "Yaa4", "Yh", "You2", "Ym", "Ym4", "Yh", "You2", "?"});
    check_yue("今日天氣好靚，2025年3月。",
              {"Yg", "Yam1", "Yj", "Yat6", "Yt", "Yin1", "Yh", "Yei3", "Yh", "You2", "Yl", "Yeng3", ",",
               "Yj", "Yi6", "Yl", "Ying4", "Yj", "Yi6", "Yng", "Yg5", "Yn", "Yin4", "Ys", "Yaam1", "Yj", "Yyut6", "."});
    check_yue("銀行同埋步行",
              {"Yng", "Yan4", "Yh", "Yong4", "Yt", "Yung4", "Ym", "Yaai4", "Yb", "You6", "Yh", "Yang4"});

    // v1 does not include yue; cleaner.py falls back to dummy " " -> ","
    ph.set_symbol_version(1);
    require_vec_eq(ph.process("佢個鋤頭太短啦。", "yue").phones, {","}, "yue v1 fallback");
    ph.set_symbol_version(2);
}

void test_ko_g2p(phonemizer::Phonemizer& ph) {
    ph.set_symbol_version(2);

    require_vec_eq(
        ph.process("안녕하세요.", "ko").phones,
        {"ㅇ", "ㅏ", "ㄴ", "ㄴ", "ㅣ", "ㅓ", "ㅇ", "ㅎ", "ㅏ", "ㅅ", "ㅔ", "ㅇ", "ㅣ", "ㅗ", "."},
        "ko 안녕하세요.");
    require_vec_eq(
        ph.process("한국어 테스트입니다!", "ko").phones,
        {"ㅎ", "ㅏ", "ㄴ", "ㄱ", "ㅜ", "ㄱ", "ㅓ", "空", "ㅌ", "ㅔ", "ㅅ", "ㅡ", "ㅌ", "ㅡ", "ㅇ", "ㅣ", "ㅁ", "ㄴ", "ㅣ", "ㄷ", "ㅏ", "!"},
        "ko 한국어 테스트입니다!");
    require_vec_eq(
        ph.process("사과 3개 주세요.", "ko").phones,
        {"ㅅ", "ㅏ", "ㄱ", "ㅗ", "ㅏ", "空", "ㅅ", "ㅔ", "ㄱ", "ㅐ", "空", "ㅈ", "ㅜ", "ㅅ", "ㅔ", "ㅇ", "ㅣ", "ㅗ", "."},
        "ko 사과 3개 주세요.");
    require_vec_eq(
        ph.process("학교에 가요", "ko").phones,
        {"ㅎ", "ㅏ", "ㄱ", "ㄲ", "ㅣ", "ㅗ", "ㅇ", "ㅔ", "空", "ㄱ", "ㅏ", "ㅇ", "ㅣ", "ㅗ", "."},
        "ko 학교에 가요");
    require_vec_eq(
        ph.process("AI 모델", "ko").phones,
        {"ㅇ", "ㅔ", "ㅇ", "ㅣ", "ㅇ", "ㅏ", "ㅇ", "ㅣ", "空", "ㅁ", "ㅗ", "ㄷ", "ㅔ", "ㄹ", "."},
        "ko AI 모델");
    require_vec_eq(
        ph.process("2025년 5월 1일", "ko").phones,
        {"ㅇ", "ㅣ", "ㅊ", "ㅓ", "ㄴ", "ㅣ", "ㅅ", "ㅣ", "ㅂ", "ㅗ", "ㄴ", "ㅣ", "ㅓ", "ㄴ", "空",
         "ㅇ", "ㅗ", "ㅇ", "ㅜ", "ㅓ", "ㄹ", "空", "ㅇ", "ㅣ", "ㄹ", "ㅣ", "ㄹ", "."},
        "ko 2025년 5월 1일");
    require_vec_eq(
        ph.process("사과를 라면", "ko").phones,
        {"ㅅ", "ㅏ", "ㄱ", "ㅗ", "ㅏ", "ㄹ", "ㅡ", "ㄹ", "空", "ㄴ", "ㅏ", "ㅁ", "ㅣ", "ㅓ", "ㄴ", "."},
        "ko fix_g2pk2_error 를 -> ㄴ");

    // v1 does not include ko
    ph.set_symbol_version(1);
    require_vec_eq(ph.process("안녕하세요.", "ko").phones, {","}, "ko v1 fallback");
    ph.set_symbol_version(2);
}

void test_ja_g2p(phonemizer::Phonemizer& ph) {
    ph.set_symbol_version(2);

    require_vec_eq(
        ph.process("こんにちは。", "ja").phones,
        {"k", "o", "[", "N", "n", "i", "ch", "i", "w", "a", "."},
        "ja v2 こんにちは。");
    require_vec_eq(
        ph.process("今日はいい天気ですね！", "ja").phones,
        {"ky", "o", "]", "o", "w", "a", "UNK", "i", "]", "i", "UNK", "t", "e", "]", "N", "k", "i", "d", "e", "s", "u", "n", "e", "!"},
        "ja v2 今日はいい天気ですね！");
    require_vec_eq(
        ph.process("私は東京に行きます。", "ja").phones,
        {"w", "a", "[", "t", "a", "sh", "i", "w", "a", "UNK", "t", "o", "[", "o", "ky", "o", "o", "n", "i", "UNK", "i", "[", "k", "i", "m", "a", "]", "s", "u", "."},
        "ja v2 私は東京に行きます。");
    require_vec_eq(
        ph.process("ありがとうございます。", "ja").phones,
        {"a", "[", "r", "i", "]", "g", "a", "t", "o", "o", "UNK", "g", "o", "[", "z", "a", "i", "m", "a", "]", "s", "u", "."},
        "ja v2 ありがとうございます。");
    require_vec_eq(
        ph.process("これはテストです。", "ja").phones,
        {"k", "o", "[", "r", "e", "w", "a", "UNK", "t", "e", "]", "s", "u", "t", "o", "d", "e", "s", "u", "."},
        "ja v2 これはテストです。");
    require_vec_eq(
        ph.process("2025年3月15日", "ja").phones,
        {"n", "i", "[", "s", "e", "]", "N", "UNK", "n", "i", "]", "j", "u", "u", "UNK", "g", "o", "]", "n", "e", "N", "UNK",
         "s", "a", "]", "N", "g", "a", "ts", "u", "UNK", "j", "u", "[", "u", "UNK", "g", "o", "]", "n", "i", "ch", "i"},
        "ja v2 2025年3月15日");

    // v1 has no '[' or ']', mapping prosody markers to UNK
    ph.set_symbol_version(1);
    require_vec_eq(
        ph.process("こんにちは。", "ja").phones,
        {"k", "o", "UNK", "N", "n", "i", "ch", "i", "w", "a", "."},
        "ja v1 こんにちは。");
    ph.set_symbol_version(2);
}

void test_multilang_frontend_routing(gpt_sovits::GPTSoVITSFrontend& frontend) {
    frontend.set_symbol_version(2);

    {
        gpt_sovits::FrontendResult res;
        require(frontend.process("佢個鋤頭太短啦。", "all_yue", nullptr, nullptr, nullptr, res), "frontend all_yue");
        require(res.phones.size() == 15 && res.phone_ids.size() == 15 &&
                    res.bert_features.size() == 1024 * res.phones.size(),
                "all_yue result shapes");
        require(contains_token(res.phones, "Yeoi5"), "all_yue contains Yeoi5");
    }
    {
        gpt_sovits::FrontendResult res;
        require(frontend.process("안녕하세요.", "all_ko", nullptr, nullptr, nullptr, res), "frontend all_ko");
        require(res.phones.size() == 15 && res.bert_features.size() == 1024 * res.phones.size(),
                "all_ko result shapes");
        require(contains_token(res.phones, "ㅅ"), "all_ko contains ㅅ");
    }
    {
        gpt_sovits::FrontendResult res;
        require(frontend.process("こんにちは。", "all_ja", nullptr, nullptr, nullptr, res), "frontend all_ja");
        require(res.phones.size() == 11 && res.bert_features.size() == 1024 * res.phones.size(),
                "all_ja result shapes");
        require(contains_token(res.phones, "["), "all_ja v2 contains '['");
    }
    {
        // 4-language mix in auto: English + Japanese + Korean + Chinese ('你好' must route as zh!)
        gpt_sovits::FrontendResult res;
        require(frontend.process("Hello こんにちは 안녕 你好", "auto", nullptr, nullptr, nullptr, res), "frontend auto 4-lang");
        require(contains_token(res.phones, "HH") &&
                    contains_token(res.phones, "ch") &&
                    contains_token(res.phones, "ㅇ") &&
                    contains_token(res.phones, "n") &&
                    contains_token(res.phones, "i2") &&
                    contains_token(res.phones, "h") &&
                    contains_token(res.phones, "ao3"),
                "auto 4-lang mix routes en + ja + ko + zh");
    }
    {
        // Classic mixed sentence from upstream LangSegmenter
        gpt_sovits::FrontendResult res;
        require(frontend.process("MyGO?,你也喜欢まいご吗？", "auto", nullptr, nullptr, nullptr, res), "frontend auto MyGO");
        require(contains_token(res.phones, "M") &&
                    contains_token(res.phones, "n") &&
                    contains_token(res.phones, "i2") &&
                    contains_token(res.phones, "x") &&
                    contains_token(res.phones, "m") &&
                    contains_token(res.phones, "a") &&
                    contains_token(res.phones, "g"),
                "auto MyGO mix routes en + zh + ja + zh: got " + join_vec(res.phones));
        require(contains_token(res.phones, "a5") || contains_token(res.phones, "a2") || contains_token(res.phones, "a3"),
                "auto MyGO mix '吗' phoneme: got " + join_vec(res.phones));
    }
    {
        // Chinese + Japanese Kana + Chinese '和' + Korean + English
        gpt_sovits::FrontendResult res;
        require(frontend.process("Hello，今天我们来学习こんにちは和안녕하세요！", "auto", nullptr, nullptr, nullptr, res),
                "frontend auto zh+ja+和+ko+en");
        require(contains_token(res.phones, "HH") &&
                    contains_token(res.phones, "x") &&
                    contains_token(res.phones, "ve2") &&
                    contains_token(res.phones, "ch") &&
                    contains_token(res.phones, "e2") &&
                    contains_token(res.phones, "ㅅ"),
                "zh '和' stays Chinese between ja and ko");
    }
    {
        // Japanese Kanji+Kana clause followed by Chinese clause
        gpt_sovits::FrontendResult res;
        require(frontend.process("私は東京に行きます，然后去吃饭。", "auto", nullptr, nullptr, nullptr, res),
                "frontend auto ja+zh clauses");
        require(contains_token(res.phones, "w") &&
                    contains_token(res.phones, "sh") &&
                    contains_token(res.phones, "ky") &&
                    contains_token(res.phones, "r") &&
                    contains_token(res.phones, "an2") &&
                    contains_token(res.phones, "ch") &&
                    contains_token(res.phones, "ir1") &&
                    contains_token(res.phones, "f") &&
                    contains_token(res.phones, "an4"),
                "ja clause (東京) + zh clause (然后去吃饭) in same sentence");
    }
    {
        gpt_sovits::FrontendResult res;
        require(frontend.process("Hello，我哋去東京食ラーメン，好唔好？", "auto_yue", nullptr, nullptr, nullptr, res),
                "frontend auto_yue mix");
        require(contains_token(res.phones, "HH") &&
                    contains_token(res.phones, "Yeoi3") &&
                    contains_token(res.phones, "Yng") &&
                    contains_token(res.phones, "Yo5") &&
                    contains_token(res.phones, "r") &&
                    contains_token(res.phones, "m") &&
                    contains_token(res.phones, "N"),
                "auto_yue routes en + yue + ja + yue: got " + join_vec(res.phones));
    }
    {
        // Explicit zh mode must still split embedded ja Kana and ko Hangul instead of collapsing to UNK
        gpt_sovits::FrontendResult res;
        require(frontend.process("用日语叫ありがとう，用韩语叫감사합니다，用英语叫Thanks。", "zh", nullptr, nullptr, nullptr, res),
                "frontend zh explicit multi-script");
        require(!contains_token(res.phones, "UNK") &&
                    contains_token(res.phones, "g") &&
                    contains_token(res.phones, "ㅎ") &&
                    contains_token(res.phones, "TH"),
                "zh mode preserves embedded ja + ko + en without UNK");
    }
    {
        // Japanese date + hiragana in auto
        gpt_sovits::FrontendResult res;
        require(frontend.process("2025年3月15日に行きます", "auto", nullptr, nullptr, nullptr, res),
                "frontend auto ja date");
        require(contains_token(res.phones, "s") &&
                    contains_token(res.phones, "N") &&
                    contains_token(res.phones, "j") &&
                    contains_token(res.phones, "k"),
                "ja date 2025年3月15日に行きます routes as ja");
    }
}

} // namespace

int main() {
    try {
        const std::string dict_dir = "models/tts/gpt_sovits/resources/dictionaries";
        phonemizer::Phonemizer ph(dict_dir);
        gpt_sovits::GPTSoVITSFrontend frontend(dict_dir);
        require(frontend.initialize(), "frontend.initialize() failed");

        test_zh_normalization();
        test_tone_sandhi_and_zh_g2p(ph);
        test_en_normalization_and_g2p(ph);
        test_frontend_routing_and_segmentation(frontend);
        test_yue_g2p(ph);
        test_ko_g2p(ph);
        test_ja_g2p(ph);
        test_multilang_frontend_routing(frontend);

        std::cout << "All GPT-SoVITS frontend alignment tests passed!\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
