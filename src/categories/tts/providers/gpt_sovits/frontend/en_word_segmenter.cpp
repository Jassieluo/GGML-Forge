#include "providers/gpt_sovits/frontend/en_word_segmenter.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <utility>

namespace phonemizer {

namespace {

constexpr double kTotalCorpus = 1024908267229.0;
constexpr size_t kWordLimit = 24;

bool parse_freq_file(const std::string& path, std::unordered_map<std::string, double>& out) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;
        std::string key = line.substr(0, tab);
        double val = std::strtod(line.c_str() + tab + 1, nullptr);
        out.emplace(std::move(key), val);
    }
    return !out.empty();
}

} // namespace

bool EnWordSegmenter::load(const std::string& unigrams_path, const std::string& bigrams_path) {
    loaded_ = false;
    unigrams_.clear();
    bigrams_.clear();
    unigrams_.reserve(340000);
    bigrams_.reserve(300000);
    if (!parse_freq_file(unigrams_path, unigrams_) ||
        !parse_freq_file(bigrams_path, bigrams_)) {
        unigrams_.clear();
        bigrams_.clear();
        return false;
    }
    loaded_ = true;
    return true;
}

std::string EnWordSegmenter::clean(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) {
        unsigned char lc = static_cast<unsigned char>(std::tolower(c));
        if ((lc >= 'a' && lc <= 'z') || (lc >= '0' && lc <= '9')) {
            out.push_back(static_cast<char>(lc));
        }
    }
    return out;
}

double EnWordSegmenter::score(const std::string& word, const std::string* previous) const {
    if (!previous) {
        auto it = unigrams_.find(word);
        if (it != unigrams_.end()) {
            return it->second / kTotalCorpus;
        }
        return 10.0 / (kTotalCorpus * std::pow(10.0, static_cast<double>(word.size())));
    }

    auto prev_it = unigrams_.find(*previous);
    if (prev_it != unigrams_.end()) {
        std::string bg;
        bg.reserve(previous->size() + 1 + word.size());
        bg.append(*previous);
        bg.push_back(' ');
        bg.append(word);
        auto bg_it = bigrams_.find(bg);
        if (bg_it != bigrams_.end()) {
            return bg_it->second / kTotalCorpus / score(*previous, nullptr);
        }
    }
    return score(word, nullptr);
}

std::vector<std::string> EnWordSegmenter::segment(const std::string& text) const {
    if (!loaded_) return {};
    const std::string cleaned = clean(text);
    if (cleaned.empty()) return {};

    struct SearchResult {
        double log_prob = 0.0;
        std::vector<std::string> words;
    };

    std::unordered_map<std::string, SearchResult> memo;

    auto run_search = [&](const std::string& str) -> SearchResult {
        auto self = [&](auto& rec, const std::string& cur, const std::string& prev) -> SearchResult {
            if (cur.empty()) {
                return {0.0, {}};
            }
            const std::string memo_key = cur + '\x1f' + prev;
            auto mit = memo.find(memo_key);
            if (mit != memo.end()) {
                return mit->second;
            }

            SearchResult best;
            best.log_prob = -std::numeric_limits<double>::infinity();
            const size_t max_pos = std::min(cur.size(), kWordLimit);
            for (size_t pos = 1; pos <= max_pos; ++pos) {
                std::string prefix = cur.substr(0, pos);
                std::string suffix = cur.substr(pos);
                const double prefix_score = std::log10(score(prefix, &prev));
                SearchResult sub = rec(rec, suffix, prefix);
                const double total = prefix_score + sub.log_prob;
                if (total > best.log_prob) {
                    best.log_prob = total;
                    best.words.clear();
                    best.words.reserve(1 + sub.words.size());
                    best.words.push_back(std::move(prefix));
                    best.words.insert(best.words.end(), sub.words.begin(), sub.words.end());
                }
            }
            memo.emplace(memo_key, best);
            return best;
        };
        return self(self, str, "<s>");
    };

    std::vector<std::string> result;
    constexpr size_t kChunkSize = 250;
    std::string prefix;
    for (size_t offset = 0; offset < cleaned.size(); offset += kChunkSize) {
        const std::string chunk = cleaned.substr(offset, kChunkSize);
        SearchResult sr = run_search(prefix + chunk);
        if (sr.words.size() > 5) {
            const size_t keep_from = sr.words.size() - 5;
            for (size_t i = 0; i < keep_from; ++i) {
                result.push_back(std::move(sr.words[i]));
            }
            prefix.clear();
            for (size_t i = keep_from; i < sr.words.size(); ++i) {
                prefix += sr.words[i];
            }
        } else {
            prefix.clear();
            for (const auto& w : sr.words) prefix += w;
        }
    }
    if (!prefix.empty()) {
        SearchResult sr = run_search(prefix);
        for (auto& w : sr.words) {
            result.push_back(std::move(w));
        }
    }
    return result;
}

} // namespace phonemizer
