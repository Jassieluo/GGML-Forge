#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace phonemizer {

class EnWordSegmenter {
public:
    bool load(const std::string& unigrams_path, const std::string& bigrams_path);
    bool is_loaded() const { return loaded_; }

    std::vector<std::string> segment(const std::string& text) const;

private:
    double score(const std::string& word, const std::string* previous = nullptr) const;
    static std::string clean(const std::string& text);

    bool loaded_ = false;
    std::unordered_map<std::string, double> unigrams_;
    std::unordered_map<std::string, double> bigrams_;
};

} // namespace phonemizer
