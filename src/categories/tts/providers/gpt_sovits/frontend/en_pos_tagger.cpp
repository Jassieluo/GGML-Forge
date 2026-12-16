#include "providers/gpt_sovits/frontend/en_pos_tagger.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <string_view>

namespace phonemizer {

namespace {

bool read_u16(std::ifstream& in, uint16_t& val) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&val), sizeof(val)));
}

bool read_u32(std::ifstream& in, uint32_t& val) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&val), sizeof(val)));
}

bool read_f32(std::ifstream& in, float& val) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&val), sizeof(val)));
}

bool read_str(std::ifstream& in, std::string& out) {
    uint16_t len = 0;
    if (!read_u16(in, len)) return false;
    out.resize(len);
    if (len == 0) return true;
    return static_cast<bool>(in.read(out.data(), len));
}

std::string suffix3(const std::string& s) {
    return s.size() <= 3 ? s : s.substr(s.size() - 3);
}

} // namespace

bool EnPosTagger::load(const std::string& bin_path) {
    loaded_ = false;
    classes_.clear();
    tagdict_.clear();
    weights_.clear();

    std::ifstream in(bin_path, std::ios::binary);
    if (!in.is_open()) return false;

    char magic[4] = {};
    if (!in.read(magic, 4) || std::memcmp(magic, "PTAG", 4) != 0) {
        return false;
    }

    uint32_t version = 0;
    if (!read_u32(in, version) || version != 1) {
        return false;
    }

    uint32_t num_classes = 0;
    if (!read_u32(in, num_classes) || num_classes == 0 || num_classes > 10000) {
        return false;
    }
    classes_.resize(num_classes);
    for (uint32_t i = 0; i < num_classes; ++i) {
        if (!read_str(in, classes_[i])) return false;
    }

    uint32_t num_tagdict = 0;
    if (!read_u32(in, num_tagdict)) return false;
    tagdict_.reserve(num_tagdict);
    for (uint32_t i = 0; i < num_tagdict; ++i) {
        std::string w;
        uint16_t cid = 0;
        if (!read_str(in, w) || !read_u16(in, cid) || cid >= num_classes) return false;
        tagdict_[std::move(w)] = cid;
    }

    uint32_t num_features = 0;
    if (!read_u32(in, num_features)) return false;
    weights_.reserve(num_features);
    for (uint32_t i = 0; i < num_features; ++i) {
        std::string feat;
        uint16_t num_w = 0;
        if (!read_str(in, feat) || !read_u16(in, num_w)) return false;
        std::vector<std::pair<uint16_t, float>> vec(num_w);
        for (uint16_t j = 0; j < num_w; ++j) {
            if (!read_u16(in, vec[j].first) || !read_f32(in, vec[j].second)) return false;
            if (vec[j].first >= num_classes) return false;
        }
        weights_[std::move(feat)] = std::move(vec);
    }

    loaded_ = true;
    return true;
}

std::string EnPosTagger::normalize(const std::string& word) {
    if (word.find('-') != std::string::npos && !word.empty() && word[0] != '-') {
        return "!HYPHEN";
    }
    if (word.size() == 4 &&
        std::all_of(word.begin(), word.end(), [](unsigned char c) { return std::isdigit(c); })) {
        return "!YEAR";
    }
    if (!word.empty() && std::isdigit(static_cast<unsigned char>(word[0]))) {
        return "!DIGITS";
    }
    std::string lower = word;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return lower;
}

std::string EnPosTagger::predict_token(
    size_t idx,
    const std::string& word,
    const std::vector<std::string>& context,
    const std::string& prev,
    const std::string& prev2
) const {
    const size_t ci = idx + 2;
    std::vector<double> scores(classes_.size(), 0.0);

    auto add_feat = [&](const std::string& feat) {
        auto it = weights_.find(feat);
        if (it == weights_.end()) return;
        for (const auto& [cid, w] : it->second) {
            scores[cid] += static_cast<double>(w);
        }
    };

    const std::string pref1 = word.empty() ? std::string("") : std::string(1, word[0]);
    add_feat("bias");
    add_feat("i suffix " + suffix3(word));
    add_feat("i pref1 " + pref1);
    add_feat("i-1 tag " + prev);
    add_feat("i-2 tag " + prev2);
    add_feat("i tag+i-2 tag " + prev + " " + prev2);
    add_feat("i word " + context[ci]);
    add_feat("i-1 tag+i word " + prev + " " + context[ci]);
    add_feat("i-1 word " + context[ci - 1]);
    add_feat("i-1 suffix " + suffix3(context[ci - 1]));
    add_feat("i-2 word " + context[ci - 2]);
    add_feat("i+1 word " + context[ci + 1]);
    add_feat("i+1 suffix " + suffix3(context[ci + 1]));
    add_feat("i+2 word " + context[ci + 2]);

    // classes_ is sorted ascending; >= picks the lexicographically largest label on ties,
    // matching Python max(classes, key=lambda l: (scores[l], l)).
    size_t best_c = 0;
    double best_score = scores[0];
    for (size_t c = 1; c < classes_.size(); ++c) {
        if (scores[c] >= best_score) {
            best_score = scores[c];
            best_c = c;
        }
    }
    return classes_[best_c];
}

std::vector<std::string> EnPosTagger::tag(const std::vector<std::string>& tokens) const {
    std::vector<std::string> tags;
    tags.reserve(tokens.size());
    if (!loaded_ || tokens.empty()) {
        return tags;
    }

    std::vector<std::string> context;
    context.reserve(tokens.size() + 4);
    context.emplace_back("-START-");
    context.emplace_back("-START2-");
    for (const auto& tok : tokens) {
        context.push_back(normalize(tok));
    }
    context.emplace_back("-END-");
    context.emplace_back("-END2-");

    std::string prev = "-START-";
    std::string prev2 = "-START2-";
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::string label;
        auto it = tagdict_.find(tokens[i]);
        if (it != tagdict_.end()) {
            label = classes_[it->second];
        } else {
            label = predict_token(i, tokens[i], context, prev, prev2);
        }
        tags.push_back(label);
        prev2 = prev;
        prev = label;
    }
    return tags;
}

} // namespace phonemizer
