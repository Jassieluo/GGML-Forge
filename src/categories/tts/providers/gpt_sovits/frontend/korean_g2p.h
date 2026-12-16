#pragma once

#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace phonemizer {

class KoreanG2P {
public:
    bool load(const std::string& idioms_path, const std::string& table_path);
    bool is_loaded() const { return !table_rules_.empty(); }

    std::vector<std::string> process(
        const std::string& text,
        const std::unordered_set<std::string>& symbols
    ) const;

private:
    struct TableRule {
        char32_t coda = 0;
        bool is_nonword_end = false;
        bool optional_space = false;
        char32_t onset = 0;
        std::u32string replacement; // may contain U'\1' placeholder for optional space
    };

    std::vector<std::pair<std::u32string, std::u32string>> idioms_;
    std::vector<TableRule> table_rules_;
};

} // namespace phonemizer
