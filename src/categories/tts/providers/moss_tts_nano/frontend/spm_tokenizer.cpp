#include "frontend/spm_tokenizer.h"

#include <cctype>
#include <utility>

namespace moss_tts_nano {
namespace {

uint32_t decode_utf8_cp(const std::string& s, size_t pos, size_t& next_pos) {
    const unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80u) {
        next_pos = pos + 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        next_pos = pos + 2;
        return ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3Fu);
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        next_pos = pos + 3;
        return ((b0 & 0x0Fu) << 12) |
               ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6) |
               (static_cast<unsigned char>(s[pos + 2]) & 0x3Fu);
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        next_pos = pos + 4;
        return ((b0 & 0x07u) << 18) |
               ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12) |
               ((static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6) |
               (static_cast<unsigned char>(s[pos + 3]) & 0x3Fu);
    }
    next_pos = pos + 1;
    return b0;
}

bool contains_cjk(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        size_t next = i;
        const uint32_t cp = decode_utf8_cp(s, i, next);
        if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
            (cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0xAC00u && cp <= 0xD7AFu)) {
            return true;
        }
        i = next;
    }
    return false;
}

std::string trim_ascii(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool is_sentence_end_cp(uint32_t cp) {
    return cp == '.' || cp == '!' || cp == '?' || cp == ';' ||
           cp == 0x3002 || cp == 0xFF01 || cp == 0xFF1F || cp == 0xFF1B;
}

bool is_clause_split_cp(uint32_t cp) {
    return cp == ',' || cp == ':' || cp == ';' ||
           cp == 0xFF0C || cp == 0x3001 || cp == 0xFF1B || cp == 0xFF1A;
}

bool is_closing_punct_cp(uint32_t cp) {
    return cp == '"' || cp == '\'' || cp == ')' || cp == ']' || cp == '}' ||
           cp == 0x201D || cp == 0x2019 || cp == 0xFF09 || cp == 0x3011 ||
           cp == 0x300B || cp == 0x300D || cp == 0x300F;
}

} // namespace

std::vector<int32_t> SpmTokenizer::build_user_prompt_prefix(int im_start_id) const {
    std::vector<int32_t> out = {im_start_id};
    const auto role = encode("user\n");
    const auto hdr = encode("<user_inst>\n- Reference(s):\n");
    out.insert(out.end(), role.begin(), role.end());
    out.insert(out.end(), hdr.begin(), hdr.end());
    return out;
}

std::vector<int32_t> SpmTokenizer::build_user_prompt_after_reference() const {
    return encode(
        "\n- Instruction:\nNone\n"
        "- Tokens:\nNone\n"
        "- Quality:\nNone\n"
        "- Sound Event:\nNone\n"
        "- Ambient Sound:\nNone\n"
        "- Language:\nNone\n"
        "- Text:\n");
}

std::vector<int32_t> SpmTokenizer::build_assistant_prompt_prefix(int im_start_id, int im_end_id) const {
    std::vector<int32_t> out = encode("\n</user_inst>");
    out.push_back(im_end_id);
    const auto turn = encode("\n");
    out.insert(out.end(), turn.begin(), turn.end());
    out.push_back(im_start_id);
    const auto role = encode("assistant\n");
    out.insert(out.end(), role.begin(), role.end());
    return out;
}

std::vector<int32_t> SpmTokenizer::build_voice_clone_prompt(
    const std::string& text,
    const int32_t* ref_codes,
    int ref_frames,
    int n_vq,
    int& out_seq_len) const {
    std::vector<int32_t> prefix = build_user_prompt_prefix(kImStartId);
    prefix.push_back(kAudioStartId);

    std::vector<int32_t> suffix = {kAudioEndId};
    const auto after_ref = build_user_prompt_after_reference();
    const auto text_ids = encode(text);
    const auto asst_prefix = build_assistant_prompt_prefix(kImStartId, kImEndId);
    suffix.insert(suffix.end(), after_ref.begin(), after_ref.end());
    suffix.insert(suffix.end(), text_ids.begin(), text_ids.end());
    suffix.insert(suffix.end(), asst_prefix.begin(), asst_prefix.end());
    suffix.push_back(kAudioStartId);

    const int width = n_vq + 1;
    out_seq_len = static_cast<int>(prefix.size()) + ref_frames + static_cast<int>(suffix.size());
    std::vector<int32_t> rows(static_cast<size_t>(out_seq_len) * width, kAudioPadId);

    auto write_text = [&](int row_off, const std::vector<int32_t>& ids) {
        for (size_t i = 0; i < ids.size(); ++i) {
            rows[static_cast<size_t>(row_off + i) * width + 0] = ids[i];
        }
    };
    write_text(0, prefix);
    for (int f = 0; f < ref_frames; ++f) {
        const size_t dst = static_cast<size_t>(prefix.size() + f) * width;
        rows[dst + 0] = kAudioUserSlotId;
        for (int ch = 0; ch < n_vq; ++ch) {
            rows[dst + 1 + ch] = ref_codes[static_cast<size_t>(f) * n_vq + ch];
        }
    }
    write_text(static_cast<int>(prefix.size()) + ref_frames, suffix);
    return rows;
}

std::vector<int32_t> SpmTokenizer::build_continuation_prompt(
    const std::string& text,
    const std::string& prompt_text,
    const int32_t* prompt_codes,
    int prompt_frames,
    int n_vq,
    int& out_seq_len) const {
    const std::string effective = prompt_text.empty() ? text : (prompt_text + text);
    std::vector<int32_t> prompt_ids = build_user_prompt_prefix(kImStartId);
    const auto none_ids = encode("None");
    const auto after_ref = build_user_prompt_after_reference();
    const auto txt_ids = encode(effective);
    const auto asst_prefix = build_assistant_prompt_prefix(kImStartId, kImEndId);

    prompt_ids.insert(prompt_ids.end(), none_ids.begin(), none_ids.end());
    prompt_ids.insert(prompt_ids.end(), after_ref.begin(), after_ref.end());
    prompt_ids.insert(prompt_ids.end(), txt_ids.begin(), txt_ids.end());
    prompt_ids.insert(prompt_ids.end(), asst_prefix.begin(), asst_prefix.end());
    prompt_ids.push_back(kAudioStartId);

    const int width = n_vq + 1;
    out_seq_len = static_cast<int>(prompt_ids.size()) + prompt_frames;
    std::vector<int32_t> rows(static_cast<size_t>(out_seq_len) * width, kAudioPadId);
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        rows[i * width + 0] = prompt_ids[i];
    }
    for (int f = 0; f < prompt_frames; ++f) {
        const size_t dst = static_cast<size_t>(prompt_ids.size() + f) * width;
        rows[dst + 0] = kAudioAssistantSlotId;
        for (int ch = 0; ch < n_vq; ++ch) {
            rows[dst + 1 + ch] = prompt_codes[static_cast<size_t>(f) * n_vq + ch];
        }
    }
    return rows;
}

std::vector<std::string> SpmTokenizer::split_text_for_voice_clone(
    const std::string& raw_text,
    int max_tokens) const {
    std::string norm = trim_ascii(raw_text);
    if (norm.empty()) return {};
    for (char& c : norm) {
        if (c == '\n' || c == '\r') c = ' ';
    }
    std::string collapsed;
    collapsed.reserve(norm.size());
    for (char c : norm) {
        if (c == ' ' && !collapsed.empty() && collapsed.back() == ' ') continue;
        collapsed.push_back(c);
    }
    norm.swap(collapsed);

    if (contains_cjk(norm)) {
        size_t i = 0;
        uint32_t last_cp = 0;
        while (i < norm.size()) {
            last_cp = decode_utf8_cp(norm, i, i);
        }
        if (!is_sentence_end_cp(last_cp)) norm += "\xE3\x80\x82"; // 。
    } else {
        if (!norm.empty() && std::islower(static_cast<unsigned char>(norm[0]))) {
            norm[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(norm[0])));
        }
        if (!norm.empty() && std::isalnum(static_cast<unsigned char>(norm.back()))) {
            norm.push_back('.');
        }
    }

    if (max_tokens <= 0) return {norm};

    auto split_by = [&](const std::string& src, bool sentence_mode) {
        std::vector<std::string> out;
        std::string cur;
        for (size_t i = 0; i < src.size();) {
            size_t nxt = i;
            const uint32_t cp = decode_utf8_cp(src, i, nxt);
            cur.append(src, i, nxt - i);
            const bool is_split = sentence_mode ? is_sentence_end_cp(cp) : is_clause_split_cp(cp);
            if (is_split) {
                while (nxt < src.size()) {
                    size_t la = nxt;
                    const uint32_t lcp = decode_utf8_cp(src, nxt, la);
                    if (!is_closing_punct_cp(lcp)) break;
                    cur.append(src, nxt, la - nxt);
                    nxt = la;
                }
                const std::string s = trim_ascii(cur);
                if (!s.empty()) out.push_back(s);
                cur.clear();
                while (nxt < src.size() && std::isspace(static_cast<unsigned char>(src[nxt]))) ++nxt;
            }
            i = nxt;
        }
        const std::string tail = trim_ascii(cur);
        if (!tail.empty()) out.push_back(tail);
        return out;
    };

    std::vector<std::string> sents = split_by(norm, true);
    if (sents.empty()) sents.push_back(norm);

    std::vector<std::pair<int, std::string>> slices;
    for (const auto& sent : sents) {
        const int ntok = static_cast<int>(encode(sent).size());
        if (ntok <= max_tokens) {
            slices.emplace_back(ntok, sent);
            continue;
        }
        auto clauses = split_by(sent, false);
        if (clauses.size() <= 1) clauses = {sent};
        for (const auto& cl : clauses) {
            const int ctok = static_cast<int>(encode(cl).size());
            if (ctok <= max_tokens) {
                slices.emplace_back(ctok, cl);
                continue;
            }
            std::string rem = cl;
            while (!rem.empty()) {
                if (static_cast<int>(encode(rem).size()) <= max_tokens) {
                    slices.emplace_back(static_cast<int>(encode(rem).size()), rem);
                    break;
                }
                size_t cut = 0;
                std::string acc;
                for (size_t i = 0; i < rem.size();) {
                    size_t nxt = i;
                    decode_utf8_cp(rem, i, nxt);
                    const std::string cand = rem.substr(0, nxt);
                    if (!acc.empty() && static_cast<int>(encode(cand).size()) > max_tokens) break;
                    acc = cand;
                    cut = nxt;
                    i = nxt;
                }
                if (cut == 0) {
                    size_t nxt = 0;
                    decode_utf8_cp(rem, 0, nxt);
                    cut = nxt;
                    acc = rem.substr(0, cut);
                }
                slices.emplace_back(static_cast<int>(encode(acc).size()), trim_ascii(acc));
                rem = trim_ascii(rem.substr(cut));
            }
        }
    }

    std::vector<std::string> chunks;
    std::string cur_chunk;
    int cur_tok = 0;
    for (const auto& [ntok, s] : slices) {
        if (cur_chunk.empty()) {
            cur_chunk = s;
            cur_tok = ntok;
        } else if (cur_tok + ntok > max_tokens) {
            chunks.push_back(cur_chunk);
            cur_chunk = s;
            cur_tok = ntok;
        } else {
            const bool cjk = contains_cjk(cur_chunk) || contains_cjk(s);
            cur_chunk = cjk ? (cur_chunk + s) : (cur_chunk + " " + s);
            cur_tok = static_cast<int>(encode(cur_chunk).size());
        }
    }
    if (!cur_chunk.empty()) chunks.push_back(cur_chunk);
    return chunks;
}

} // namespace moss_tts_nano
