#include "domains/text/tokenizers/sentencepiece.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include "io/fs.h"
#include <fstream>
#include <queue>

namespace domains::text {
namespace {

constexpr const char* kEscapedSpace = "\xE2\x96\x81"; // U+2581 '▁'

bool read_varint(const uint8_t* buf, size_t len, size_t& pos, uint64_t& out) {
    out = 0;
    unsigned shift = 0;
    while (pos < len) {
        const uint8_t b = buf[pos++];
        out |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) return true;
        shift += 7;
        if (shift >= 64) return false;
    }
    return false;
}

bool skip_field(const uint8_t* buf, size_t len, size_t& pos, uint32_t wt) {
    uint64_t v = 0;
    switch (wt) {
        case 0: return read_varint(buf, len, pos, v);
        case 1: if (pos + 8 > len) return false; pos += 8; return true;
        case 2: if (!read_varint(buf, len, pos, v) || pos + v > len) return false; pos += static_cast<size_t>(v); return true;
        case 5: if (pos + 4 > len) return false; pos += 4; return true;
        default: return false;
    }
}

size_t utf8_char_len(unsigned char b0) {
    if (b0 < 0x80u) return 1;
    if ((b0 & 0xE0u) == 0xC0u) return 2;
    if ((b0 & 0xF0u) == 0xE0u) return 3;
    if ((b0 & 0xF8u) == 0xF0u) return 4;
    return 1;
}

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

uint32_t xcda_get_base(const std::vector<uint32_t>& arr, size_t idx) {
    const uint32_t p = arr[idx];
    return (p >> 10) << ((p & (1u << 9)) >> 6);
}
uint32_t xcda_get_lcheck(const std::vector<uint32_t>& arr, size_t idx) {
    return arr[idx] & ((1u << 31) | 0xffu);
}
bool xcda_get_leaf(const std::vector<uint32_t>& arr, size_t idx) {
    return ((arr[idx] >> 8) & 1u) != 0;
}
uint32_t xcda_get_value(const std::vector<uint32_t>& arr, size_t idx) {
    return arr[idx] & ((1u << 31) - 1u);
}

} // namespace

bool SentencePieceTokenizer::load_from_path(const std::string& path, std::string& error) {
    loaded_ = false;
    pieces_.clear();
    piece_to_id_.clear();
    user_defined_sorted_.clear();
    xcda_array_.clear();
    prefix_replacements_.clear();
    add_dummy_prefix_ = true;
    remove_extra_whitespaces_ = true;
    escape_whitespaces_ = true;
    unk_id_ = 0;
    bos_id_ = 1;
    eos_id_ = 2;
    pad_id_ = -1;
    std::fill(std::begin(byte_token_ids_), std::end(byte_token_ids_), -1);

    std::filesystem::path model_path = io::utf8_to_path(path);
    if (std::filesystem::is_directory(model_path)) {
        model_path /= "tokenizer.model";
    }
    std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        error = "failed to open SentencePiece model: " + model_path.string();
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        error = "empty SentencePiece model: " + model_path.string();
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
        error = "failed to read SentencePiece model";
        return false;
    }

    size_t pos = 0;
    const size_t len = raw.size();
    while (pos < len) {
        uint64_t tag = 0;
        if (!read_varint(raw.data(), len, pos, tag)) {
            error = "corrupt protobuf tag in SentencePiece model";
            return false;
        }
        const uint32_t fnum = static_cast<uint32_t>(tag >> 3);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);

        if (fnum == 1 && wt == 2) {
            uint64_t sub_len = 0;
            if (!read_varint(raw.data(), len, pos, sub_len) || pos + sub_len > len) {
                error = "corrupt SentencePiece record";
                return false;
            }
            const size_t end = pos + static_cast<size_t>(sub_len);
            PieceInfo info;
            while (pos < end) {
                uint64_t stag = 0;
                if (!read_varint(raw.data(), end, pos, stag)) break;
                const uint32_t sf = static_cast<uint32_t>(stag >> 3);
                const uint32_t swt = static_cast<uint32_t>(stag & 7u);
                if (sf == 1 && swt == 2) {
                    uint64_t sl = 0;
                    if (!read_varint(raw.data(), end, pos, sl) || pos + sl > end) break;
                    info.text.assign(reinterpret_cast<const char*>(raw.data() + pos), static_cast<size_t>(sl));
                    pos += static_cast<size_t>(sl);
                } else if (sf == 2 && swt == 5) {
                    if (pos + 4 > end) break;
                    std::memcpy(&info.score, raw.data() + pos, 4);
                    pos += 4;
                } else if (sf == 3 && swt == 0) {
                    uint64_t tval = 0;
                    if (!read_varint(raw.data(), end, pos, tval)) break;
                    info.type = static_cast<int>(tval);
                } else {
                    if (!skip_field(raw.data(), end, pos, swt)) break;
                }
            }
            pos = end;
            const int32_t id = static_cast<int32_t>(pieces_.size());
            piece_to_id_[info.text] = id;
            if (info.type == 2) {
                unk_id_ = id;
            } else if (info.type == 4 && !info.text.empty()) {
                user_defined_sorted_.push_back(info.text);
            } else if (info.type == 6 && info.text.size() == 6 &&
                       info.text.compare(0, 3, "<0x") == 0 && info.text.back() == '>') {
                unsigned byte_val = 0;
                if (std::sscanf(info.text.c_str(), "<0x%02X>", &byte_val) == 1 && byte_val < 256) {
                    byte_token_ids_[byte_val] = id;
                }
            }
            pieces_.push_back(std::move(info));
        } else if (fnum == 2 && wt == 2) {
            uint64_t sub_len = 0;
            if (!read_varint(raw.data(), len, pos, sub_len) || pos + sub_len > len) {
                error = "corrupt trainer_spec";
                return false;
            }
            const size_t end = pos + static_cast<size_t>(sub_len);
            while (pos < end) {
                uint64_t stag = 0;
                if (!read_varint(raw.data(), end, pos, stag)) break;
                const uint32_t sf = static_cast<uint32_t>(stag >> 3);
                const uint32_t swt = static_cast<uint32_t>(stag & 7u);
                if (swt == 0 && (sf == 40 || sf == 41 || sf == 42 || sf == 43)) {
                    uint64_t v = 0;
                    read_varint(raw.data(), end, pos, v);
                    const int32_t iv = static_cast<int32_t>(v);
                    if (sf == 40) unk_id_ = iv;
                    else if (sf == 41) bos_id_ = iv;
                    else if (sf == 42) eos_id_ = iv;
                    else if (sf == 43) pad_id_ = iv;
                } else {
                    if (!skip_field(raw.data(), end, pos, swt)) break;
                }
            }
            pos = end;
        } else if (fnum == 3 && wt == 2) {
            uint64_t sub_len = 0;
            if (!read_varint(raw.data(), len, pos, sub_len) || pos + sub_len > len) {
                error = "corrupt normalizer_spec";
                return false;
            }
            const size_t end = pos + static_cast<size_t>(sub_len);
            while (pos < end) {
                uint64_t stag = 0;
                if (!read_varint(raw.data(), end, pos, stag)) break;
                const uint32_t sf = static_cast<uint32_t>(stag >> 3);
                const uint32_t swt = static_cast<uint32_t>(stag & 7u);
                if (sf == 2 && swt == 2) {
                    uint64_t sl = 0;
                    if (!read_varint(raw.data(), end, pos, sl) || pos + sl > end) break;
                    if (sl >= 4) {
                        uint32_t xcda_bytes = 0;
                        std::memcpy(&xcda_bytes, raw.data() + pos, 4);
                        if (4 + xcda_bytes <= sl) {
                            xcda_array_.resize(xcda_bytes / sizeof(uint32_t));
                            std::memcpy(xcda_array_.data(), raw.data() + pos + 4, xcda_bytes);
                            prefix_replacements_.assign(
                                reinterpret_cast<const char*>(raw.data() + pos + 4 + xcda_bytes),
                                static_cast<size_t>(sl - 4 - xcda_bytes));
                        }
                    }
                    pos += static_cast<size_t>(sl);
                } else if (sf == 3 && swt == 0) {
                    uint64_t v = 1;
                    read_varint(raw.data(), end, pos, v);
                    add_dummy_prefix_ = (v != 0);
                } else if (sf == 4 && swt == 0) {
                    uint64_t v = 1;
                    read_varint(raw.data(), end, pos, v);
                    remove_extra_whitespaces_ = (v != 0);
                } else if (sf == 5 && swt == 0) {
                    uint64_t v = 1;
                    read_varint(raw.data(), end, pos, v);
                    escape_whitespaces_ = (v != 0);
                } else {
                    if (!skip_field(raw.data(), end, pos, swt)) break;
                }
            }
            pos = end;
        } else {
            if (!skip_field(raw.data(), len, pos, wt)) {
                error = "failed to skip field in SentencePiece model";
                return false;
            }
        }
    }

    if (pieces_.empty()) {
        error = "no pieces parsed from SentencePiece model";
        return false;
    }

    std::sort(user_defined_sorted_.begin(), user_defined_sorted_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

    loaded_ = true;
    return true;
}

int32_t SentencePieceTokenizer::piece_to_id(const std::string& piece) const {
    const auto it = piece_to_id_.find(piece);
    return (it != piece_to_id_.end()) ? it->second : unk_id_;
}

std::string SentencePieceTokenizer::id_to_piece(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= pieces_.size()) return {};
    return pieces_[static_cast<size_t>(id)].text;
}

int SentencePieceTokenizer::piece_type(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= pieces_.size()) return 0;
    return pieces_[static_cast<size_t>(id)].type;
}

std::string SentencePieceTokenizer::normalize_text(const std::string& input) const {
    if (input.empty()) return {};

    std::string out;
    out.reserve(input.size() * 2 + 8);
    const std::string space = escape_whitespaces_ ? kEscapedSpace : " ";
    bool is_space_prepended = false;
    bool processing_non_ws = false;

    for (size_t offset = 0; offset < input.size();) {
        const char* rep_ptr = nullptr;
        size_t rep_len = 0;
        size_t consumed = 0;

        for (const auto& ud : user_defined_sorted_) {
            if (offset + ud.size() <= input.size() && input.compare(offset, ud.size(), ud) == 0) {
                rep_ptr = input.data() + offset;
                rep_len = ud.size();
                consumed = ud.size();
                break;
            }
        }

        if (consumed == 0 && !xcda_array_.empty()) {
            size_t longest_len = 0;
            size_t longest_rep_off = 0;
            uint32_t node = xcda_get_base(xcda_array_, 0);
            for (size_t p = offset; p < input.size(); ++p) {
                const unsigned char c = static_cast<unsigned char>(input[p]);
                if (c == 0) break;
                node ^= c;
                if (node >= xcda_array_.size() || xcda_get_lcheck(xcda_array_, node) != c) break;
                const bool is_leaf = xcda_get_leaf(xcda_array_, node);
                node ^= xcda_get_base(xcda_array_, node);
                if (is_leaf) {
                    longest_len = p - offset + 1;
                    if (node < xcda_array_.size()) {
                        longest_rep_off = xcda_get_value(xcda_array_, node);
                    }
                }
            }
            if (longest_len > 0 && longest_rep_off < prefix_replacements_.size()) {
                rep_ptr = prefix_replacements_.data() + longest_rep_off;
                rep_len = std::strlen(rep_ptr);
                consumed = longest_len;
            }
        }

        if (consumed == 0) {
            size_t next_off = offset;
            decode_utf8_cp(input, offset, next_off);
            rep_ptr = input.data() + offset;
            rep_len = next_off - offset;
            consumed = rep_len;
        }

        for (size_t i = 0; i < rep_len; ++i) {
            const char c = rep_ptr[i];
            if (c != ' ') {
                if (!processing_non_ws) {
                    processing_non_ws = true;
                    if ((add_dummy_prefix_ && !is_space_prepended) || remove_extra_whitespaces_) {
                        out.append(space);
                        is_space_prepended = true;
                    }
                }
                out.push_back(c);
            } else {
                if (processing_non_ws) processing_non_ws = false;
                if (!remove_extra_whitespaces_) out.append(space);
            }
        }

        offset += consumed;
    }

    return out;
}

void SentencePieceTokenizer::bpe_encode_segment(const std::string& seg, std::vector<int32_t>& out) const {
    if (seg.empty()) return;

    struct Symbol {
        size_t off = 0;
        size_t n = 0;
        int prev = -1;
        int next = -1;
    };
    struct Bigram {
        int left = -1;
        int right = -1;
        float score = -1e30f;
        size_t size = 0;
    };
    struct Cmp {
        bool operator()(const Bigram& a, const Bigram& b) const {
            return (a.score < b.score) || (a.score == b.score && a.left > b.left);
        }
    };

    std::vector<Symbol> syms;
    size_t off = 0;
    int idx = 0;
    while (off < seg.size()) {
        const size_t cl = std::min(utf8_char_len(static_cast<unsigned char>(seg[off])), seg.size() - off);
        Symbol s;
        s.off = off;
        s.n = cl;
        s.prev = idx - 1;
        off += cl;
        s.next = (off == seg.size()) ? -1 : idx + 1;
        syms.push_back(s);
        ++idx;
    }

    std::priority_queue<Bigram, std::vector<Bigram>, Cmp> pq;
    auto try_add = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        const std::string merged = seg.substr(syms[l].off, syms[l].n + syms[r].n);
        const auto it = piece_to_id_.find(merged);
        if (it == piece_to_id_.end()) return;
        const int32_t tid = it->second;
        if (pieces_[tid].type != 1) return;
        pq.push(Bigram{l, r, pieces_[tid].score, merged.size()});
    };

    for (size_t i = 1; i < syms.size(); ++i) {
        try_add(static_cast<int>(i - 1), static_cast<int>(i));
    }

    while (!pq.empty()) {
        const Bigram bg = pq.top();
        pq.pop();
        Symbol& ls = syms[bg.left];
        Symbol& rs = syms[bg.right];
        if (ls.n == 0 || rs.n == 0 || ls.n + rs.n != bg.size) continue;
        ls.n += rs.n;
        rs.n = 0;
        ls.next = rs.next;
        if (rs.next >= 0) syms[rs.next].prev = bg.left;
        try_add(ls.prev, bg.left);
        try_add(bg.left, ls.next);
    }

    for (int i = 0; i != -1; i = syms[i].next) {
        const Symbol& s = syms[i];
        const std::string piece = seg.substr(s.off, s.n);
        const auto it = piece_to_id_.find(piece);
        if (it != piece_to_id_.end()) {
            out.push_back(it->second);
        } else {
            for (size_t j = 0; j < piece.size(); ++j) {
                const int32_t bid = byte_token_ids_[static_cast<unsigned char>(piece[j])];
                out.push_back(bid >= 0 ? bid : unk_id_);
            }
        }
    }
}

std::vector<int32_t> SentencePieceTokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;

    const std::string norm = normalize_text(text);
    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < norm.size()) {
        bool matched_ud = false;
        for (const auto& ud : user_defined_sorted_) {
            if (pos + ud.size() <= norm.size() && norm.compare(pos, ud.size(), ud) == 0) {
                if (pos > seg_start) {
                    bpe_encode_segment(norm.substr(seg_start, pos - seg_start), out);
                }
                const auto it = piece_to_id_.find(ud);
                out.push_back(it != piece_to_id_.end() ? it->second : unk_id_);
                pos += ud.size();
                seg_start = pos;
                matched_ud = true;
                break;
            }
        }
        if (!matched_ud) ++pos;
    }
    if (norm.size() > seg_start) {
        bpe_encode_segment(norm.substr(seg_start), out);
    }
    return out;
}

std::string SentencePieceTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string raw;
    for (int32_t id : ids) {
        if (id >= 0 && static_cast<size_t>(id) < pieces_.size()) {
            const auto& p = pieces_[static_cast<size_t>(id)];
            if (p.type == 6 && p.text.size() == 6 && p.text.compare(0, 3, "<0x") == 0) {
                unsigned b = 0;
                if (std::sscanf(p.text.c_str(), "<0x%02X>", &b) == 1) {
                    raw.push_back(static_cast<char>(b));
                }
            } else if (p.type != 3) {
                raw += p.text;
            }
        }
    }
    std::string out;
    const size_t sp_len = std::strlen(kEscapedSpace);
    for (size_t i = 0; i < raw.size();) {
        if (i + sp_len <= raw.size() && raw.compare(i, sp_len, kEscapedSpace) == 0) {
            out.push_back(' ');
            i += sp_len;
        } else {
            out.push_back(raw[i++]);
        }
    }
    if (!out.empty() && out.front() == ' ') out.erase(out.begin());
    return out;
}

} // namespace domains::text
