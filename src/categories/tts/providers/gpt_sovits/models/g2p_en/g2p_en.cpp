#include "providers/gpt_sovits/models/g2p_en/g2p_en.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "io/gguf.h"
#include "io/load.h"
#include "ops/ops.h"
#include "runtime/executor.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <vector>

namespace gpt_sovits {

namespace {

constexpr int kPhonemeVocabSize = 74;
constexpr int32_t kGraphemeUnk = 1;
constexpr int32_t kGraphemeEos = 2;
constexpr int32_t kPhonemeBos = 2; // <s>
constexpr int32_t kPhonemeEos = 3; // </s>

int32_t encode_grapheme(char ch) {
    const unsigned char lower = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(ch)));
    if (lower >= 'a' && lower <= 'z') {
        return 3 + static_cast<int32_t>(lower - 'a');
    }
    return kGraphemeUnk;
}

const std::array<const char*, kPhonemeVocabSize>& phoneme_vocab() {
    static const std::array<const char*, kPhonemeVocabSize> kVocab = {{
        "<pad>", "<unk>", "<s>", "</s>",
        "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0",
        "AO1", "AO2", "AW0", "AW1", "AW2", "AY0", "AY1", "AY2", "B", "CH", "D", "DH",
        "EH0", "EH1", "EH2", "ER0", "ER1", "ER2", "EY0", "EY1", "EY2", "F", "G", "HH",
        "IH0", "IH1", "IH2", "IY0", "IY1", "IY2", "JH", "K", "L",
        "M", "N", "NG", "OW0", "OW1", "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH", "T", "TH",
        "UH0", "UH1", "UH2", "UW",
        "UW0", "UW1", "UW2", "V", "W", "Y", "Z", "ZH"
    }};
    return kVocab;
}

} // namespace

bool G2pEnModel::read_metadata(const struct gguf_context* ctx_gguf) {
    if (!ctx_gguf) return false;
    int kid = gguf_find_key(ctx_gguf, "g2p_en.hidden_dim");
    if (kid >= 0 && gguf_get_kv_type(ctx_gguf, kid) == GGUF_TYPE_UINT32) {
        hidden_dim = static_cast<int>(gguf_get_val_u32(ctx_gguf, kid));
    }
    int sid = gguf_find_key(ctx_gguf, "g2p_en.max_decode_steps");
    if (sid >= 0 && gguf_get_kv_type(ctx_gguf, sid) == GGUF_TYPE_UINT32) {
        max_decode_steps = static_cast<int>(gguf_get_val_u32(ctx_gguf, sid));
    }
    return hidden_dim > 0 && max_decode_steps > 0;
}

bool G2pEnModel::load(const std::string& path, ggml_backend_t backend) {
    if (!backend) return false;

    std::unique_ptr<io::GGUFSource> source;
    try {
        source = std::make_unique<io::GGUFSource>(path);
    } catch (const std::exception& error) {
        std::cerr << "[G2pEn] " << error.what() << "\n";
        return false;
    }

    const gguf_context* metadata = source->metadata_context();
    const int64_t architecture_key = gguf_find_key(metadata, "general.architecture");
    if (architecture_key < 0 ||
        gguf_get_kv_type(metadata, architecture_key) != GGUF_TYPE_STRING ||
        std::string(gguf_get_val_str(metadata, architecture_key)) != "gpt_sovits_g2p_en") {
        std::cerr << "[G2pEn] Invalid architecture metadata.\n";
        return false;
    }

    const std::optional<size_t> enc_emb_idx = source->find("enc_emb.weight");
    if (!enc_emb_idx) {
        std::cerr << "[G2pEn] Missing enc_emb.weight.\n";
        return false;
    }
    const tensor::Shape& emb_shape = source->info(*enc_emb_idx).logical_shape;
    if (emb_shape.empty() || emb_shape[0] <= 0) {
        std::cerr << "[G2pEn] Invalid enc_emb.weight shape.\n";
        return false;
    }
    hidden_dim = static_cast<int>(emb_shape[0]);
    if (!read_metadata(metadata)) {
        std::cerr << "[G2pEn] Invalid g2p_en metadata.\n";
        return false;
    }

    io::LoadResult loaded = io::load_into(*this, *source, backend);
    if (!loaded) {
        std::cerr << "[G2pEn] " << loaded.error << "\n";
        return false;
    }
    this->to(backend);
    return true;
}

tensor::Tensor G2pEnModel::encode(
    tensor::Context& context,
    const tensor::Tensor& input_ids,
    const tensor::Tensor& h0
) {
    tensor::Tensor emb = enc_emb(context, input_ids);
    if (emb.dtype() != GGML_TYPE_F32) {
        emb = emb.cast(GGML_TYPE_F32).contiguous();
    }

    const int64_t seq_len = emb.size(0);
    tensor::Tensor h = h0;
    for (int64_t t = 0; t < seq_len; ++t) {
        tensor::Tensor x_t = emb.slice(0, t, t + 1).contiguous();
        h = enc_gru(context, x_t, h);
    }
    return h;
}

std::pair<tensor::Tensor, tensor::Tensor> G2pEnModel::decode_step(
    tensor::Context& context,
    const tensor::Tensor& token_id,
    const tensor::Tensor& hidden
) {
    tensor::Tensor x = dec_emb(context, token_id);
    if (x.dtype() != GGML_TYPE_F32) {
        x = x.cast(GGML_TYPE_F32).contiguous();
    }
    tensor::Tensor h_new = dec_gru(context, x, hidden);
    tensor::Tensor logits = fc(context, h_new);
    return {h_new, logits};
}

G2pEnRunner::G2pEnRunner(G2pEnModel& model, ggml_backend_t backend, runtime::Workspace* workspace)
    : model_(model), backend_(backend), workspace_(workspace) {}

G2pEnRunner::~G2pEnRunner() = default;

bool G2pEnRunner::ensure_decoder_graph() {
    if (!backend_) return false;
    if (!dec_graph_.is_valid()) {
        try {
            tensor::Context dec_context(backend_);
            const int hidden_dim = model_.hidden_dim;
            dec_token_id_ = dec_context.input<int32_t>("g2p_en.dec_token", {1});
            dec_h_in_ = dec_context.input<float>("g2p_en.dec_h_in", {1, hidden_dim});
            auto [h_out, logits] = model_.decode_step(dec_context, dec_token_id_, dec_h_in_);
            dec_h_out_ = h_out;
            dec_logits_ = logits;
            runtime::Executor ex(backend_, nullptr);
            dec_graph_ = ex.build(
                dec_context,
                std::vector<tensor::Tensor>{dec_h_out_, dec_logits_},
                runtime::BuildOptions{.persistent = true});
        } catch (const std::exception&) {
            dec_graph_.reset();
            return false;
        }
    }
    return true;
}

std::vector<std::string> G2pEnRunner::predict(const std::string& word) {
    if (!backend_) return {};

    std::vector<int32_t> input_ids;
    input_ids.reserve(word.size() + 1);
    for (char ch : word) {
        input_ids.push_back(encode_grapheme(ch));
    }
    input_ids.push_back(kGraphemeEos);

    const int hidden_dim = model_.hidden_dim;
    std::vector<float> h0_buf(static_cast<size_t>(hidden_dim), 0.0f);

    tensor::Context enc_context(backend_);
    tensor::Tensor ids_tensor = enc_context.input<int32_t>(
        "g2p_en.enc_ids", {static_cast<int64_t>(input_ids.size())});
    tensor::Tensor h0_tensor = enc_context.input<float>(
        "g2p_en.enc_h0", {1, hidden_dim});
    tensor::Tensor h_enc = model_.encode(enc_context, ids_tensor, h0_tensor);

    std::vector<float> h_buf(static_cast<size_t>(hidden_dim), 0.0f);
    try {
        runtime::Executor enc_executor(backend_, workspace_);
        runtime::Graph enc_graph = enc_executor.build(enc_context, h_enc);
        enc_graph.set_input<int32_t>(ids_tensor, input_ids);
        enc_graph.set_input<float>(h0_tensor, h0_buf);
        enc_graph.run();
        enc_graph.read_output<float>(h_enc, h_buf.data(), static_cast<size_t>(hidden_dim));
    } catch (const std::exception&) {
        return {};
    }

    if (!ensure_decoder_graph()) {
        return {};
    }

    const std::array<const char*, kPhonemeVocabSize>& vocab = phoneme_vocab();
    std::vector<std::string> phones;
    std::vector<float> logits_buf(kPhonemeVocabSize, 0.0f);
    int32_t prev_id = kPhonemeBos;

    for (int step = 0; step < model_.max_decode_steps; ++step) {
        dec_graph_.set_input<int32_t>(dec_token_id_, &prev_id, 1);
        dec_graph_.set_input<float>(dec_h_in_, h_buf);
        dec_graph_.run();
        dec_graph_.read_output<float>(dec_logits_, logits_buf.data(), kPhonemeVocabSize);

        int pred = 0;
        float best_val = logits_buf[0];
        for (int k = 1; k < kPhonemeVocabSize; ++k) {
            if (logits_buf[k] > best_val) {
                best_val = logits_buf[k];
                pred = k;
            }
        }
        if (pred == kPhonemeEos) {
            break;
        }
        phones.emplace_back((pred >= 0 && pred < kPhonemeVocabSize) ? vocab[pred] : "<unk>");
        dec_graph_.read_output<float>(dec_h_out_, h_buf.data(), static_cast<size_t>(hidden_dim));
        prev_id = pred;
    }

    return phones;
}

} // namespace gpt_sovits
