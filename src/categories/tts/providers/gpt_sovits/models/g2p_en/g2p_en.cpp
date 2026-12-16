#include "providers/gpt_sovits/models/g2p_en/g2p_en.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"
#include "ops/ops.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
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

    std::unique_ptr<nn::io::GGUFSource> source;
    try {
        source = std::make_unique<nn::io::GGUFSource>(path);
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

    const auto enc_emb_idx = source->find("enc_emb.weight");
    if (!enc_emb_idx) {
        std::cerr << "[G2pEn] Missing enc_emb.weight.\n";
        return false;
    }
    const nn::Shape& emb_shape = source->info(*enc_emb_idx).logical_shape;
    if (emb_shape.empty() || emb_shape[0] <= 0) {
        std::cerr << "[G2pEn] Invalid enc_emb.weight shape.\n";
        return false;
    }
    hidden_dim = static_cast<int>(emb_shape[0]);
    if (!read_metadata(metadata)) {
        std::cerr << "[G2pEn] Invalid g2p_en metadata.\n";
        return false;
    }

    nn::io::LoadResult loaded = nn::io::load_into(*this, *source, backend);
    if (!loaded) {
        std::cerr << "[G2pEn] " << loaded.error << "\n";
        return false;
    }
    this->to(backend);
    return true;
}

struct ggml_tensor* G2pEnModel::encode(
    nn::Context& context,
    struct ggml_tensor* input_ids,
    struct ggml_tensor* h0
) {
    struct ggml_context* ctx = context.native_handle();
    struct ggml_tensor* emb = enc_emb(context, input_ids);
    if (emb->type != GGML_TYPE_F32) {
        emb = ggml_cont(ctx, ggml_cast(ctx, emb, GGML_TYPE_F32));
    }

    const int64_t seq_len = emb->ne[1];
    struct ggml_tensor* h = h0;
    for (int64_t t = 0; t < seq_len; ++t) {
        struct ggml_tensor* x_t = ggml_cont(
            ctx,
            ggml_view_2d(ctx, emb, emb->ne[0], 1, emb->nb[1], static_cast<size_t>(t) * emb->nb[1]));
        h = enc_gru(context, x_t, h);
    }
    return h;
}

std::pair<struct ggml_tensor*, struct ggml_tensor*> G2pEnModel::decode_step(
    nn::Context& context,
    struct ggml_tensor* token_id,
    struct ggml_tensor* hidden
) {
    struct ggml_context* ctx = context.native_handle();
    struct ggml_tensor* x = dec_emb(context, token_id);
    if (x->type != GGML_TYPE_F32) {
        x = ggml_cont(ctx, ggml_cast(ctx, x, GGML_TYPE_F32));
    }
    x = ggml_reshape_2d(ctx, x, x->ne[0], 1);
    struct ggml_tensor* h_new = dec_gru(context, x, hidden);
    struct ggml_tensor* logits = fc(context, h_new);
    return {h_new, logits};
}

G2pEnRunner::G2pEnRunner(G2pEnModel& model, ggml_backend_t backend, nn::Workspace* workspace)
    : model_(model), backend_(backend), workspace_(workspace), dec_context_(16 * 1024 * 1024, true) {
    if (backend_) {
        dec_executor_ = std::make_unique<nn::Executor>(backend_, workspace_);
    }
}

G2pEnRunner::~G2pEnRunner() = default;

bool G2pEnRunner::ensure_decoder_graph() {
    if (!backend_ || !dec_executor_) return false;
    if (!dec_gf_) {
        const int hidden_dim = model_.hidden_dim;
        dec_token_id_ = dec_context_.input<int32_t>("g2p_en.dec_token", {1});
        dec_h_in_ = dec_context_.input<float>("g2p_en.dec_h_in", {hidden_dim, 1});
        auto [h_out, logits] = model_.decode_step(dec_context_, dec_token_id_, dec_h_in_);
        dec_h_out_ = h_out;
        dec_logits_ = logits;
        dec_gf_ = dec_context_.build({dec_h_out_, dec_logits_});
    }
    try {
        dec_executor_->prepare(dec_context_, dec_gf_);
    } catch (const std::exception&) {
        return false;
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

    nn::Context enc_context(32 * 1024 * 1024, backend_, true);
    struct ggml_tensor* ids_tensor = enc_context.input<int32_t>(
        "g2p_en.enc_ids", {static_cast<int64_t>(input_ids.size())}, nn::data::borrow(input_ids));
    struct ggml_tensor* h0_tensor = enc_context.input<float>(
        "g2p_en.enc_h0", {hidden_dim, 1}, nn::data::borrow(h0_buf));
    struct ggml_tensor* h_enc = model_.encode(enc_context, ids_tensor, h0_tensor);
    struct ggml_cgraph* enc_gf = enc_context.build(h_enc);

    std::vector<float> h_buf(static_cast<size_t>(hidden_dim), 0.0f);
    try {
        nn::Executor enc_executor(backend_, workspace_);
        enc_executor.prepare(enc_context, enc_gf);
        enc_executor.compute(enc_context, enc_gf);
        ggml_backend_tensor_get(h_enc, h_buf.data(), 0, static_cast<size_t>(hidden_dim) * sizeof(float));
    } catch (const std::exception&) {
        return {};
    }

    if (!ensure_decoder_graph()) {
        return {};
    }

    const auto& vocab = phoneme_vocab();
    std::vector<std::string> phones;
    std::vector<float> logits_buf(kPhonemeVocabSize, 0.0f);
    int32_t prev_id = kPhonemeBos;

    for (int step = 0; step < model_.max_decode_steps; ++step) {
        dec_context_.bind(dec_token_id_, nn::data::borrow(&prev_id, 1));
        dec_context_.bind(dec_h_in_, nn::data::borrow(h_buf));
        dec_executor_->compute(dec_context_, dec_gf_);
        ggml_backend_tensor_get(dec_logits_, logits_buf.data(), 0, kPhonemeVocabSize * sizeof(float));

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
        ggml_backend_tensor_get(dec_h_out_, h_buf.data(), 0, static_cast<size_t>(hidden_dim) * sizeof(float));
        prev_id = pred;
    }

    return phones;
}

} // namespace gpt_sovits
