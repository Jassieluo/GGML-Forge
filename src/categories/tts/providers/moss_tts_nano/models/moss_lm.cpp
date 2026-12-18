#include "providers/moss_tts_nano/models/moss_lm.h"
#include "categories/tts/common/sampling.h"

#include "ggml-alloc.h"
#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"
#include "ops/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>

namespace moss_tts_nano {
namespace {

bool read_gguf_u32(const gguf_context* ctx, const char* key, int& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_UINT32) { out = static_cast<int>(gguf_get_val_u32(ctx, idx)); return true; }
    if (t == GGUF_TYPE_INT32) { out = gguf_get_val_i32(ctx, idx); return true; }
    return false;
}

bool read_gguf_f32(const gguf_context* ctx, const char* key, float& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_FLOAT32) { out = gguf_get_val_f32(ctx, idx); return true; }
    if (t == GGUF_TYPE_FLOAT64) { out = static_cast<float>(gguf_get_val_f64(ctx, idx)); return true; }
    return false;
}

void dump_f32(const std::string& dir, const std::string& name, const float* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(std::filesystem::u8path(dir));
    std::ofstream f(std::filesystem::u8path(dir) / name, std::ios::binary);
    if (f) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

int32_t sample_logits_top_k_top_p(
    const float* logits,
    int vocab_size,
    bool do_sample,
    float temperature,
    int top_k,
    float top_p,
    std::mt19937_64& rng,
    std::vector<std::pair<float, int32_t>>& work_buf
) {
    if (!logits || vocab_size <= 0) return 0;
    if (!do_sample || temperature <= 1e-6f) {
        return tts::common::argmax_finite(logits, vocab_size);
    }

    work_buf.clear();
    work_buf.reserve(static_cast<size_t>(vocab_size));
    for (int i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        work_buf.emplace_back(std::isfinite(v) ? v : -1e30f, static_cast<int32_t>(i));
    }

    int eff_k = vocab_size;
    if (top_k > 0 && top_k < vocab_size) {
        eff_k = top_k;
    }

    if (eff_k < vocab_size) {
        std::nth_element(
            work_buf.begin(),
            work_buf.begin() + eff_k,
            work_buf.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
    }
    std::sort(
        work_buf.begin(),
        work_buf.begin() + eff_k,
        [](const auto& a, const auto& b) { return a.first > b.first; });

    const double temp = static_cast<double>(std::max(temperature, 1e-5f));
    const double max_s = static_cast<double>(work_buf[0].first) / temp;

    int keep = eff_k;
    if (top_p > 0.0f && top_p < 1.0f) {
        double sum_exp = 0.0;
        std::vector<double> probs(static_cast<size_t>(eff_k));
        for (int i = 0; i < eff_k; ++i) {
            const double p = std::exp(static_cast<double>(work_buf[static_cast<size_t>(i)].first) / temp - max_s);
            probs[static_cast<size_t>(i)] = p;
            sum_exp += p;
        }
        double cum = 0.0;
        keep = 0;
        for (int i = 0; i < eff_k; ++i) {
            cum += probs[static_cast<size_t>(i)] / sum_exp;
            ++keep;
            // HF top_p removes tokens strictly after cumsum exceeds top_p while always keeping at least index 0
            if (cum > static_cast<double>(top_p)) {
                break;
            }
        }
        keep = std::max(1, keep);
    }

    double sum_w = 0.0;
    std::vector<double> weights(static_cast<size_t>(keep));
    for (int i = 0; i < keep; ++i) {
        const double w = std::exp(static_cast<double>(work_buf[static_cast<size_t>(i)].first) / temp - max_s);
        weights[static_cast<size_t>(i)] = w;
        sum_w += w;
    }
    if (sum_w <= 0.0) return work_buf[0].second;
    const int32_t picked = tts::common::sample_categorical(weights.data(), keep, sum_w, rng);
    return work_buf[static_cast<size_t>(picked)].second;
}

} // namespace

void MossGPT2Attention::project_qkv(
    nn::Context& context,
    ggml_tensor* x,
    ggml_tensor* pos_tensor,
    ggml_tensor*& out_q,
    ggml_tensor*& out_k,
    ggml_tensor*& out_v
) {
    ggml_context* ctx = context.native_handle();
    const int64_t S = x->ne[1];
    const int64_t B = x->ne[2];
    const int64_t D = hidden_size;

    ggml_tensor* qkv = c_attn.forward(context, x); // [3*D, S, B]
    const size_t elem_bytes = ggml_element_size(qkv);
    const size_t nb1 = qkv->nb[1];
    const size_t nb2 = qkv->nb[2];

    auto slice_comp = [&](size_t col_off_elems) -> ggml_tensor* {
        if (B <= 1) {
            return ggml_cont(ctx, ggml_view_2d(ctx, qkv, D, S, nb1, col_off_elems * elem_bytes));
        }
        return ggml_cont(ctx, ggml_view_3d(ctx, qkv, D, S, B, nb1, nb2, col_off_elems * elem_bytes));
    };

    ggml_tensor* q = slice_comp(0);
    ggml_tensor* k = slice_comp(static_cast<size_t>(D));
    ggml_tensor* v = slice_comp(static_cast<size_t>(2) * D);

    q = ggml_reshape_4d(ctx, q, head_dim, num_heads, S, B);
    k = ggml_reshape_4d(ctx, k, head_dim, num_heads, S, B);
    v = ggml_reshape_4d(ctx, v, head_dim, num_heads, S, B);

    if (pos_tensor != nullptr) {
        // Interleaved rotary pairs (GGML_ROPE_TYPE_NORMAL = 0) matching MossTTSNanoGPT2RotaryEmbedding
        q = ggml_rope_ext(
            ctx, q, pos_tensor, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
            0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(
            ctx, k, pos_tensor, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
            0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    }

    out_q = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3)), head_dim, S, num_heads, B);
    out_k = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3)), head_dim, S, num_heads, B);
    out_v = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3)), head_dim, S, num_heads, B);
}

ggml_tensor* MossGPT2Attention::finish_output(nn::Context& context, ggml_tensor* attn_out, int64_t S) {
    ggml_context* ctx = context.native_handle();
    attn_out = ggml_cont(ctx, ggml_permute(ctx, attn_out, 0, 2, 1, 3));
    attn_out = ggml_reshape_2d(ctx, attn_out, hidden_size, S);
    return c_proj.forward(context, attn_out);
}

ggml_tensor* MossGPT2Attention::forward_full(
    nn::Context& context,
    ggml_tensor* x,
    ggml_tensor* pos_tensor,
    ggml_tensor* mask,
    nn::KVCache* kv_cache,
    int layer_idx,
    ggml_backend_t selected_backend
) {
    ggml_backend_t target = selected_backend ? selected_backend : context.backend();
    const int64_t S = x->ne[1];
    ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
    project_qkv(context, x, pos_tensor, q, k, v);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    ggml_tensor* attn_out = kv_cache
        ? kv_cache->prefill_attention(context, layer_idx, q, k, v, scale, mask)
        : ggml_ops_attention(context.native_handle(), q, k, v, mask, nullptr, scale, -1, target);
    return finish_output(context, attn_out, S);
}

ggml_tensor* MossGPT2Attention::forward_decode(
    nn::Context& context,
    ggml_tensor* x,
    nn::KVCache& kv_cache,
    int layer_idx,
    ggml_tensor* pos_tensor,
    ggml_tensor* valid_len_tensor
) {
    const int64_t S = x->ne[1];
    ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
    project_qkv(context, x, pos_tensor, q, k, v);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    ggml_tensor* attn_out = kv_cache.decode_attention(
        context, layer_idx, q, k, v, pos_tensor, valid_len_tensor, scale, nullptr);
    return finish_output(context, attn_out, S);
}

ggml_tensor* MossGPT2MLP::forward(nn::Context& context, ggml_tensor* x) {
    ggml_tensor* h = fc_in.forward(context, x);
    h = ggml_gelu(context.native_handle(), h); // config.activation_function == "gelu_new"
    return fc_out.forward(context, h);
}

void MossGPT2Block::configure(int hidden, int heads, float rope_base, float norm_eps, bool high_sensitivity) {
    ln1.eps = norm_eps;
    ln2.eps = norm_eps;
    attn.hidden_size = hidden;
    attn.num_heads = heads;
    attn.head_dim = hidden / heads;
    attn.rope_base = rope_base;
    if (high_sensitivity) {
        attn.c_attn.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        attn.c_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        mlp.fc_in.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        mlp.fc_out.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    }
}

ggml_tensor* MossGPT2Block::forward_full(
    nn::Context& context,
    ggml_tensor* x,
    ggml_tensor* pos_tensor,
    ggml_tensor* mask,
    nn::KVCache* kv_cache,
    int layer_idx,
    ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* h = attn.forward_full(
        context, ln1.forward(context, x), pos_tensor, mask, kv_cache, layer_idx, selected_backend);
    x = ggml_add(ctx, x, h);
    ggml_tensor* f = mlp.forward(context, ln2.forward(context, x));
    return ggml_add(ctx, x, f);
}

ggml_tensor* MossGPT2Block::forward_decode(
    nn::Context& context,
    ggml_tensor* x,
    nn::KVCache& kv_cache,
    int layer_idx,
    ggml_tensor* pos_tensor,
    ggml_tensor* valid_len_tensor
) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* h = attn.forward_decode(
        context, ln1.forward(context, x), kv_cache, layer_idx, pos_tensor, valid_len_tensor);
    x = ggml_add(ctx, x, h);
    ggml_tensor* f = mlp.forward(context, ln2.forward(context, x));
    return ggml_add(ctx, x, f);
}

struct MossTTSNanoLM::DecodeScratch {
    ggml_backend_t backend = nullptr;
    int global_cap = 0;
    int local_cap = 20;
    int hidden_size = 768;
    int n_vq = 16;
    int audio_vocab = 1024;

    std::unique_ptr<nn::KVCache> global_kv;
    std::unique_ptr<nn::KVCache> local_kv;

    // 2-row tensor on backend for fast candidate text logits: row 0 = slot(9), row 1 = audio_end(7)
    ggml_context* text_cand_ctx = nullptr;
    ggml_backend_buffer_t text_cand_buf = nullptr;
    ggml_tensor* text_cand_head = nullptr;

    nn::StaticGraph global_step_graph;
    ggml_tensor* global_in = nullptr;    // F32 [hidden, 1]
    ggml_tensor* global_ctrl = nullptr;  // I32 [2]: pos_id, valid_len

    nn::StaticGraph local_text_graph;
    ggml_tensor* local_text_in = nullptr;    // F32 [hidden, 1]
    ggml_tensor* local_text_ctrl = nullptr;  // I32 [2]: pos_id=0, valid_len=1

    std::vector<nn::StaticGraph> local_audio_graphs;
    std::vector<ggml_tensor*> local_audio_ins;
    std::vector<ggml_tensor*> local_audio_ctrls;

    ~DecodeScratch() {
        global_step_graph.reset();
        local_text_graph.reset();
        for (auto& g : local_audio_graphs) g.reset();
        global_kv.reset();
        local_kv.reset();
        text_cand_head = nullptr;
        if (text_cand_buf) {
            ggml_backend_buffer_free(text_cand_buf);
            text_cand_buf = nullptr;
        }
        if (text_cand_ctx) {
            ggml_free(text_cand_ctx);
            text_cand_ctx = nullptr;
        }
    }

    bool init(MossTTSNanoLM& owner, ggml_backend_t b, int needed_cap) {
        backend = b;
        hidden_size = owner.config.hidden_size;
        n_vq = owner.config.n_vq;
        audio_vocab = owner.config.audio_vocab_size;
        global_cap = std::min(owner.config.max_position_embeddings, std::max(512, needed_cap));
        local_cap = std::max(20, owner.config.n_vq + 4);

        nn::KVCacheConfig kv_cfg;
        kv_cfg.key_type = GGML_TYPE_F16;
        kv_cfg.value_type = GGML_TYPE_F16;

        global_kv = std::make_unique<nn::KVCache>();
        if (!global_kv->allocate(
                b, owner.config.head_dim, global_cap, owner.config.num_heads, owner.config.num_layers, kv_cfg)) {
            return false;
        }

        local_kv = std::make_unique<nn::KVCache>();
        if (!local_kv->allocate(
                b, owner.config.head_dim, local_cap, owner.config.num_heads, owner.config.local_layers, kv_cfg)) {
            return false;
        }

        // Build 2-row text candidate head [slot(9), end(7)] in wte storage type
        const size_t rb = owner.text_emb_host_->row_bytes();
        std::vector<uint8_t> cand_bytes(rb * 2);
        std::memcpy(cand_bytes.data(), owner.text_emb_host_->row_ptr(owner.config.audio_assistant_slot_token_id), rb);
        std::memcpy(cand_bytes.data() + rb, owner.text_emb_host_->row_ptr(owner.config.audio_end_token_id), rb);

        ggml_init_params h_init{ggml_tensor_overhead() * 4, nullptr, true};
        text_cand_ctx = ggml_init(h_init);
        if (!text_cand_ctx) return false;
        text_cand_head = ggml_new_tensor_2d(
            text_cand_ctx, owner.text_emb_host_->storage_type(), hidden_size, 2);
        text_cand_buf = ggml_backend_alloc_ctx_tensors(text_cand_ctx, b);
        if (!text_cand_buf) return false;
        ggml_backend_tensor_set(text_cand_head, cand_bytes.data(), 0, cand_bytes.size());

        const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(b);

        // Global single-step decode graph: [hidden, 1] -> global_ln_f([hidden, 1])
        if (!global_step_graph.init(b, policy, 16 * 1024 * 1024)) return false;
        global_in = global_step_graph.add_input<float>("moss.g_in", {hidden_size, 1});
        global_ctrl = global_step_graph.add_input<int32_t>("moss.g_ctrl", {2});
        if (!global_step_graph.allocate_inputs()) return false;
        {
            nn::Context& ctx = global_step_graph.context();
            ggml_context* gctx = ctx.native_handle();
            ggml_tensor* pos_view = ggml_view_1d(gctx, global_ctrl, 1, 0);
            ggml_tensor* len_view = ggml_view_1d(gctx, global_ctrl, 1, sizeof(int32_t));
            ggml_tensor* h = global_in;
            for (size_t i = 0; i < owner.global_layers->size(); ++i) {
                h = (*owner.global_layers)[i].forward_decode(
                    ctx, h, *global_kv, static_cast<int>(i), pos_view, len_view);
            }
            h = owner.global_ln_f->forward(ctx, h);
            if (!global_step_graph.compile(h, 4096, nullptr, true)) return false;
        }

        // Local pos=0 graph: global_h -> local_layers -> local_ln_f -> text_cand_head -> [2, 1]
        if (!local_text_graph.init(b, policy, 4 * 1024 * 1024)) return false;
        local_text_in = local_text_graph.add_input<float>("moss.lt_in", {hidden_size, 1});
        local_text_ctrl = local_text_graph.add_input<int32_t>("moss.lt_ctrl", {2});
        if (!local_text_graph.allocate_inputs()) return false;
        {
            nn::Context& ctx = local_text_graph.context();
            ggml_context* gctx = ctx.native_handle();
            ggml_tensor* pos_view = ggml_view_1d(gctx, local_text_ctrl, 1, 0);
            ggml_tensor* len_view = ggml_view_1d(gctx, local_text_ctrl, 1, sizeof(int32_t));
            ggml_tensor* h = local_text_in;
            for (size_t i = 0; i < owner.local_layers->size(); ++i) {
                h = (*owner.local_layers)[i].forward_decode(
                    ctx, h, *local_kv, static_cast<int>(i), pos_view, len_view);
            }
            h = owner.local_ln_f->forward(ctx, h);
            ggml_tensor* logits = nn::functional::linear(gctx, h, text_cand_head, nullptr, b, policy);
            if (!local_text_graph.compile(logits, 1024, nullptr, true)) return false;
        }

        // Local pos=1..n_vq graphs (1 per channel): [hidden, 1] -> local_layers -> local_ln_f -> aemb[ch] -> [1024, 1]
        local_audio_graphs.resize(static_cast<size_t>(n_vq));
        local_audio_ins.resize(static_cast<size_t>(n_vq), nullptr);
        local_audio_ctrls.resize(static_cast<size_t>(n_vq), nullptr);
        for (int ch = 0; ch < n_vq; ++ch) {
            auto& g = local_audio_graphs[static_cast<size_t>(ch)];
            if (!g.init(b, policy, 4 * 1024 * 1024)) return false;
            local_audio_ins[static_cast<size_t>(ch)] = g.add_input<float>("moss.la_in", {hidden_size, 1});
            local_audio_ctrls[static_cast<size_t>(ch)] = g.add_input<int32_t>("moss.la_ctrl", {2});
            if (!g.allocate_inputs()) return false;

            nn::Context& ctx = g.context();
            ggml_context* gctx = ctx.native_handle();
            ggml_tensor* pos_view = ggml_view_1d(gctx, local_audio_ctrls[static_cast<size_t>(ch)], 1, 0);
            ggml_tensor* len_view = ggml_view_1d(gctx, local_audio_ctrls[static_cast<size_t>(ch)], 1, sizeof(int32_t));
            ggml_tensor* h = local_audio_ins[static_cast<size_t>(ch)];
            for (size_t i = 0; i < owner.local_layers->size(); ++i) {
                h = (*owner.local_layers)[i].forward_decode(
                    ctx, h, *local_kv, static_cast<int>(i), pos_view, len_view);
            }
            h = owner.local_ln_f->forward(ctx, h);
            ggml_tensor* head_w = (*owner.audio_embeddings)[static_cast<size_t>(ch)].weight.tensor();
            ggml_tensor* logits = nn::functional::linear(gctx, h, head_w, nullptr, b, policy);
            if (!g.compile(logits, 1024, nullptr, true)) return false;
        }
        return true;
    }
};

MossTTSNanoLM::MossTTSNanoLM() {
    configure(config);
}

MossTTSNanoLM::MossTTSNanoLM(const MossLMConfig& cfg) {
    configure(cfg);
}

MossTTSNanoLM::~MossTTSNanoLM() = default;

void MossTTSNanoLM::configure(const MossLMConfig& cfg) {
    config = cfg;
    clear_submodules();

    wte = &submodule<nn::Embedding>("wte");
    wte->weight.set_sensitivity(nn::Parameter::Sensitivity::high);

    audio_embeddings = &submodule<nn::ModuleList<nn::Embedding>>("aemb");
    audio_embeddings->clear();
    for (int i = 0; i < cfg.n_vq; ++i) {
        auto& emb = audio_embeddings->emplace_back();
        emb.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    }

    global_layers = &submodule<nn::ModuleList<MossGPT2Block>>("g_h");
    global_layers->clear();
    for (int i = 0; i < cfg.num_layers; ++i) {
        auto& blk = global_layers->emplace_back();
        // Global transformer blocks use standard sensitivity so Linear weights quantize to Q4_K_M
        blk.configure(cfg.hidden_size, cfg.num_heads, cfg.rope_base, cfg.norm_eps, false);
    }
    global_ln_f = &submodule<nn::LayerNorm>("g_ln_f", cfg.norm_eps);

    local_layers = &submodule<nn::ModuleList<MossGPT2Block>>("l_h");
    local_layers->clear();
    for (int i = 0; i < cfg.local_layers; ++i) {
        auto& blk = local_layers->emplace_back();
        // Keep tiny 1-layer local transformer F16 for high-precision multi-codebook prediction
        blk.configure(cfg.hidden_size, cfg.num_heads, cfg.rope_base, cfg.norm_eps, true);
    }
    local_ln_f = &submodule<nn::LayerNorm>("l_ln_f", cfg.norm_eps);
}

bool MossTTSNanoLM::load(const std::string& gguf_path, ggml_backend_t target_backend) {
    if (!target_backend) return false;
    scratch_.reset();
    text_emb_host_.reset();
    audio_emb_hosts_.clear();
    weights_.reset();

    try {
        nn::io::GGUFSource source(gguf_path);
        const gguf_context* gctx = source.metadata_context();
        if (gctx) {
            MossLMConfig cfg = config;
            read_gguf_u32(gctx, "moss_lm.hidden_size", cfg.hidden_size);
            read_gguf_u32(gctx, "moss_lm.num_layers", cfg.num_layers);
            read_gguf_u32(gctx, "moss_lm.local_layers", cfg.local_layers);
            read_gguf_u32(gctx, "moss_lm.num_heads", cfg.num_heads);
            read_gguf_u32(gctx, "moss_lm.head_dim", cfg.head_dim);
            read_gguf_u32(gctx, "moss_lm.ffn_dim", cfg.ffn_dim);
            read_gguf_u32(gctx, "moss_lm.vocab_size", cfg.vocab_size);
            read_gguf_u32(gctx, "moss_lm.n_vq", cfg.n_vq);
            read_gguf_u32(gctx, "moss_lm.audio_vocab_size", cfg.audio_vocab_size);
            read_gguf_u32(gctx, "moss_lm.audio_pad_token_id", cfg.audio_pad_token_id);
            read_gguf_u32(gctx, "moss_lm.max_position_embeddings", cfg.max_position_embeddings);
            read_gguf_f32(gctx, "moss_lm.rope_base", cfg.rope_base);
            read_gguf_f32(gctx, "moss_lm.norm_eps", cfg.norm_eps);
            configure(cfg);
        }

        auto t_emb = std::make_unique<nn::HostEmbeddingTable>();
        if (!t_emb->load(source, "wte.weight")) {
            std::cerr << "[MOSS LM] failed to load host text embedding table\n";
            return false;
        }
        text_emb_host_ = std::move(t_emb);

        audio_emb_hosts_.resize(static_cast<size_t>(config.n_vq));
        for (int ch = 0; ch < config.n_vq; ++ch) {
            auto ae = std::make_unique<nn::HostEmbeddingTable>();
            const std::string name = "aemb." + std::to_string(ch) + ".weight";
            if (!ae->load(source, name)) {
                std::cerr << "[MOSS LM] failed to load host audio embedding table " << name << "\n";
                return false;
            }
            audio_emb_hosts_[static_cast<size_t>(ch)] = std::move(ae);
        }

        auto loaded = nn::io::load_into(*this, source, target_backend);
        if (!loaded) {
            std::cerr << "[MOSS LM] load_into failed: " << loaded.error << "\n";
            return false;
        }
        this->to(target_backend);
        weights_ = std::move(loaded.state);
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[MOSS LM] load exception: " << e.what() << "\n";
        return false;
    }
}

void MossTTSNanoLM::embed_rows(
    const int32_t* rows_nvq1,
    int n_rows,
    std::vector<float>& out_emb,
    std::vector<float>& tmp_row
) const {
    const int D = config.hidden_size;
    const int n_vq = config.n_vq;
    const int stride = n_vq + 1;
    out_emb.assign(static_cast<size_t>(n_rows) * D, 0.0f);

    for (int r = 0; r < n_rows; ++r) {
        const int32_t* row = rows_nvq1 + static_cast<size_t>(r) * stride;
        float* dst = out_emb.data() + static_cast<size_t>(r) * D;
        const int32_t text_id = std::clamp(row[0], 0, config.vocab_size - 1);
        text_emb_host_->read_row_f32(text_id, dst);

        for (int ch = 0; ch < n_vq; ++ch) {
            const int32_t aid = row[1 + ch];
            if (aid != config.audio_pad_token_id && aid >= 0 && aid < config.audio_vocab_size) {
                audio_emb_hosts_[static_cast<size_t>(ch)]->add_row_f32(aid, dst, tmp_row);
            }
        }
    }
}

MossLMGenerateResult MossTTSNanoLM::generate(
    const std::vector<int32_t>& prompt_matrix,
    int prompt_len,
    const MossLMGenerationParams& params,
    ggml_backend_t target_backend,
    std::mt19937_64& rng,
    nn::Workspace* workspace,
    const std::function<void(const int32_t* frame_codes, int nq, int frame_idx)>& on_frame
) {
    MossLMGenerateResult res;
    if (!target_backend || !text_emb_host_ || prompt_len <= 0) return res;
    const int D = config.hidden_size;
    const int n_vq = config.n_vq;
    const int eff_nq = std::clamp(params.nq, 1, n_vq);
    const int max_steps = std::max(1, params.max_new_frames);
    const int needed_cap = std::min(config.max_position_embeddings, prompt_len + max_steps + 16);

    try {
        if (!scratch_ || scratch_->backend != target_backend || scratch_->global_cap < needed_cap) {
            scratch_ = std::make_unique<DecodeScratch>();
            if (!scratch_->init(*this, target_backend, needed_cap)) {
                scratch_.reset();
                return res;
            }
        }

        // 1. Causal global prefill on prompt
        std::vector<float> prefill_emb;
        std::vector<float> tmp_row(static_cast<size_t>(D), 0.0f);
        embed_rows(prompt_matrix.data(), prompt_len, prefill_emb, tmp_row);

        std::vector<float> global_h(static_cast<size_t>(D), 0.0f);
        {
            const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(target_backend);
            nn::Context ctx(16 * 1024 * 1024, target_backend);
            ctx.set_compute_policy(policy);
            ggml_context* gctx = ctx.native_handle();

            ggml_tensor* x = ctx.constant<float>(
                "moss.prefill_x", {D, prompt_len}, nn::data::copy(prefill_emb));
            std::vector<int32_t> pos_vals(static_cast<size_t>(prompt_len));
            std::iota(pos_vals.begin(), pos_vals.end(), 0);
            ggml_tensor* pos_t = ctx.constant<int32_t>(
                "moss.prefill_pos", {prompt_len}, nn::data::copy(pos_vals));
            const auto mask_vec = nn::functional::causal_mask(prompt_len, config.num_heads);
            ggml_tensor* mask_t = ctx.constant<float>(
                "moss.prefill_mask", {prompt_len, prompt_len, config.num_heads}, nn::data::copy(mask_vec));

            for (size_t i = 0; i < global_layers->size(); ++i) {
                x = (*global_layers)[i].forward_full(
                    ctx, x, pos_t, mask_t, scratch_->global_kv.get(), static_cast<int>(i), target_backend);
            }
            const size_t last_off = static_cast<size_t>(prompt_len - 1) * x->nb[1];
            ggml_tensor* last_x = ggml_cont(gctx, ggml_view_2d(gctx, x, D, 1, x->nb[1], last_off));
            ggml_tensor* out_h = global_ln_f->forward(ctx, last_x);

            ggml_cgraph* graph = ctx.build(out_h, 8192);
            nn::Executor ex(target_backend, workspace, policy);
            ex.prepare(ctx, graph);
            ctx.materialize();
            ex.compute(ctx, graph);
            ex.synchronize();

            ggml_backend_tensor_get(out_h, global_h.data(), 0, global_h.size() * sizeof(float));
        }

        if (!params.dump_dir.empty()) {
            dump_f32(params.dump_dir, "lm_prefill_h.bin", global_h.data(), global_h.size());
        }

        // 2. Autoregressive frame loop
        const int audio_vocab = config.audio_vocab_size;
        std::vector<std::vector<int32_t>> channel_histories(static_cast<size_t>(eff_nq));
        for (auto& h : channel_histories) h.reserve(static_cast<size_t>(max_steps));

        std::vector<float> text_cand_logits(2, 0.0f);
        std::vector<float> audio_logits(static_cast<size_t>(audio_vocab), 0.0f);
        std::vector<float> local_in_vec(static_cast<size_t>(D), 0.0f);
        std::vector<int32_t> frame_codes(static_cast<size_t>(n_vq), config.audio_pad_token_id);
        std::vector<int32_t> next_row(static_cast<size_t>(n_vq + 1), config.audio_pad_token_id);
        std::vector<float> next_global_emb;
        std::vector<std::pair<float, int32_t>> sort_buf;

        int cur_global_len = prompt_len;
        for (int step = 0; step < max_steps; ++step) {
            if (cur_global_len >= scratch_->global_cap) {
                break;
            }

            // Local step 0: predict {audio_assistant_slot_token_id (0), audio_end_token_id (1)}
            const int32_t lctrl0[2] = {0, 1};
            scratch_->local_text_graph.set_input(scratch_->local_text_in, global_h.data(), static_cast<size_t>(D));
            scratch_->local_text_graph.set_input(scratch_->local_text_ctrl, lctrl0, 2);
            scratch_->local_text_graph.compute_and_read(text_cand_logits.data(), 2);

            if (step == 0 && !params.dump_dir.empty()) {
                dump_f32(params.dump_dir, "lm_text_cand_logits.bin", text_cand_logits.data(), 2);
            }

            const int cand_idx = sample_logits_top_k_top_p(
                text_cand_logits.data(), 2,
                params.do_sample, params.text_temperature, params.text_top_k, params.text_top_p,
                rng, sort_buf);

            if (cand_idx == 1) { // audio_end_token_id (7)
                res.hit_eos = true;
                break;
            }

            // Local steps 1..eff_nq: start from wte[audio_assistant_slot_token_id = 9]
            text_emb_host_->read_row_f32(config.audio_assistant_slot_token_id, local_in_vec.data());
            std::fill(frame_codes.begin(), frame_codes.end(), config.audio_pad_token_id);

            for (int ch = 0; ch < eff_nq; ++ch) {
                const int lpos = 1 + ch;
                const int32_t lctrl[2] = {lpos, lpos + 1};
                auto& g = scratch_->local_audio_graphs[static_cast<size_t>(ch)];
                g.set_input(scratch_->local_audio_ins[static_cast<size_t>(ch)], local_in_vec.data(), static_cast<size_t>(D));
                g.set_input(scratch_->local_audio_ctrls[static_cast<size_t>(ch)], lctrl, 2);
                g.compute_and_read(audio_logits.data(), static_cast<size_t>(audio_vocab));

                if (step == 0 && ch == 0 && !params.dump_dir.empty()) {
                    dump_f32(params.dump_dir, "lm_audio0_logits.bin", audio_logits.data(), audio_logits.size());
                }

                tts::common::apply_repetition_penalty(
                    audio_logits.data(),
                    audio_vocab,
                    channel_histories[static_cast<size_t>(ch)],
                    params.audio_repetition_penalty,
                    true);

                const int32_t tok = sample_logits_top_k_top_p(
                    audio_logits.data(), audio_vocab,
                    params.do_sample, params.audio_temperature, params.audio_top_k, params.audio_top_p,
                    rng, sort_buf);

                frame_codes[static_cast<size_t>(ch)] = tok;
                channel_histories[static_cast<size_t>(ch)].push_back(tok);
                if (ch + 1 < eff_nq) {
                    audio_emb_hosts_[static_cast<size_t>(ch)]->read_row_f32(tok, local_in_vec.data());
                }
            }

            res.audio_tokens.insert(res.audio_tokens.end(), frame_codes.begin(), frame_codes.end());
            ++res.generated_frames;

            if (on_frame) {
                on_frame(frame_codes.data(), eff_nq, step);
            }

            // Build next global input row: col 0 = 9 (audio_assistant_slot_token_id), cols 1..n_vq = frame_codes
            next_row[0] = config.audio_assistant_slot_token_id;
            for (int ch = 0; ch < n_vq; ++ch) {
                next_row[1 + ch] = frame_codes[static_cast<size_t>(ch)];
            }
            embed_rows(next_row.data(), 1, next_global_emb, tmp_row);

            const int32_t gctrl[2] = {cur_global_len, cur_global_len + 1};
            scratch_->global_step_graph.set_input(scratch_->global_in, next_global_emb.data(), static_cast<size_t>(D));
            scratch_->global_step_graph.set_input(scratch_->global_ctrl, gctrl, 2);
            scratch_->global_step_graph.compute_and_read(global_h.data(), static_cast<size_t>(D));
            ++cur_global_len;
        }
        return res;
    } catch (const std::exception& e) {
        std::cerr << "[MOSS LM] generate exception: " << e.what() << "\n";
        return res;
    }
}

} // namespace moss_tts_nano
