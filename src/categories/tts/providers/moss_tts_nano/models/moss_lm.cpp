#include "providers/moss_tts_nano/models/moss_lm.h"
#include "categories/tts/shared/sampling.h"

#include "gguf.h"
#include "io/fs.h"
#include "io/gguf.h"
#include "io/gguf_metadata.h"
#include "io/load.h"
#include "nn/functional/attention.h"
#include "nn/functional/linear.h"
#include "ops/ops.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/policy.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace moss_tts_nano {
namespace {

void dump_f32(const std::string& dir, const std::string& name, const float* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(io::utf8_to_path(dir));
    std::ofstream f(io::utf8_to_path(dir) / name, std::ios::binary);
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
    std::vector<std::pair<float, int32_t>>& work_buf) {
    if (!logits || vocab_size <= 0) return 0;
    if (!do_sample || temperature <= 1e-6f) {
        return tts::shared::argmax_finite(logits, vocab_size);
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
    const int32_t picked = tts::shared::sample_categorical(weights.data(), keep, sum_w, rng);
    return work_buf[static_cast<size_t>(picked)].second;
}

} // namespace

void MossGPT2Attention::project_qkv(
    const tensor::Tensor& x,
    const tensor::Tensor& pos_tensor,
    tensor::Tensor& out_q,
    tensor::Tensor& out_k,
    tensor::Tensor& out_v) {
    tensor::Context& context = tensor::require_same_context(x, pos_tensor);
    ggml_context* ctx = context.native_handle();
    const bool was_2d = (x.ndim() == 2);
    const int64_t B = was_2d ? 1 : x.size(0);
    const int64_t S = x.size(-2);

    tensor::Tensor qkv = c_attn.forward(x); // [S, 3*D] or [B, S, 3*D]
    std::vector<tensor::Tensor> parts = qkv.chunk(3, -1);

    if (was_2d) {
        tensor::Tensor q = parts[0].reshape({S, num_heads, head_dim});
        tensor::Tensor k = parts[1].reshape({S, num_heads, head_dim});
        tensor::Tensor v = parts[2].reshape({S, num_heads, head_dim});
        if (pos_tensor.defined()) {
            ggml_tensor* q_rope = ggml_rope_ext(
                ctx, q.as_ggml_3d(), pos_tensor.as_ggml_1d(), nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* k_rope = ggml_rope_ext(
                ctx, k.as_ggml_3d(), pos_tensor.as_ggml_1d(), nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            q = tensor::Tensor::from_ggml(context, q_rope, {S, num_heads, head_dim});
            k = tensor::Tensor::from_ggml(context, k_rope, {S, num_heads, head_dim});
        }
        out_q = q.transpose(0, 1); // [num_heads, S, head_dim]
        out_k = k.transpose(0, 1);
        out_v = v.transpose(0, 1);
    } else {
        tensor::Tensor q = parts[0].reshape({B, S, num_heads, head_dim});
        tensor::Tensor k = parts[1].reshape({B, S, num_heads, head_dim});
        tensor::Tensor v = parts[2].reshape({B, S, num_heads, head_dim});
        if (pos_tensor.defined()) {
            ggml_tensor* q_rope = ggml_rope_ext(
                ctx, q.as_ggml_4d(), pos_tensor.as_ggml_1d(), nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* k_rope = ggml_rope_ext(
                ctx, k.as_ggml_4d(), pos_tensor.as_ggml_1d(), nullptr, head_dim, GGML_ROPE_TYPE_NORMAL,
                0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            q = tensor::Tensor::from_ggml(context, q_rope, {B, S, num_heads, head_dim});
            k = tensor::Tensor::from_ggml(context, k_rope, {B, S, num_heads, head_dim});
        }
        out_q = q.transpose(1, 2); // [B, num_heads, S, head_dim]
        out_k = k.transpose(1, 2);
        out_v = v.transpose(1, 2);
    }
}

tensor::Tensor MossGPT2Attention::finish_output(
    const tensor::Tensor& attn_out, int64_t S, int64_t B, bool was_2d) {
    if (was_2d) {
        tensor::Tensor merged = attn_out.transpose(0, 1).contiguous().reshape({S, hidden_size});
        return c_proj.forward(merged);
    }
    tensor::Tensor merged = attn_out.transpose(1, 2).contiguous().reshape({B, S, hidden_size});
    return c_proj.forward(merged);
}

tensor::Tensor MossGPT2Attention::forward_full(
    const tensor::Tensor& x,
    const tensor::Tensor& pos_tensor,
    const tensor::Tensor& mask,
    nn::KVCache* kv_cache,
    int layer_idx) {
    tensor::Context& context = tensor::require_same_context(x, pos_tensor, mask);
    tensor::Context::BackendGuard guard = enter_backend(context);
    const bool was_2d = (x.ndim() == 2);
    const int64_t B = was_2d ? 1 : x.size(0);
    const int64_t S = x.size(-2);
    tensor::Tensor q;
    tensor::Tensor k;
    tensor::Tensor v;
    project_qkv(x, pos_tensor, q, k, v);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    tensor::Tensor attn_out = kv_cache
        ? kv_cache->prefill_attention(layer_idx, q, k, v, scale, mask)
        : nn::F::attention(q, k, v, mask, nullptr, scale, -1);
    return finish_output(attn_out, S, B, was_2d);
}

tensor::Tensor MossGPT2Attention::forward_decode(
    const tensor::Tensor& x,
    nn::KVCache& kv_cache,
    int layer_idx,
    const tensor::Tensor& pos_tensor,
    const tensor::Tensor& valid_len_tensor) {
    tensor::Context& context = tensor::require_same_context(x, pos_tensor, valid_len_tensor);
    tensor::Context::BackendGuard guard = enter_backend(context);
    const bool was_2d = (x.ndim() == 2);
    const int64_t B = was_2d ? 1 : x.size(0);
    const int64_t S = x.size(-2);
    tensor::Tensor q;
    tensor::Tensor k;
    tensor::Tensor v;
    project_qkv(x, pos_tensor, q, k, v);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    tensor::Tensor attn_out = kv_cache.decode_attention(
        layer_idx, q, k, v, pos_tensor, valid_len_tensor, scale);
    return finish_output(attn_out, S, B, was_2d);
}

tensor::Tensor MossGPT2MLP::forward(const tensor::Tensor& x) {
    tensor::Context& context = tensor::require_context(x);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor h = fc_in.forward(x).gelu(); // activation_function == "gelu_new"
    return fc_out.forward(h);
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

tensor::Tensor MossGPT2Block::forward_full(
    const tensor::Tensor& x_in,
    const tensor::Tensor& pos_tensor,
    const tensor::Tensor& mask,
    nn::KVCache* kv_cache,
    int layer_idx) {
    tensor::Context& context = tensor::require_same_context(x_in, pos_tensor, mask);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor h = attn.forward_full(
        ln1.forward(x_in), pos_tensor, mask, kv_cache, layer_idx);
    tensor::Tensor x = x_in + h;
    tensor::Tensor f = mlp.forward(ln2.forward(x));
    return x + f;
}

tensor::Tensor MossGPT2Block::forward_decode(
    const tensor::Tensor& x_in,
    nn::KVCache& kv_cache,
    int layer_idx,
    const tensor::Tensor& pos_tensor,
    const tensor::Tensor& valid_len_tensor) {
    tensor::Context& context = tensor::require_same_context(x_in, pos_tensor, valid_len_tensor);
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor h = attn.forward_decode(
        ln1.forward(x_in), kv_cache, layer_idx, pos_tensor, valid_len_tensor);
    tensor::Tensor x = x_in + h;
    tensor::Tensor f = mlp.forward(ln2.forward(x));
    return x + f;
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

    runtime::Graph global_step_graph;
    tensor::Tensor global_in;    // F32 [1, hidden]
    tensor::Tensor global_ctrl;  // I32 [2]: pos_id, valid_len
    tensor::Tensor global_out;   // F32 [1, hidden]

    runtime::Graph local_text_graph;
    tensor::Tensor local_text_in;    // F32 [1, hidden]
    tensor::Tensor local_text_ctrl;  // I32 [2]: pos_id=0, valid_len=1
    tensor::Tensor local_text_out;   // F32 [1, 2]

    std::vector<runtime::Graph> local_audio_graphs;
    std::vector<tensor::Tensor> local_audio_ins;
    std::vector<tensor::Tensor> local_audio_ctrls;
    std::vector<tensor::Tensor> local_audio_outs;

    ~DecodeScratch() {
        global_step_graph.reset();
        local_text_graph.reset();
        for (runtime::Graph& g : local_audio_graphs) g.reset();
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

        const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(b);
        runtime::Executor exec(b, nullptr, policy);

        // Global single-step decode graph: [1, hidden] -> global_ln_f([1, hidden])
        {
            tensor::Context ctx(b, policy);
            global_in = ctx.input<float>("moss.g_in", {1, hidden_size});
            global_ctrl = ctx.input<int32_t>("moss.g_ctrl", {2});
            tensor::Tensor pos_view = global_ctrl.slice(0, 0, 1);
            tensor::Tensor len_view = global_ctrl.slice(0, 1, 2);
            tensor::Tensor h = global_in;
            for (size_t i = 0; i < owner.global_layers.size(); ++i) {
                h = owner.global_layers[i].forward_decode(
                    h, *global_kv, static_cast<int>(i), pos_view, len_view);
            }
            global_out = owner.global_ln_f.forward(h);
            global_step_graph = exec.build(ctx, global_out, {.persistent = true});
            if (!global_step_graph.is_valid()) return false;
        }

        // Local pos=0 graph: global_h -> local_layers -> local_ln_f -> text_cand_head -> [1, 2]
        {
            tensor::Context ctx(b, policy);
            local_text_in = ctx.input<float>("moss.lt_in", {1, hidden_size});
            local_text_ctrl = ctx.input<int32_t>("moss.lt_ctrl", {2});
            tensor::Tensor pos_view = local_text_ctrl.slice(0, 0, 1);
            tensor::Tensor len_view = local_text_ctrl.slice(0, 1, 2);
            tensor::Tensor h = local_text_in;
            for (size_t i = 0; i < owner.local_layers.size(); ++i) {
                h = owner.local_layers[i].forward_decode(
                    h, *local_kv, static_cast<int>(i), pos_view, len_view);
            }
            h = owner.local_ln_f.forward(h);
            ggml_tensor* logits_raw = nn::functional::detail::linear(
                ctx.native_handle(), h.as_ggml_2d(), text_cand_head, nullptr, b, policy);
            local_text_out = tensor::Tensor::from_ggml(ctx, logits_raw, {1, 2});
            local_text_graph = exec.build(ctx, local_text_out, {.persistent = true});
            if (!local_text_graph.is_valid()) return false;
        }

        // Local pos=1..n_vq graphs (1 per channel): [1, hidden] -> local_layers -> local_ln_f -> aemb[ch] -> [1, 1024]
        local_audio_graphs.resize(static_cast<size_t>(n_vq));
        local_audio_ins.resize(static_cast<size_t>(n_vq));
        local_audio_ctrls.resize(static_cast<size_t>(n_vq));
        local_audio_outs.resize(static_cast<size_t>(n_vq));
        for (int ch = 0; ch < n_vq; ++ch) {
            const size_t idx = static_cast<size_t>(ch);
            tensor::Context ctx(b, policy);
            local_audio_ins[idx] = ctx.input<float>("moss.la_in", {1, hidden_size});
            local_audio_ctrls[idx] = ctx.input<int32_t>("moss.la_ctrl", {2});
            tensor::Tensor pos_view = local_audio_ctrls[idx].slice(0, 0, 1);
            tensor::Tensor len_view = local_audio_ctrls[idx].slice(0, 1, 2);
            tensor::Tensor h = local_audio_ins[idx];
            for (size_t i = 0; i < owner.local_layers.size(); ++i) {
                h = owner.local_layers[i].forward_decode(
                    h, *local_kv, static_cast<int>(i), pos_view, len_view);
            }
            h = owner.local_ln_f.forward(h);
            ggml_tensor* head_w = owner.audio_embeddings[idx].weight.tensor();
            ggml_tensor* logits_raw = nn::functional::detail::linear(
                ctx.native_handle(), h.as_ggml_2d(), head_w, nullptr, b, policy);
            local_audio_outs[idx] = tensor::Tensor::from_ggml(ctx, logits_raw, {1, audio_vocab});
            local_audio_graphs[idx] = exec.build(ctx, local_audio_outs[idx], {.persistent = true});
            if (!local_audio_graphs[idx].is_valid()) return false;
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

    wte.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

    audio_embeddings.clear();
    audio_embeddings.resize(static_cast<size_t>(cfg.n_vq));
    for (nn::Embedding& emb : audio_embeddings) {
        emb.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    }

    global_layers.clear();
    global_layers.resize(static_cast<size_t>(cfg.num_layers));
    for (MossGPT2Block& blk : global_layers) {
        // Global transformer blocks use standard sensitivity so Linear weights quantize to Q4_K_M
        blk.configure(cfg.hidden_size, cfg.num_heads, cfg.rope_base, cfg.norm_eps, false);
    }
    global_ln_f.eps = cfg.norm_eps;

    local_layers.clear();
    local_layers.resize(static_cast<size_t>(cfg.local_layers));
    for (MossGPT2Block& blk : local_layers) {
        // Keep tiny 1-layer local transformer F16 for high-precision multi-codebook prediction
        blk.configure(cfg.hidden_size, cfg.num_heads, cfg.rope_base, cfg.norm_eps, true);
    }
    local_ln_f.eps = cfg.norm_eps;
}

bool MossTTSNanoLM::load(const std::string& gguf_path, ggml_backend_t target_backend) {
    if (!target_backend) return false;
    scratch_.reset();
    text_emb_host_.reset();
    audio_emb_hosts_.clear();
    weights_.reset();

    try {
        io::GGUFSource source(gguf_path);
        const gguf_context* gctx = source.metadata_context();
        if (gctx) {
            MossLMConfig cfg = config;
            io::read_u32(gctx, "moss_lm.hidden_size", cfg.hidden_size);
            io::read_u32(gctx, "moss_lm.num_layers", cfg.num_layers);
            io::read_u32(gctx, "moss_lm.local_layers", cfg.local_layers);
            io::read_u32(gctx, "moss_lm.num_heads", cfg.num_heads);
            io::read_u32(gctx, "moss_lm.head_dim", cfg.head_dim);
            io::read_u32(gctx, "moss_lm.ffn_dim", cfg.ffn_dim);
            io::read_u32(gctx, "moss_lm.vocab_size", cfg.vocab_size);
            io::read_u32(gctx, "moss_lm.n_vq", cfg.n_vq);
            io::read_u32(gctx, "moss_lm.audio_vocab_size", cfg.audio_vocab_size);
            io::read_u32(gctx, "moss_lm.audio_pad_token_id", cfg.audio_pad_token_id);
            io::read_u32(gctx, "moss_lm.max_position_embeddings", cfg.max_position_embeddings);
            io::read_f32(gctx, "moss_lm.rope_base", cfg.rope_base);
            io::read_f32(gctx, "moss_lm.norm_eps", cfg.norm_eps);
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

        io::LoadResult loaded = io::load_into(*this, source, target_backend);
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
    std::vector<float>& tmp_row) const {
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
    runtime::Workspace* workspace,
    const std::function<void(const int32_t* frame_codes, int nq, int frame_idx)>& on_frame) {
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
            const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(target_backend);
            tensor::Context ctx(target_backend, policy);

            tensor::Tensor x = ctx.constant<float>("moss.prefill_x", {prompt_len, D}, prefill_emb);
            std::vector<int32_t> pos_vals(static_cast<size_t>(prompt_len));
            std::iota(pos_vals.begin(), pos_vals.end(), 0);
            tensor::Tensor pos_t = ctx.constant<int32_t>("moss.prefill_pos", {prompt_len}, pos_vals);
            const std::vector<float> mask_vec = nn::F::causal_mask(prompt_len, config.num_heads);
            tensor::Tensor mask_t = ctx.constant<float>(
                "moss.prefill_mask", {config.num_heads, prompt_len, prompt_len}, mask_vec);

            for (size_t i = 0; i < global_layers.size(); ++i) {
                x = global_layers[i].forward_full(
                    x, pos_t, mask_t, scratch_->global_kv.get(), static_cast<int>(i));
            }
            tensor::Tensor last_x = x.slice(0, prompt_len - 1, prompt_len); // [1, D]
            tensor::Tensor out_h = global_ln_f.forward(last_x);

            runtime::Executor ex(target_backend, workspace, policy);
            runtime::Graph graph = ex.build(ctx, out_h);
            graph.run();
            global_h = graph.read_output<float>(out_h);
        }

        if (!params.dump_dir.empty()) {
            dump_f32(params.dump_dir, "lm_prefill_h.bin", global_h.data(), global_h.size());
        }

        // 2. Autoregressive frame loop
        const int audio_vocab = config.audio_vocab_size;
        std::vector<std::vector<int32_t>> channel_histories(static_cast<size_t>(eff_nq));
        for (std::vector<int32_t>& h : channel_histories) h.reserve(static_cast<size_t>(max_steps));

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
            scratch_->local_text_graph.run();
            scratch_->local_text_graph.read_output(scratch_->local_text_out, text_cand_logits.data(), 2);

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
                const size_t ch_idx = static_cast<size_t>(ch);
                const int lpos = 1 + ch;
                const int32_t lctrl[2] = {lpos, lpos + 1};
                runtime::Graph& g = scratch_->local_audio_graphs[ch_idx];
                g.set_input(scratch_->local_audio_ins[ch_idx], local_in_vec.data(), static_cast<size_t>(D));
                g.set_input(scratch_->local_audio_ctrls[ch_idx], lctrl, 2);
                g.run();
                g.read_output(scratch_->local_audio_outs[ch_idx], audio_logits.data(), audio_logits.size());

                if (step == 0 && ch == 0 && !params.dump_dir.empty()) {
                    dump_f32(params.dump_dir, "lm_audio0_logits.bin", audio_logits.data(), audio_logits.size());
                }

                tts::shared::apply_repetition_penalty(
                    audio_logits.data(),
                    audio_vocab,
                    channel_histories[ch_idx],
                    params.audio_repetition_penalty,
                    true);

                const int32_t tok = sample_logits_top_k_top_p(
                    audio_logits.data(), audio_vocab,
                    params.do_sample, params.audio_temperature, params.audio_top_k, params.audio_top_p,
                    rng, sort_buf);

                frame_codes[ch_idx] = tok;
                channel_histories[ch_idx].push_back(tok);
                if (ch + 1 < eff_nq) {
                    audio_emb_hosts_[ch_idx]->read_row_f32(tok, local_in_vec.data());
                }
            }

            res.audio_tokens.insert(res.audio_tokens.end(), frame_codes.begin(), frame_codes.end());
            ++res.generated_frames;

            if (on_frame) {
                on_frame(frame_codes.data(), eff_nq, step);
            }

            next_row[0] = config.audio_assistant_slot_token_id;
            for (int ch = 0; ch < n_vq; ++ch) {
                next_row[static_cast<size_t>(1 + ch)] = frame_codes[static_cast<size_t>(ch)];
            }
            embed_rows(next_row.data(), 1, next_global_emb, tmp_row);

            const int32_t gctrl[2] = {cur_global_len, cur_global_len + 1};
            scratch_->global_step_graph.set_input(scratch_->global_in, next_global_emb.data(), static_cast<size_t>(D));
            scratch_->global_step_graph.set_input(scratch_->global_ctrl, gctrl, 2);
            scratch_->global_step_graph.run();
            scratch_->global_step_graph.read_output(scratch_->global_out, global_h.data(), static_cast<size_t>(D));
            ++cur_global_len;
        }
        return res;
    } catch (const std::exception& e) {
        std::cerr << "[MOSS LM] generate exception: " << e.what() << "\n";
        return res;
    }
}

} // namespace moss_tts_nano
