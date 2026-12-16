#include "providers/indextts/models/unified_voice.h"

#include "ggml-alloc.h"
#include "ggml-impl.h"
#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace indextts {
namespace {

std::atomic<uint64_t> g_next_index_gpt_uid{50000};

class FilteredSource final : public nn::io::Source {
public:
    FilteredSource(nn::io::Source& inner, const std::unordered_set<size_t>& excluded)
        : inner_(inner) {
        const size_t n = inner_.size();
        map_.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (excluded.count(i)) continue;
            const size_t idx = map_.size();
            map_.push_back(i);
            by_name_.emplace(inner_.info(i).name, idx);
        }
    }

    size_t size() const override { return map_.size(); }
    const nn::io::TensorInfo& info(size_t index) const override {
        return inner_.info(map_.at(index));
    }
    std::optional<size_t> find(std::string_view name) const override {
        const auto it = by_name_.find(std::string(name));
        if (it == by_name_.end()) return std::nullopt;
        return it->second;
    }
    bool read(size_t index, size_t offset, void* destination, size_t bytes) override {
        return inner_.read(map_.at(index), offset, destination, bytes);
    }

private:
    nn::io::Source& inner_;
    std::vector<size_t> map_;
    std::unordered_map<std::string, size_t> by_name_;
};

std::vector<float> build_gpt_causal_mask(int T, int n_head) {
    std::vector<float> mask(static_cast<size_t>(T) * T * n_head, -std::numeric_limits<float>::infinity());
    for (int h = 0; h < n_head; ++h) {
        for (int q = 0; q < T; ++q) {
            for (int k = 0; k <= q; ++k) {
                mask[static_cast<size_t>(h) * T * T + q * T + k] = 0.0f;
            }
        }
    }
    return mask;
}

void dump_f32_file(const std::string& dir, const std::string& name, const float* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(std::filesystem::u8path(dir));
    std::ofstream f(std::filesystem::u8path(dir) / name, std::ios::binary);
    if (f) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

int sample_token(
    const float* raw_logits,
    int vocab,
    const std::vector<int32_t>& generated,
    float temperature,
    float top_p,
    int top_k,
    float repetition_penalty,
    std::mt19937_64& rng,
    std::vector<float>& logits,
    std::vector<std::pair<float, int32_t>>& work
) {
    logits.assign(raw_logits, raw_logits + vocab);

    // HF RepetitionPenaltyLogitsProcessor
    if (repetition_penalty > 1.0f && !generated.empty()) {
        for (int32_t tok : generated) {
            if (tok < 0 || tok >= vocab) continue;
            float& s = logits[static_cast<size_t>(tok)];
            s = (s < 0.0f) ? (s * repetition_penalty) : (s / repetition_penalty);
        }
    }

    const int k = std::clamp(top_k, 1, vocab);
    const float temp = std::max(1e-5f, temperature);
    work.resize(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) {
        work[static_cast<size_t>(i)] = {logits[static_cast<size_t>(i)] / temp, i};
    }
    std::partial_sort(work.begin(), work.begin() + k, work.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    const double max_l = work[0].first;
    double total_exp = 0.0;
    for (int i = 0; i < vocab; ++i) {
        const double v = work[static_cast<size_t>(i)].first;
        if (std::isfinite(v)) total_exp += std::exp(v - max_l);
    }
    if (total_exp <= 0.0) return work[0].second;

    double cum = 0.0;
    int keep = 0;
    for (int i = 0; i < k; ++i) {
        const double p = std::exp(work[static_cast<size_t>(i)].first - max_l) / total_exp;
        cum += p;
        ++keep;
        if (cum > static_cast<double>(top_p) && i > 0) {
            break;
        }
    }
    keep = std::max(1, keep);

    double sum_w = 0.0;
    std::vector<double> probs(static_cast<size_t>(keep));
    for (int i = 0; i < keep; ++i) {
        const double w = std::exp(work[static_cast<size_t>(i)].first - max_l);
        probs[static_cast<size_t>(i)] = w;
        sum_w += w;
    }
    std::uniform_real_distribution<double> u01(0.0, sum_w);
    double r = u01(rng);
    for (int i = 0; i < keep; ++i) {
        r -= probs[static_cast<size_t>(i)];
        if (r <= 0.0) return work[static_cast<size_t>(i)].second;
    }
    return work[static_cast<size_t>(keep - 1)].second;
}

} // namespace

struct IndexUnifiedVoiceModel::HostTable {
    std::vector<uint8_t> data;
    ggml_type storage_type = GGML_TYPE_COUNT;
    int64_t dim = 0;
    int64_t rows = 0;
    size_t row_bytes = 0;

    bool load(nn::io::Source& src, const char* name, std::optional<size_t>& out_idx) {
        out_idx = src.find(name);
        if (!out_idx.has_value()) {
            std::cerr << "[IndexTTS GPT] missing host table: " << name << std::endl;
            return false;
        }
        const auto& info = src.info(*out_idx);
        if (info.storage_shape.size() < 2) return false;
        storage_type = info.storage_type;
        const size_t blk = static_cast<size_t>(ggml_blck_size(storage_type));
        if (blk == 0 || (static_cast<size_t>(info.storage_shape[0]) % blk) != 0) return false;
        dim = info.storage_shape[0];
        rows = info.storage_shape[1];
        row_bytes = ggml_row_size(storage_type, dim);
        const size_t total = row_bytes * static_cast<size_t>(rows);
        data.resize(total);
        constexpr size_t kChunk = 16 * 1024 * 1024;
        for (size_t off = 0; off < total;) {
            const size_t step = std::min(kChunk, total - off);
            if (!src.read(*out_idx, off, data.data() + off, step)) return false;
            off += step;
        }
        return true;
    }

    void read_row_f32(int64_t r, float* dst) const {
        r = std::clamp<int64_t>(r, 0, rows - 1);
        const uint8_t* ptr = data.data() + static_cast<size_t>(r) * row_bytes;
        if (storage_type == GGML_TYPE_F32) {
            std::memcpy(dst, ptr, static_cast<size_t>(dim) * sizeof(float));
        } else if (const auto* traits = ggml_get_type_traits(storage_type); traits && traits->to_float) {
            traits->to_float(ptr, dst, dim);
        }
    }
};

struct IndexUnifiedVoiceModel::DecodeScratch {
    ggml_backend_t backend = nullptr;
    int max_cap = 0;
    int dim = 1280;
    int vocab_mel = 8194;
    std::unique_ptr<nn::KVCache> kv;

    ggml_context* dev_ctx = nullptr;
    ggml_backend_buffer_t dev_buf = nullptr;
    ggml_tensor* in_x = nullptr;   // F32 [dim, 1]
    ggml_tensor* ctrl = nullptr;   // I32 [2]: pos_id, valid_len

    ggml_context* host_ctx = nullptr;
    ggml_backend_buffer_t host_buf = nullptr;
    float* in_host = nullptr;
    int32_t* ctrl_host = nullptr;
    float* out_host = nullptr;
    std::vector<float> fallback_out;

    std::unique_ptr<nn::Context> graph_ctx;
    ggml_cgraph* graph = nullptr;
    ggml_tensor* out_logits = nullptr;
    std::unique_ptr<nn::Executor> executor;

    ~DecodeScratch() {
        executor.reset();
        graph_ctx.reset();
        kv.reset();
        if (host_buf) ggml_backend_buffer_free(host_buf);
        if (host_ctx) ggml_free(host_ctx);
        if (dev_buf) ggml_backend_buffer_free(dev_buf);
        if (dev_ctx) ggml_free(dev_ctx);
    }

    bool init(IndexUnifiedVoiceModel& owner, ggml_backend_t b, int needed_cap) {
        backend = b;
        dim = owner.cfg_.model_dim;
        vocab_mel = owner.cfg_.vocab_mel;
        max_cap = std::min(owner.cfg_.max_text_tokens + owner.cfg_.max_mel_tokens + 64,
                           std::max(1024, needed_cap));

        nn::KVCacheConfig kv_cfg;
        kv_cfg.key_type = GGML_TYPE_F16;
        kv_cfg.value_type = GGML_TYPE_F16;
        kv = std::make_unique<nn::KVCache>();
        if (!kv->allocate(b, owner.cfg_.head_dim, max_cap, owner.cfg_.num_heads, owner.cfg_.num_layers, kv_cfg)) {
            return false;
        }

        ggml_init_params d_init{ggml_tensor_overhead() * 8, nullptr, true};
        dev_ctx = ggml_init(d_init);
        if (!dev_ctx) return false;
        in_x = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_F32, dim, 1);
        ctrl = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_I32, 2);
        dev_buf = ggml_backend_alloc_ctx_tensors(dev_ctx, b);
        if (!dev_buf) return false;

        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        ggml_backend_buffer_type_t host_buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (host_buft) {
            ggml_init_params h_init{ggml_tensor_overhead() * 8, nullptr, true};
            host_ctx = ggml_init(h_init);
            if (host_ctx) {
                ggml_tensor* hi = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, dim);
                ggml_tensor* hc = ggml_new_tensor_1d(host_ctx, GGML_TYPE_I32, 2);
                ggml_tensor* ho = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, vocab_mel);
                host_buf = ggml_backend_alloc_ctx_tensors_from_buft(host_ctx, host_buft);
                if (host_buf) {
                    in_host = static_cast<float*>(hi->data);
                    ctrl_host = static_cast<int32_t*>(hc->data);
                    out_host = static_cast<float*>(ho->data);
                } else {
                    ggml_free(host_ctx);
                    host_ctx = nullptr;
                }
            }
        }
        fallback_out.resize(static_cast<size_t>(vocab_mel));

        const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(backend);
        graph_ctx = std::make_unique<nn::Context>(32 * 1024 * 1024);
        graph_ctx->set_compute_policy(policy);
        ggml_context* gctx = graph_ctx->native_handle();
        ggml_tensor* pos_view = ggml_view_1d(gctx, ctrl, 1, 0);
        ggml_tensor* len_view = ggml_view_1d(gctx, ctrl, 1, sizeof(int32_t));

        ggml_tensor* h = in_x;
        for (size_t i = 0; i < owner.blocks.size(); ++i) {
            h = owner.blocks[i].forward_decode(
                *graph_ctx, h, *kv, static_cast<int>(i), pos_view, len_view, backend);
        }
        h = owner.ln_f.forward(*graph_ctx, h);
        h = owner.final_norm.forward(*graph_ctx, h);
        out_logits = owner.mel_head.forward(*graph_ctx, h);

        graph = graph_ctx->build(out_logits, 8192);
        graph->uid = g_next_index_gpt_uid.fetch_add(1, std::memory_order_relaxed);
        executor = std::make_unique<nn::Executor>(backend, nullptr, policy);
        executor->prepare(*graph_ctx, graph);
        graph_ctx->materialize();
        return true;
    }

    void run_step(const float* emb_f32, int pos_id, int valid_len, float* dst_logits) {
        const float* in_ptr = emb_f32;
        if (in_host) {
            std::memcpy(in_host, emb_f32, static_cast<size_t>(dim) * sizeof(float));
            in_ptr = in_host;
        }
        int32_t cvals[2] = {pos_id, valid_len};
        const int32_t* ctrl_ptr = cvals;
        if (ctrl_host) {
            ctrl_host[0] = pos_id;
            ctrl_host[1] = valid_len;
            ctrl_ptr = ctrl_host;
        }
        ggml_backend_tensor_set_async(backend, in_x, in_ptr, 0, static_cast<size_t>(dim) * sizeof(float));
        ggml_backend_tensor_set_async(backend, ctrl, ctrl_ptr, 0, 2 * sizeof(int32_t));
        executor->compute(*graph_ctx, graph);
        float* out_ptr = out_host ? out_host : fallback_out.data();
        ggml_backend_tensor_get_async(backend, out_logits, out_ptr, 0, static_cast<size_t>(vocab_mel) * sizeof(float));
        executor->synchronize();
        std::memcpy(dst_logits, out_ptr, static_cast<size_t>(vocab_mel) * sizeof(float));
    }
};

ggml_tensor* EmoConformerAttn::forward(nn::Context& context, ggml_tensor* x, ggml_tensor* pos_emb) {
    ggml_context* ctx = context.native_handle();
    const int64_t T = x->ne[1];
    const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(d_k));

    ggml_tensor* q_h = ggml_reshape_3d(ctx, indextts_linear_forward(context, q, x), d_k, n_head, T);
    ggml_tensor* k_h = ggml_reshape_3d(ctx, indextts_linear_forward(context, k, x), d_k, n_head, T);
    ggml_tensor* v_h = ggml_reshape_3d(ctx, indextts_linear_forward(context, v, x), d_k, n_head, T);
    ggml_tensor* p_h = ggml_reshape_3d(ctx, indextts_linear_forward(context, pos, pos_emb), d_k, n_head, T);

    // Note ConformerEncoder RelPositionMultiHeadedAttention adds pbu/pbv on [T, H, D], then transposes to [D, T, H].
    ggml_tensor* pbu_f32 = (pbu.tensor()->type == GGML_TYPE_F32)
        ? pbu.tensor() : ggml_cast(ctx, pbu.tensor(), GGML_TYPE_F32);
    ggml_tensor* pbv_f32 = (pbv.tensor()->type == GGML_TYPE_F32)
        ? pbv.tensor() : ggml_cast(ctx, pbv.tensor(), GGML_TYPE_F32);
    ggml_tensor* u3 = ggml_reshape_3d(ctx, pbu_f32, d_k, n_head, 1);
    ggml_tensor* v3 = ggml_reshape_3d(ctx, pbv_f32, d_k, n_head, 1);
    ggml_tensor* q_u = ggml_cont(ctx, ggml_permute(ctx, ggml_add(ctx, q_h, u3), 0, 2, 1, 3)); // [d_k, T, n_head]
    ggml_tensor* q_v = ggml_cont(ctx, ggml_permute(ctx, ggml_add(ctx, q_h, v3), 0, 2, 1, 3));
    ggml_tensor* K = ggml_cont(ctx, ggml_permute(ctx, k_h, 0, 2, 1, 3));
    ggml_tensor* P = ggml_cont(ctx, ggml_permute(ctx, p_h, 0, 2, 1, 3));
    ggml_tensor* V = ggml_cont(ctx, ggml_permute(ctx, v_h, 0, 2, 1, 3));

    ggml_tensor* ac = ggml_mul_mat(ctx, K, q_u); // [T(k), T(q), n_head]
    ggml_tensor* bd = ggml_mul_mat(ctx, P, q_v); // Note: upstream comments out rel_shift!
    ggml_tensor* scores = ggml_scale(ctx, ggml_add(ctx, ac, bd), inv_sqrt_dk);
    ggml_tensor* probs = ggml_soft_max(ctx, scores);

    ggml_tensor* V_t = ggml_cont(ctx, ggml_permute(ctx, V, 1, 0, 2, 3)); // [T, d_k, n_head]
    ggml_tensor* ctx_v = ggml_mul_mat(ctx, V_t, probs); // [d_k, T, n_head]
    ctx_v = ggml_cont(ctx, ggml_permute(ctx, ctx_v, 0, 2, 1, 3)); // [d_k, n_head, T]
    return indextts_linear_forward(context, out, ggml_reshape_2d(ctx, ctx_v, n_head * d_k, T));
}

ggml_tensor* EmoConformerConv::forward(nn::Context& context, ggml_tensor* x, ggml_backend_t backend) {
    ggml_context* ctx = context.native_handle();
    const int64_t T = x->ne[1];
    ggml_tensor* h_lc = ggml_cont(ctx, ggml_transpose(ctx, x)); // [T, D]
    h_lc = conv1d_lcn_forward(context, pw1, h_lc, backend); // [T, 2*D]
    ggml_tensor* h_cl = ggml_cont(ctx, ggml_transpose(ctx, h_lc)); // [2*D, T]
    ggml_tensor* a = ggml_view_2d(ctx, h_cl, dim, T, h_cl->nb[1], 0);
    ggml_tensor* b = ggml_view_2d(ctx, h_cl, dim, T, h_cl->nb[1], static_cast<size_t>(dim) * sizeof(float));
    ggml_tensor* glu = ggml_mul(ctx, a, ggml_sigmoid(ctx, b));
    h_lc = ggml_cont(ctx, ggml_transpose(ctx, glu)); // [T, D]
    h_lc = conv1d_lcn_forward(context, dw, h_lc, backend);
    ggml_tensor* h = ln.forward(context, ggml_cont(ctx, ggml_transpose(ctx, h_lc))); // [D, T]
    h = ggml_silu(ctx, h);
    h_lc = conv1d_lcn_forward(context, pw2, ggml_cont(ctx, ggml_transpose(ctx, h)), backend);
    return ggml_cont(ctx, ggml_transpose(ctx, h_lc));
}

ggml_tensor* EmoConformerLayer::forward(nn::Context& context, ggml_tensor* x, ggml_tensor* pos_emb, ggml_backend_t backend) {
    ggml_context* ctx = context.native_handle();
    x = ggml_add(ctx, x, sa.forward(context, nm.forward(context, x), pos_emb));
    x = ggml_add(ctx, x, cm.forward(context, nc.forward(context, x), backend));
    x = ggml_add(ctx, x, ff.forward(context, nf.forward(context, x)));
    return no.forward(context, x);
}

ggml_tensor* EmoPerceiverLayer::forward(nn::Context& context, ggml_tensor* latents, ggml_tensor* ctx_feat) {
    ggml_context* ctx = context.native_handle();
    const int64_t N_q = latents->ne[1];
    // cross_attn_include_queries=True
    ggml_tensor* full_ctx = ggml_concat(ctx, latents, ctx_feat, 1); // [1024, 1 + T']
    const int64_t N_k = full_ctx->ne[1];
    const int dim_inner = heads * dim_head; // 256
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim_head));

    ggml_tensor* q_proj = ggml_reshape_3d(ctx, indextts_linear_forward(context, q, latents), dim_head, heads, N_q);
    ggml_tensor* kv_proj = indextts_linear_forward(context, kv, full_ctx); // [512, N_k]
    ggml_tensor* k_proj = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, kv_proj, dim_inner, N_k, kv_proj->nb[1], 0)), dim_head, heads, N_k);
    ggml_tensor* v_proj = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_view_2d(ctx, kv_proj, dim_inner, N_k, kv_proj->nb[1], static_cast<size_t>(dim_inner) * sizeof(float))), dim_head, heads, N_k);

    ggml_tensor* Q = ggml_cont(ctx, ggml_permute(ctx, q_proj, 0, 2, 1, 3));
    ggml_tensor* K = ggml_cont(ctx, ggml_permute(ctx, k_proj, 0, 2, 1, 3));
    ggml_tensor* V = ggml_cont(ctx, ggml_permute(ctx, v_proj, 0, 2, 1, 3));
    ggml_tensor* probs = ggml_soft_max(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, K, Q), scale));
    ggml_tensor* att = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_permute(ctx, V, 1, 0, 2, 3)), probs);
    att = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, att, 0, 2, 1, 3)), dim_inner, N_q);
    latents = ggml_add(ctx, latents, indextts_linear_forward(context, out, att));

    // GEGLU FFN: perceiver.py::GEGLU splits [first=x, second=gate] -> F.gelu(gate) * x
    ggml_tensor* ff_h = indextts_linear_forward(context, ff1, latents);
    const int64_t half_ff = ff_h->ne[0] / 2;
    ggml_tensor* ff_x = ggml_cont(ctx, ggml_view_2d(ctx, ff_h, half_ff, N_q, ff_h->nb[1], 0));
    ggml_tensor* ff_gate = ggml_cont(ctx, ggml_view_2d(
        ctx, ff_h, half_ff, N_q, ff_h->nb[1], static_cast<size_t>(half_ff) * ff_h->nb[0]));
    ggml_tensor* act = ggml_mul(ctx, ff_x, ggml_gelu_erf(ctx, ff_gate));
    return ggml_add(ctx, latents, indextts_linear_forward(context, ff2, act));
}

ggml_tensor* GPT2Block::forward_full(
    nn::Context& context, ggml_tensor* x, ggml_tensor* mask, nn::KVCache* kv, int layer_idx, ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    const int64_t S = x->ne[1];
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    ggml_tensor* h = ln1.forward(context, x);
    ggml_tensor* qkv = indextts_linear_forward(context, c_attn, h); // [3*dim, S]
    ggml_tensor* q_raw = ggml_cont(ctx, ggml_view_2d(ctx, qkv, dim, S, qkv->nb[1], 0));
    ggml_tensor* k_raw = ggml_cont(ctx, ggml_view_2d(ctx, qkv, dim, S, qkv->nb[1], static_cast<size_t>(dim) * sizeof(float)));
    ggml_tensor* v_raw = ggml_cont(ctx, ggml_view_2d(ctx, qkv, dim, S, qkv->nb[1], static_cast<size_t>(2) * dim * sizeof(float)));

    ggml_tensor* Q = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, q_raw, head_dim, n_head, S), 0, 2, 1, 3));
    ggml_tensor* K = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, k_raw, head_dim, n_head, S), 0, 2, 1, 3));
    ggml_tensor* V = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, v_raw, head_dim, n_head, S), 0, 2, 1, 3));

    ggml_tensor* att = kv
        ? kv->prefill_attention(context, layer_idx, Q, K, V, scale, backend, mask)
        : ggml_ops_attention(ctx, Q, K, V, mask, nullptr, scale, -1, backend);
    att = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, att, 0, 2, 1, 3)), dim, S);
    x = ggml_add(ctx, x, indextts_linear_forward(context, c_proj, att));

    ggml_tensor* h2 = ln2.forward(context, x);
    ggml_tensor* m = ggml_gelu(ctx, indextts_linear_forward(context, fc, h2));
    return ggml_add(ctx, x, indextts_linear_forward(context, fcp, m));
}

ggml_tensor* GPT2Block::forward_decode(
    nn::Context& context, ggml_tensor* x, nn::KVCache& kv, int layer_idx,
    ggml_tensor* pos_tensor, ggml_tensor* valid_len_tensor, ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    ggml_tensor* h = ln1.forward(context, x);
    ggml_tensor* qkv = indextts_linear_forward(context, c_attn, h);
    ggml_tensor* q_raw = ggml_cont(ctx, ggml_view_2d(ctx, qkv, dim, 1, qkv->nb[1], 0));
    ggml_tensor* k_raw = ggml_cont(ctx, ggml_view_2d(ctx, qkv, dim, 1, qkv->nb[1], static_cast<size_t>(dim) * sizeof(float)));
    ggml_tensor* v_raw = ggml_cont(ctx, ggml_view_2d(ctx, qkv, dim, 1, qkv->nb[1], static_cast<size_t>(2) * dim * sizeof(float)));

    ggml_tensor* Q = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, q_raw, head_dim, n_head, 1), 0, 2, 1, 3));
    ggml_tensor* K = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, k_raw, head_dim, n_head, 1), 0, 2, 1, 3));
    ggml_tensor* V = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, v_raw, head_dim, n_head, 1), 0, 2, 1, 3));

    ggml_tensor* att = kv.decode_attention(
        context, layer_idx, Q, K, V, pos_tensor, valid_len_tensor, scale, backend, nullptr);
    att = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, att, 0, 2, 1, 3)), dim, 1);
    x = ggml_add(ctx, x, indextts_linear_forward(context, c_proj, att));

    ggml_tensor* h2 = ln2.forward(context, x);
    ggml_tensor* m = ggml_gelu(ctx, indextts_linear_forward(context, fc, h2));
    return ggml_add(ctx, x, indextts_linear_forward(context, fcp, m));
}

IndexUnifiedVoiceModel::IndexUnifiedVoiceModel(const UnifiedVoiceConfig& cfg)
    : ec_norm(submodule<IndexLayerNorm>("ec_norm", cfg.norm_eps)),
      ln_f(submodule<IndexLayerNorm>("ln_f", cfg.norm_eps)),
      final_norm(submodule<IndexLayerNorm>("fn", cfg.norm_eps)),
      cfg_(cfg) {
    ec_conv.stride_width = 2; ec_conv.stride_height = 2;
    ec_conv.padding_width = 0; ec_conv.padding_height = 0;
    for (int i = 0; i < cfg_.emo_conf_layers; ++i) {
        ec_layers.emplace_back(cfg_.emo_conf_dim, cfg_.emo_conf_heads);
    }
    for (int i = 0; i < cfg_.emo_perc_layers; ++i) {
        ep_layers.emplace_back(cfg_.emo_perc_heads, cfg_.emo_perc_head_dim);
    }
    for (int i = 0; i < cfg_.num_layers; ++i) {
        blocks.emplace_back(cfg_.model_dim, cfg_.num_heads, cfg_.norm_eps);
    }
}

IndexUnifiedVoiceModel::~IndexUnifiedVoiceModel() {
    scratch_.reset();
}

bool IndexUnifiedVoiceModel::load(const std::string& gguf_path, ggml_backend_t backend) {
    if (!backend) return false;
    scratch_.reset();
    try {
        nn::io::GGUFSource source(gguf_path);

        auto t_txt = std::make_unique<HostTable>();
        auto t_lang = std::make_unique<HostTable>();
        auto t_mel = std::make_unique<HostTable>();
        auto t_tpe = std::make_unique<HostTable>();
        auto t_mpe = std::make_unique<HostTable>();
        auto t_espk = std::make_unique<HostTable>();
        auto t_evec = std::make_unique<HostTable>();

        std::optional<size_t> i0, i1, i2, i3, i4, i5, i6;
        if (!t_txt->load(source, "txt_emb.weight", i0) ||
            !t_lang->load(source, "lang_emb.weight", i1) ||
            !t_mel->load(source, "mel_emb.weight", i2) ||
            !t_tpe->load(source, "txt_pe.weight", i3) ||
            !t_mpe->load(source, "mel_pe.weight", i4) ||
            !t_espk->load(source, "emo_spk_mat", i5) ||
            !t_evec->load(source, "emo_vec_mat", i6)) {
            return false;
        }

        txt_emb_store_ = std::move(t_txt);
        lang_emb_store_ = std::move(t_lang);
        mel_emb_store_ = std::move(t_mel);
        txt_pe_store_ = std::move(t_tpe);
        mel_pe_store_ = std::move(t_mpe);

        emo_spk_host_.resize(static_cast<size_t>(t_espk->rows) * t_espk->dim);
        for (int64_t r = 0; r < t_espk->rows; ++r) {
            t_espk->read_row_f32(r, emo_spk_host_.data() + static_cast<size_t>(r) * t_espk->dim);
        }
        emo_vec_host_.resize(static_cast<size_t>(t_evec->rows) * t_evec->dim);
        for (int64_t r = 0; r < t_evec->rows; ++r) {
            t_evec->read_row_f32(r, emo_vec_host_.data() + static_cast<size_t>(r) * t_evec->dim);
        }

        std::unordered_set<size_t> excluded{*i0, *i1, *i2, *i3, *i4, *i5, *i6};
        FilteredSource filtered(source, excluded);
        nn::io::LoadResult loaded = nn::io::load_into(*this, filtered, backend);
        if (!loaded) {
            std::cerr << "[IndexTTS GPT] load_into failed: " << loaded.error << std::endl;
            return false;
        }
        weights_ = loaded.state;
        this->to(backend);
        backend_ = backend;
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[IndexTTS GPT] load exception: " << e.what() << std::endl;
        return false;
    }
}

std::vector<float> IndexUnifiedVoiceModel::compute_emovec(
    const float* w2v_feat_1024,
    int n_frames,
    ggml_backend_t backend,
    nn::Workspace* workspace
) const {
    if (!loaded_ || !w2v_feat_1024 || n_frames < 3) return {};
    ggml_backend_t target = backend ? backend : backend_;

    nn::ComputePolicy policy = nn::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    nn::Context context(32 * 1024 * 1024);
    context.set_compute_policy(policy);
    ggml_context* ctx = context.native_handle();

    // w2v_feat_1024: [1024, T] -> Conv2dSubsampling2 expects [W=1024, H=T, C=1, B=1]
    ggml_tensor* feat = context.constant<float>(
        "ev.w2v", {1024, n_frames, 1, 1},
        nn::data::copy(w2v_feat_1024, static_cast<size_t>(n_frames) * 1024));

    auto* self = const_cast<IndexUnifiedVoiceModel*>(this);
    ggml_tensor* c = ggml_relu(ctx, self->ec_conv.forward(context, feat, target)); // [511, t', 512, 1]
    const int64_t tp = c->ne[1];
    // Permute [511, t', 512, 1] -> [511, 512, t', 1] -> [261632, t']
    ggml_tensor* flat = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, c, 0, 2, 1, 3)), c->ne[0] * c->ne[2], tp);
    ggml_tensor* x = indextts_linear_forward(context, self->ec_out, flat); // [512, tp]
    x = ggml_scale(ctx, x, std::sqrt(static_cast<float>(cfg_.emo_conf_dim)));

    ggml_tensor* pe_all = self->ec_pe.tensor(); // [512, 5000]
    ggml_tensor* pos_emb = ggml_cont(ctx, ggml_view_2d(ctx, pe_all, cfg_.emo_conf_dim, tp, pe_all->nb[1], 0));

    for (size_t i = 0; i < self->ec_layers.size(); ++i) {
        x = self->ec_layers[i].forward(context, x, pos_emb, target);
    }
    x = self->ec_norm.forward(context, x); // [512, tp]

    // PerceiverResampler
    ggml_tensor* ctx_feat = indextts_linear_forward(context, self->ep_pc, x); // [1024, tp]
    ggml_tensor* latents = (self->ep_lat.tensor()->type == GGML_TYPE_F32)
        ? self->ep_lat.tensor() : ggml_cast(ctx, self->ep_lat.tensor(), GGML_TYPE_F32); // [1024, 1]
    for (size_t i = 0; i < self->ep_layers.size(); ++i) {
        latents = self->ep_layers[i].forward(context, latents, ctx_feat);
    }
    // Perceiver RMSNorm: F.normalize(latents) * sqrt(1024) * gamma == ggml_rms_norm(1e-12f) * gamma
    latents = ggml_mul(ctx, ggml_rms_norm(ctx, latents, 1e-12f), self->ep_gamma.tensor());
    ggml_tensor* emovec = indextts_linear_forward(
        context, self->emo_layer, indextts_linear_forward(context, self->emovec_layer, latents));

    ggml_cgraph* graph = context.build(emovec, 4096);
    nn::Workspace local_ws(target);
    nn::Workspace* ws = workspace ? workspace : &local_ws;
    nn::Executor executor(target, ws, policy);
    executor.prepare(context, graph);
    context.materialize();
    executor.compute(context, graph);
    executor.synchronize();

    std::vector<float> out(static_cast<size_t>(cfg_.model_dim));
    ggml_backend_tensor_get(emovec, out.data(), 0, out.size() * sizeof(float));
    return out;
}

std::vector<float> IndexUnifiedVoiceModel::blend_emo_vector(
    const std::vector<float>& style_192,
    const std::vector<float>& base_emovec_1280,
    const std::vector<float>& emo_weights_8,
    float emo_alpha,
    bool normalize_bias,
    bool use_random,
    std::mt19937_64* rng
) const {
    if (emo_weights_8.size() != 8 || emo_spk_host_.empty() || emo_vec_host_.empty()) {
        return base_emovec_1280;
    }
    static constexpr int kEmoNum[8] = {3, 17, 2, 8, 4, 5, 10, 24};
    static constexpr float kEmoBias[8] = {0.9375f, 0.875f, 1.0f, 1.0f, 0.9375f, 0.9375f, 0.6875f, 0.5625f};

    std::vector<float> w = emo_weights_8;
    const float alpha = std::clamp(emo_alpha, 0.0f, 1.0f);
    if (alpha != 1.0f) {
        for (float& v : w) v = std::floor(v * alpha * 10000.0f) / 10000.0f;
    }
    if (normalize_bias) {
        float sum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            w[static_cast<size_t>(i)] *= kEmoBias[i];
            sum += w[static_cast<size_t>(i)];
        }
        if (sum > 0.8f) {
            const float sc = 0.8f / sum;
            for (float& v : w) v *= sc;
        }
    }

    double style_norm = 0.0;
    for (float v : style_192) style_norm += static_cast<double>(v) * v;
    style_norm = std::max(1e-12, std::sqrt(style_norm));

    std::vector<float> blended(static_cast<size_t>(cfg_.model_dim), 0.0f);
    int offset = 0;
    float w_sum = 0.0f;
    for (int g = 0; g < 8; ++g) {
        const int cnt = kEmoNum[g];
        int best_idx = 0;
        if (use_random && rng) {
            std::uniform_int_distribution<int> dist(0, cnt - 1);
            best_idx = dist(*rng);
        } else {
            double best_cos = -1e9;
            for (int i = 0; i < cnt; ++i) {
                const float* spk = emo_spk_host_.data() + static_cast<size_t>(offset + i) * 192;
                double dot = 0.0, nrm = 0.0;
                for (int d = 0; d < 192; ++d) {
                    dot += static_cast<double>(style_192[static_cast<size_t>(d)]) * spk[d];
                    nrm += static_cast<double>(spk[d]) * spk[d];
                }
                const double cos_v = dot / (style_norm * std::max(1e-12, std::sqrt(nrm)));
                if (cos_v > best_cos) {
                    best_cos = cos_v;
                    best_idx = i;
                }
            }
        }
        const float* evec = emo_vec_host_.data() + static_cast<size_t>(offset + best_idx) * cfg_.model_dim;
        const float wi = w[static_cast<size_t>(g)];
        w_sum += wi;
        for (int d = 0; d < cfg_.model_dim; ++d) {
            blended[static_cast<size_t>(d)] += wi * evec[d];
        }
        offset += cnt;
    }

    const float base_scale = 1.0f - w_sum;
    for (int d = 0; d < cfg_.model_dim; ++d) {
        blended[static_cast<size_t>(d)] += base_scale * base_emovec_1280[static_cast<size_t>(d)];
    }
    return blended;
}

GPTGenerateResult IndexUnifiedVoiceModel::generate(
    const std::vector<float>& style_192,
    const std::vector<float>& emovec_1280,
    const std::vector<int32_t>& raw_text_ids,
    int lang_id,
    const GPTGenerationParams& params,
    ggml_backend_t backend,
    std::mt19937_64& rng,
    nn::Workspace* workspace
) {
    GPTGenerateResult res;
    res.emovec = emovec_1280;
    ggml_backend_t b = backend ? backend : backend_;
    if (!loaded_ || !b || style_192.size() != 192 || emovec_1280.size() != static_cast<size_t>(cfg_.model_dim)) {
        return res;
    }

    const int D = cfg_.model_dim;
    const int V_mel = cfg_.vocab_mel;
    const int max_steps = std::max(1, params.max_new_tokens);

    // Filter out 0 and 1, wrap with [start_text_token(0), ..., stop_text_token(1)]
    std::vector<int32_t> txt_ids;
    txt_ids.reserve(raw_text_ids.size() + 2);
    txt_ids.push_back(cfg_.start_text_token);
    for (int32_t tid : raw_text_ids) {
        if (tid != cfg_.start_text_token && tid != cfg_.stop_text_token) {
            txt_ids.push_back(tid);
        }
    }
    txt_ids.push_back(cfg_.stop_text_token);
    if (static_cast<int>(txt_ids.size()) > cfg_.max_text_tokens + 2) {
        txt_ids.resize(static_cast<size_t>(cfg_.max_text_tokens + 1));
        txt_ids.push_back(cfg_.stop_text_token);
    }

    const int N_txt = static_cast<int>(txt_ids.size());
    const int P = 3 + N_txt + 1; // [3 conds] + [N_txt text] + [1 start_mel]
    const int needed_cap = P + max_steps + 16;

    if (!scratch_ || scratch_->backend != b || scratch_->max_cap < needed_cap) {
        scratch_ = std::make_unique<DecodeScratch>();
        if (!scratch_->init(*this, b, needed_cap)) {
            scratch_.reset();
            return res;
        }
    }

    // 1. Compute cond0 = spk_emb_proj(style) + emovec on GPU/backend, then build prefill emb [D, P]
    std::vector<float> spk_proj_vec(static_cast<size_t>(D), 0.0f);
    {
        nn::ComputePolicy policy = nn::ComputePolicy::for_backend(b);
        policy.activation_type = GGML_TYPE_F32;
        nn::Context ctx(4 * 1024 * 1024);
        ctx.set_compute_policy(policy);
        ggml_tensor* st = ctx.constant<float>("spk.in", {192, 1}, nn::data::copy(style_192));
        ggml_tensor* out = spk_proj.forward(ctx, st);
        ggml_cgraph* graph = ctx.build(out, 256);
        nn::Executor ex(b, workspace, policy);
        ex.prepare(ctx, graph);
        ctx.materialize();
        ex.compute(ctx, graph);
        ex.synchronize();
        ggml_backend_tensor_get(out, spk_proj_vec.data(), 0, spk_proj_vec.size() * sizeof(float));
    }

    std::vector<float> prefill_emb(static_cast<size_t>(P) * D, 0.0f);
    for (int d = 0; d < D; ++d) {
        prefill_emb[static_cast<size_t>(d)] = spk_proj_vec[static_cast<size_t>(d)] + emovec_1280[static_cast<size_t>(d)];
    }
    // positions 1 and 2 remain zeros

    std::vector<float> l_vec(static_cast<size_t>(D));
    lang_emb_store_->read_row_f32(lang_id, l_vec.data());

    std::vector<float> row_a(static_cast<size_t>(D)), row_b(static_cast<size_t>(D));
    for (int i = 0; i < N_txt; ++i) {
        txt_emb_store_->read_row_f32(txt_ids[static_cast<size_t>(i)], row_a.data());
        txt_pe_store_->read_row_f32(i, row_b.data());
        float* dst = prefill_emb.data() + static_cast<size_t>(3 + i) * D;
        for (int d = 0; d < D; ++d) {
            dst[d] = row_a[static_cast<size_t>(d)] + row_b[static_cast<size_t>(d)] + l_vec[static_cast<size_t>(d)];
        }
    }

    // Start mel token (8192) + mel_pos[0]
    mel_emb_store_->read_row_f32(cfg_.start_mel_token, row_a.data());
    mel_pe_store_->read_row_f32(0, row_b.data());
    float* start_dst = prefill_emb.data() + static_cast<size_t>(P - 1) * D;
    for (int d = 0; d < D; ++d) {
        start_dst[d] = row_a[static_cast<size_t>(d)] + row_b[static_cast<size_t>(d)];
    }

    // 2. Prefill GPT-2
    std::vector<float> logits(static_cast<size_t>(V_mel), 0.0f);
    {
        const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(b);
        nn::Context ctx(32 * 1024 * 1024);
        ctx.set_compute_policy(policy);
        ggml_context* gctx = ctx.native_handle();

        ggml_tensor* x = ctx.constant<float>("gpt.pre_x", {D, P}, nn::data::copy(prefill_emb));
        const auto mask_vec = build_gpt_causal_mask(P, cfg_.num_heads);
        ggml_tensor* mask_t = ctx.constant<float>("gpt.pre_m", {P, P, cfg_.num_heads}, nn::data::copy(mask_vec));

        for (size_t i = 0; i < blocks.size(); ++i) {
            x = blocks[i].forward_full(ctx, x, mask_t, scratch_->kv.get(), static_cast<int>(i), b);
        }
        ggml_tensor* last_x = ggml_cont(gctx, ggml_view_2d(gctx, x, D, 1, x->nb[1], static_cast<size_t>(P - 1) * x->nb[1]));
        ggml_tensor* h = final_norm.forward(ctx, ln_f.forward(ctx, last_x));
        ggml_tensor* out = mel_head.forward(ctx, h);
        ggml_cgraph* graph = ctx.build(out, 8192);

        nn::Executor ex(b, workspace, policy);
        ex.prepare(ctx, graph);
        ctx.materialize();
        ex.compute(ctx, graph);
        ex.synchronize();
        ggml_backend_tensor_get(out, logits.data(), 0, logits.size() * sizeof(float));
    }

    if (!params.dump_dir.empty()) {
        dump_f32_file(params.dump_dir, "gpt_emovec.bin", emovec_1280.data(), emovec_1280.size());
        dump_f32_file(params.dump_dir, "gpt_prefill_logits.bin", logits.data(), logits.size());
    }

    // 3. Autoregressive mel token generation using persistent CUDA Graph decode step
    std::vector<float> logits_work;
    std::vector<std::pair<float, int32_t>> sort_work;
    std::vector<float> step_emb(static_cast<size_t>(D));

    for (int step = 0; step < max_steps; ++step) {
        const int tok = sample_token(
            logits.data(), V_mel, res.mel_codes,
            params.temperature, params.top_p, params.top_k, params.repetition_penalty,
            rng, logits_work, sort_work);
        res.mel_codes.push_back(tok);
        if (tok == cfg_.stop_mel_token) {
            res.hit_eos = true;
            break;
        }
        if (step + 1 >= max_steps) break;

        const int kv_pos = P + step;
        if (kv_pos + 1 >= scratch_->max_cap) break;

        // Note GPT2InferenceModel uses attention_mask.shape[1] - mel_len = 2 + step for step 0 -> next step 1.
        const int mel_pe_idx = std::min<int>(2 + step, static_cast<int>(mel_pe_store_->rows - 1));
        mel_emb_store_->read_row_f32(tok, row_a.data());
        mel_pe_store_->read_row_f32(mel_pe_idx, row_b.data());
        for (int d = 0; d < D; ++d) {
            step_emb[static_cast<size_t>(d)] = row_a[static_cast<size_t>(d)] + row_b[static_cast<size_t>(d)];
        }
        scratch_->run_step(step_emb.data(), kv_pos, kv_pos + 1, logits.data());

        if (step == 0 && !params.dump_dir.empty()) {
            dump_f32_file(params.dump_dir, "gpt_step1_logits.bin", logits.data(), logits.size());
        }
    }
    return res;
}

} // namespace indextts
