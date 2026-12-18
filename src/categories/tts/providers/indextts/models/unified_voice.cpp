#include "shared/sampling.h"
#include "providers/indextts/models/unified_voice.h"

#include "gguf.h"
#include "io/fs.h"
#include "io/gguf.h"
#include "io/load.h"
#include "nn/functional/attention.h"
#include "ops/ops.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace indextts {
namespace {

class FilteredSource final : public io::Source {
public:
    FilteredSource(io::Source& inner, const std::unordered_set<size_t>& excluded)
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
    const io::TensorInfo& info(size_t index) const override {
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
    io::Source& inner_;
    std::vector<size_t> map_;
    std::unordered_map<std::string, size_t> by_name_;
};

void dump_f32_file(const std::string& dir, const std::string& name, const float* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(io::utf8_to_path(dir));
    std::ofstream f(io::utf8_to_path(dir) / name, std::ios::binary);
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
        tts::shared::apply_repetition_penalty(
            logits.data(), vocab, generated, repetition_penalty, /*deduplicate=*/false);
    }

    const int k = std::clamp(top_k, 1, vocab);
    if (k == 1) {
        return tts::shared::argmax_finite(logits.data(), vocab);
    }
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
    const int32_t picked = tts::shared::sample_categorical(probs.data(), keep, sum_w, rng);
    return work[static_cast<size_t>(picked)].second;
}

} // namespace

struct IndexUnifiedVoiceModel::DecodeScratch {
    ggml_backend_t backend = nullptr;
    int max_cap = 0;
    int dim = 1280;
    int vocab_mel = 8194;
    std::unique_ptr<nn::KVCache> kv;

    runtime::Graph graph;
    tensor::Tensor in_x;       // F32 [1, dim]
    tensor::Tensor ctrl;       // I32 [2]: pos_id, valid_len
    tensor::Tensor out_logits; // F32 [1, vocab_mel]

    ~DecodeScratch() {
        graph.reset();
        kv.reset();
    }

    bool init(IndexUnifiedVoiceModel& owner, ggml_backend_t b, int needed_cap) {
        backend = b;
        dim = owner.cfg_.model_dim;
        vocab_mel = owner.cfg_.vocab_mel;
        max_cap = std::min(owner.cfg_.max_text_tokens + owner.cfg_.max_mel_tokens + 64,
                           std::max(1024, needed_cap));

        nn::KVCacheConfig kv_cfg;
        kv_cfg.key_type = GGML_TYPE_Q8_0;
        kv_cfg.value_type = GGML_TYPE_Q8_0;
        kv = std::make_unique<nn::KVCache>();
        if (!kv->allocate(b, owner.cfg_.head_dim, max_cap, owner.cfg_.num_heads, owner.cfg_.num_layers, kv_cfg)) {
            return false;
        }

        const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(backend);
        tensor::Context ctx(b, policy);
        in_x = ctx.input<float>("uv.in_x", {1, dim});
        ctrl = ctx.input<int32_t>("uv.ctrl", {2});
        const tensor::Tensor pos_view = ctrl.slice(0, 0, 1);
        const tensor::Tensor len_view = ctrl.slice(0, 1, 2);

        tensor::Tensor h = in_x;
        for (size_t i = 0; i < owner.blocks.size(); ++i) {
            h = owner.blocks[i].forward_decode(
                ctx, h, *kv, static_cast<int>(i), pos_view, len_view);
        }
        h = owner.ln_f.forward(ctx, h);
        h = owner.final_norm.forward(ctx, h);
        out_logits = owner.mel_head.forward(ctx, h);

        runtime::Executor executor(b, nullptr, policy);
        graph = executor.build(ctx, out_logits, {.persistent = true});
        return graph.is_valid();
    }

    void run_step(const float* emb_f32, int pos_id, int valid_len, float* dst_logits) {
        const int32_t cvals[2] = {pos_id, valid_len};
        graph.set_input(in_x, emb_f32, static_cast<size_t>(dim));
        graph.set_input(ctrl, cvals, 2);
        graph.run();
        graph.read_output(out_logits, dst_logits, static_cast<size_t>(vocab_mel));
    }
};

tensor::Tensor EmoConformerAttn::forward(
    tensor::Context& context,
    const tensor::Tensor& x,
    const tensor::Tensor& pos_emb
) {
    ggml_context* ctx = context.native_handle();
    const int64_t T = x.size(0);
    const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(d_k));

    const tensor::Tensor q_h = q.forward(context, x).reshape({T, n_head, d_k});
    const tensor::Tensor k_h = k.forward(context, x).reshape({T, n_head, d_k});
    const tensor::Tensor v_h = v.forward(context, x).reshape({T, n_head, d_k});
    const tensor::Tensor p_h = pos.forward(context, pos_emb).reshape({T, n_head, d_k});

    ggml_tensor* pbu_f32 = (pbu.tensor()->type == GGML_TYPE_F32)
        ? pbu.tensor() : ggml_cast(ctx, pbu.tensor(), GGML_TYPE_F32);
    ggml_tensor* pbv_f32 = (pbv.tensor()->type == GGML_TYPE_F32)
        ? pbv.tensor() : ggml_cast(ctx, pbv.tensor(), GGML_TYPE_F32);
    const tensor::Tensor u_t = tensor::Tensor::from_ggml(
        context, ggml_reshape_3d(ctx, pbu_f32, d_k, n_head, 1), {1, n_head, d_k});
    const tensor::Tensor v_t = tensor::Tensor::from_ggml(
        context, ggml_reshape_3d(ctx, pbv_f32, d_k, n_head, 1), {1, n_head, d_k});

    ggml_tensor* q_u_raw = ggml_add(ctx, q_h.as_ggml_3d(), u_t.as_ggml_3d());
    ggml_tensor* q_v_raw = ggml_add(ctx, q_h.as_ggml_3d(), v_t.as_ggml_3d());
    ggml_tensor* q_u = tensor::Tensor::from_ggml(context, q_u_raw, {T, n_head, d_k})
                           .permute({1, 0, 2})
                           .contiguous()
                           .as_ggml_3d();
    ggml_tensor* q_v = tensor::Tensor::from_ggml(context, q_v_raw, {T, n_head, d_k})
                           .permute({1, 0, 2})
                           .contiguous()
                           .as_ggml_3d();
    ggml_tensor* K = k_h.permute({1, 0, 2}).contiguous().as_ggml_3d();
    ggml_tensor* P = p_h.permute({1, 0, 2}).contiguous().as_ggml_3d();
    ggml_tensor* V = v_h.permute({1, 0, 2}).contiguous().as_ggml_3d();

    ggml_tensor* ac = ggml_mul_mat(ctx, K, q_u); // [T(k), T(q), n_head]
    ggml_tensor* bd = ggml_mul_mat(ctx, P, q_v); // Note: upstream comments out rel_shift!
    ggml_tensor* scores = ggml_scale(ctx, ggml_add(ctx, ac, bd), inv_sqrt_dk);
    ggml_tensor* probs = ggml_soft_max(ctx, scores);

    ggml_tensor* V_t = ggml_cont(ctx, ggml_permute(ctx, V, 1, 0, 2, 3)); // [T, d_k, n_head]
    ggml_tensor* ctx_v = ggml_mul_mat(ctx, V_t, probs);                   // GGML [d_k, T, n_head] -> PyTorch [n_head, T, d_k]
    const tensor::Tensor merged = tensor::Tensor::from_ggml(context, ctx_v, {n_head, T, d_k})
                                      .permute({1, 0, 2})
                                      .contiguous()
                                      .reshape({T, static_cast<int64_t>(n_head) * d_k});
    return out.forward(context, merged);
}

tensor::Tensor EmoConformerConv::forward(tensor::Context& context, const tensor::Tensor& x) {
    const tensor::Tensor h_cl = pw1.forward(context, x.transpose(0, 1).contiguous()); // [2*D, T]
    const tensor::Tensor h_td = h_cl.transpose(0, 1).contiguous();                  // [T, 2*D]
    const tensor::Tensor a = h_td.slice(1, 0, dim).contiguous();
    const tensor::Tensor b = h_td.slice(1, dim, 2 * dim).contiguous();
    const tensor::Tensor glu = a * b.sigmoid();                                     // [T, D]
    const tensor::Tensor dw_cl = dw.forward(context, glu.transpose(0, 1).contiguous());
    const tensor::Tensor normed = ln.forward(context, dw_cl.transpose(0, 1).contiguous()).silu();
    return pw2.forward(context, normed.transpose(0, 1).contiguous()).transpose(0, 1).contiguous();
}

tensor::Tensor EmoConformerLayer::forward(
    tensor::Context& context,
    const tensor::Tensor& x_in,
    const tensor::Tensor& pos_emb
) {
    tensor::Tensor x = x_in + sa.forward(context, nm.forward(context, x_in), pos_emb);
    x = x + cm.forward(context, nc.forward(context, x));
    x = x + ff.forward(context, nf.forward(context, x));
    return no.forward(context, x);
}

tensor::Tensor EmoPerceiverLayer::forward(
    tensor::Context& context,
    const tensor::Tensor& latents_in,
    const tensor::Tensor& ctx_feat
) {
    const int64_t N_q = latents_in.size(0);
    // cross_attn_include_queries=True
    const tensor::Tensor full_ctx = tensor::Tensor::cat({latents_in, ctx_feat}, 0); // [1 + T', 1024]
    const int64_t N_k = full_ctx.size(0);
    const int dim_inner = heads * dim_head; // 256
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim_head));

    const tensor::Tensor Q = q.forward(context, latents_in).reshape({N_q, heads, dim_head}).permute({1, 0, 2}).contiguous();
    const tensor::Tensor kv_proj = kv.forward(context, full_ctx); // [N_k, 512]
    const tensor::Tensor K = kv_proj.slice(1, 0, dim_inner).contiguous().reshape({N_k, heads, dim_head}).permute({1, 0, 2}).contiguous();
    const tensor::Tensor V = kv_proj.slice(1, dim_inner, 2 * dim_inner).contiguous().reshape({N_k, heads, dim_head}).permute({1, 0, 2}).contiguous();

    const tensor::Tensor att = nn::functional::attention(context, Q, K, V, {}, nullptr, scale, -1)
                                   .permute({1, 0, 2})
                                   .contiguous()
                                   .reshape({N_q, dim_inner});
    const tensor::Tensor latents = latents_in + out.forward(context, att);

    // GEGLU FFN: perceiver.py::GEGLU splits [first=x, second=gate] -> F.gelu(gate) * x
    const tensor::Tensor ff_h = ff1.forward(context, latents);
    const int64_t half_ff = ff_h.size(1) / 2;
    const tensor::Tensor ff_x = ff_h.slice(1, 0, half_ff).contiguous();
    const tensor::Tensor ff_gate = ff_h.slice(1, half_ff, half_ff * 2).contiguous();
    nn::GELU gelu(false);
    const tensor::Tensor act = ff_x * gelu.forward(context, ff_gate);
    return latents + ff2.forward(context, act);
}

tensor::Tensor GPT2Block::forward_full(
    tensor::Context& context,
    const tensor::Tensor& x_in,
    const tensor::Tensor& mask,
    nn::KVCache* kv,
    int layer_idx
) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    const int64_t S = x_in.size(0);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const tensor::Tensor h = ln1.forward(context, x_in);
    const tensor::Tensor qkv = c_attn.forward(context, h); // [S, 3*dim]
    const tensor::Tensor Q = qkv.slice(1, 0, dim).contiguous().reshape({S, n_head, head_dim}).permute({1, 0, 2}).contiguous();
    const tensor::Tensor K = qkv.slice(1, dim, 2 * dim).contiguous().reshape({S, n_head, head_dim}).permute({1, 0, 2}).contiguous();
    const tensor::Tensor V = qkv.slice(1, 2 * dim, 3 * dim).contiguous().reshape({S, n_head, head_dim}).permute({1, 0, 2}).contiguous();

    tensor::Tensor att = kv
        ? kv->prefill_attention(context, layer_idx, Q, K, V, scale, mask)
        : nn::functional::attention(context, Q, K, V, mask, nullptr, scale, -1);
    att = att.permute({1, 0, 2}).contiguous().reshape({S, dim});
    const tensor::Tensor x = x_in + c_proj.forward(context, att);

    const tensor::Tensor h2 = ln2.forward(context, x);
    const tensor::Tensor m = fc.forward(context, h2).gelu();
    return x + fcp.forward(context, m);
}

tensor::Tensor GPT2Block::forward_decode(
    tensor::Context& context,
    const tensor::Tensor& x_in,
    nn::KVCache& kv,
    int layer_idx,
    const tensor::Tensor& pos_tensor,
    const tensor::Tensor& valid_len_tensor
) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const tensor::Tensor h = ln1.forward(context, x_in);
    const tensor::Tensor qkv = c_attn.forward(context, h); // [1, 3*dim]
    const tensor::Tensor Q = qkv.slice(1, 0, dim).contiguous().reshape({1, n_head, head_dim}).permute({1, 0, 2}).contiguous();
    const tensor::Tensor K = qkv.slice(1, dim, 2 * dim).contiguous().reshape({1, n_head, head_dim}).permute({1, 0, 2}).contiguous();
    const tensor::Tensor V = qkv.slice(1, 2 * dim, 3 * dim).contiguous().reshape({1, n_head, head_dim}).permute({1, 0, 2}).contiguous();

    tensor::Tensor att = kv.decode_attention(
        context, layer_idx, Q, K, V, pos_tensor, valid_len_tensor, scale, {});
    att = att.permute({1, 0, 2}).contiguous().reshape({1, dim});
    const tensor::Tensor x = x_in + c_proj.forward(context, att);

    const tensor::Tensor h2 = ln2.forward(context, x);
    const tensor::Tensor m = fc.forward(context, h2).gelu();
    return x + fcp.forward(context, m);
}

IndexUnifiedVoiceModel::IndexUnifiedVoiceModel(const UnifiedVoiceConfig& cfg)
    : ec_norm(cfg.norm_eps),
      ln_f(cfg.norm_eps),
      final_norm(cfg.norm_eps),
      cfg_(cfg) {
    ec_conv.stride_width = 2; ec_conv.stride_height = 2;
    ec_conv.padding_width = 0; ec_conv.padding_height = 0;
    ec_layers.reserve(static_cast<size_t>(std::max(0, cfg_.emo_conf_layers)));
    for (int i = 0; i < cfg_.emo_conf_layers; ++i) {
        ec_layers.emplace_back(cfg_.emo_conf_dim, cfg_.emo_conf_heads);
    }
    ep_layers.reserve(static_cast<size_t>(std::max(0, cfg_.emo_perc_layers)));
    for (int i = 0; i < cfg_.emo_perc_layers; ++i) {
        ep_layers.emplace_back(cfg_.emo_perc_heads, cfg_.emo_perc_head_dim);
    }
    blocks.reserve(static_cast<size_t>(std::max(0, cfg_.num_layers)));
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
        io::GGUFSource source(gguf_path);

        nn::HostEmbeddingTable t_espk;
        nn::HostEmbeddingTable t_evec;

        std::optional<size_t> i0, i1, i2, i3, i4, i5, i6;
        if (!txt_emb_store_.load(source, "txt_emb.weight", &i0) ||
            !lang_emb_store_.load(source, "lang_emb.weight", &i1) ||
            !mel_emb_store_.load(source, "mel_emb.weight", &i2) ||
            !txt_pe_store_.load(source, "txt_pe.weight", &i3) ||
            !mel_pe_store_.load(source, "mel_pe.weight", &i4) ||
            !t_espk.load(source, "emo_spk_mat", &i5) ||
            !t_evec.load(source, "emo_vec_mat", &i6)) {
            return false;
        }

        emo_spk_host_.resize(static_cast<size_t>(t_espk.rows()) * t_espk.dim());
        for (int64_t r = 0; r < t_espk.rows(); ++r) {
            t_espk.read_row_f32(r, emo_spk_host_.data() + static_cast<size_t>(r) * t_espk.dim());
        }
        emo_vec_host_.resize(static_cast<size_t>(t_evec.rows()) * t_evec.dim());
        for (int64_t r = 0; r < t_evec.rows(); ++r) {
            t_evec.read_row_f32(r, emo_vec_host_.data() + static_cast<size_t>(r) * t_evec.dim());
        }

        const std::unordered_set<size_t> excluded{*i0, *i1, *i2, *i3, *i4, *i5, *i6};
        FilteredSource filtered(source, excluded);
        const io::LoadResult loaded = io::load_into(*this, filtered, backend);
        if (!loaded) {
            std::cerr << "[IndexTTS GPT] load_into failed: " << loaded.error << std::endl;
            return false;
        }
        this->set_backend(backend);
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
    runtime::Workspace* workspace
) const {
    if (!loaded_ || !w2v_feat_1024 || n_frames < 3) return {};
    ggml_backend_t target = backend ? backend : backend_;

    runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    tensor::Context context(target, policy);
    tensor::Context::BackendGuard guard = context.use_backend(target);
    ggml_context* ctx = context.native_handle();

    // w2v_feat_1024: [n_frames, 1024] -> Conv2dSubsampling2 expects [B=1, C=1, H=n_frames, W=1024]
    const tensor::Tensor feat = context.constant<float>(
        "ev.w2v", {1, 1, n_frames, 1024},
        std::span<const float>(w2v_feat_1024, static_cast<size_t>(n_frames) * 1024));

    IndexUnifiedVoiceModel* self = const_cast<IndexUnifiedVoiceModel*>(this);
    const tensor::Tensor c = self->ec_conv.forward(context, feat).relu(); // [1, 512, tp, 511]
    const int64_t tp = c.size(2);
    // Squeeze B=1 -> [512, tp, 511] -> permute {1, 0, 2} -> [tp, 512, 511] -> [tp, 512*511]
    const tensor::Tensor flat = c.squeeze(0).permute({1, 0, 2}).contiguous().reshape({tp, c.size(1) * c.size(3)});
    tensor::Tensor x = self->ec_out.forward(context, flat) * std::sqrt(static_cast<float>(cfg_.emo_conf_dim)); // [tp, 512]

    ggml_tensor* pe_raw = self->ec_pe.tensor(); // GGML [512, 5000]
    const tensor::Tensor pe_all = context.wrap(pe_raw, {pe_raw->ne[1], cfg_.emo_conf_dim});
    const tensor::Tensor pos_emb = pe_all.slice(0, 0, tp).contiguous();

    for (size_t i = 0; i < self->ec_layers.size(); ++i) {
        x = self->ec_layers[i].forward(context, x, pos_emb);
    }
    x = self->ec_norm.forward(context, x); // [tp, 512]

    // PerceiverResampler
    const tensor::Tensor ctx_feat = self->ep_pc.forward(context, x); // [tp, 1024]
    ggml_tensor* ep_lat_raw = self->ep_lat.tensor();
    ggml_tensor* ep_lat_f32 = (ep_lat_raw->type == GGML_TYPE_F32)
        ? ep_lat_raw : ggml_cast(ctx, ep_lat_raw, GGML_TYPE_F32);
    tensor::Tensor latents = context.wrap(ep_lat_f32, {1, 1024});
    for (size_t i = 0; i < self->ep_layers.size(); ++i) {
        latents = self->ep_layers[i].forward(context, latents, ctx_feat);
    }
    // Perceiver RMSNorm: F.normalize(latents) * sqrt(1024) * gamma == ggml_rms_norm(1e-12f) * gamma
    ggml_tensor* norm_lat = ggml_mul(ctx, ggml_rms_norm(ctx, latents.as_ggml_2d(), 1e-12f), self->ep_gamma.tensor());
    latents = tensor::Tensor::from_ggml(context, norm_lat, {1, 1024});
    const tensor::Tensor emovec = self->emo_layer.forward(
        context, self->emovec_layer.forward(context, latents)).reshape({cfg_.model_dim});

    runtime::Executor executor(target, workspace, policy);
    runtime::Graph graph = executor.build(context, emovec);
    graph.run();
    return graph.read_output<float>(emovec);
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
    runtime::Workspace* workspace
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

    // 1. Compute cond0 = spk_emb_proj(style) + emovec on GPU/backend, then build prefill emb [P, D]
    std::vector<float> spk_proj_vec;
    {
        runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(b);
        policy.activation_type = GGML_TYPE_F32;
        tensor::Context ctx(b, policy);
        const tensor::Tensor st = ctx.constant<float>("spk.in", {1, 192}, std::span<const float>(style_192));
        const tensor::Tensor out = spk_proj.forward(ctx, st).reshape({D});
        runtime::Executor ex(b, workspace, policy);
        runtime::Graph graph = ex.build(ctx, out);
        graph.run();
        spk_proj_vec = graph.read_output<float>(out);
    }

    std::vector<float> prefill_emb(static_cast<size_t>(P) * D, 0.0f);
    for (int d = 0; d < D; ++d) {
        prefill_emb[static_cast<size_t>(d)] = spk_proj_vec[static_cast<size_t>(d)] + emovec_1280[static_cast<size_t>(d)];
    }
    // positions 1 and 2 remain zeros

    std::vector<float> l_vec(static_cast<size_t>(D));
    lang_emb_store_.read_row_f32(lang_id, l_vec.data());

    std::vector<float> row_a(static_cast<size_t>(D));
    std::vector<float> row_b(static_cast<size_t>(D));
    for (int i = 0; i < N_txt; ++i) {
        txt_emb_store_.read_row_f32(txt_ids[static_cast<size_t>(i)], row_a.data());
        txt_pe_store_.read_row_f32(i, row_b.data());
        float* dst = prefill_emb.data() + static_cast<size_t>(3 + i) * D;
        for (int d = 0; d < D; ++d) {
            dst[d] = row_a[static_cast<size_t>(d)] + row_b[static_cast<size_t>(d)] + l_vec[static_cast<size_t>(d)];
        }
    }

    // Start mel token (8192) + mel_pos[0]
    mel_emb_store_.read_row_f32(cfg_.start_mel_token, row_a.data());
    mel_pe_store_.read_row_f32(0, row_b.data());
    float* start_dst = prefill_emb.data() + static_cast<size_t>(P - 1) * D;
    for (int d = 0; d < D; ++d) {
        start_dst[d] = row_a[static_cast<size_t>(d)] + row_b[static_cast<size_t>(d)];
    }

    // 2. Prefill GPT-2
    std::vector<float> logits(static_cast<size_t>(V_mel), 0.0f);
    {
        const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(b);
        tensor::Context ctx(b, policy);

        tensor::Tensor x = ctx.constant<float>(
            "gpt.pre_x", {P, D}, std::span<const float>(prefill_emb));
        const std::vector<float> mask_vec = nn::functional::causal_mask(P, cfg_.num_heads);
        const tensor::Tensor mask_t = ctx.constant<float>(
            "gpt.pre_m", {cfg_.num_heads, P, P}, std::span<const float>(mask_vec));

        for (size_t i = 0; i < blocks.size(); ++i) {
            x = blocks[i].forward_full(ctx, x, mask_t, scratch_->kv.get(), static_cast<int>(i));
        }
        const tensor::Tensor last_x = x.slice(0, P - 1, P).contiguous();
        const tensor::Tensor h = final_norm.forward(ctx, ln_f.forward(ctx, last_x));
        const tensor::Tensor out = mel_head.forward(ctx, h);

        runtime::Executor ex(b, workspace, policy);
        runtime::Graph graph = ex.build(ctx, out);
        graph.run();
        graph.read_output(out, logits.data(), logits.size());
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
        const int mel_pe_idx = std::min<int>(2 + step, static_cast<int>(mel_pe_store_.rows() - 1));
        mel_emb_store_.read_row_f32(tok, row_a.data());
        mel_pe_store_.read_row_f32(mel_pe_idx, row_b.data());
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
