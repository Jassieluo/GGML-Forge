#include "providers/voxcpm2/models/voxcpm2_lm.h"

#include "gguf.h"
#include "io/fs.h"
#include "io/gguf.h"
#include "io/gguf_metadata.h"
#include "io/load.h"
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

namespace voxcpm2 {
namespace {

class FilteredSource final : public io::Source {
public:
    FilteredSource(io::Source& inner, size_t excluded_index)
        : inner_(inner), excluded_(excluded_index) {
        const size_t n = inner_.size();
        map_.reserve(n > 0 ? n - 1 : 0);
        for (size_t i = 0; i < n; ++i) {
            if (i == excluded_) continue;
            const size_t out_idx = map_.size();
            map_.push_back(i);
            by_name_.emplace(inner_.info(i).name, out_idx);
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
    size_t excluded_ = 0;
    std::vector<size_t> map_;
    std::unordered_map<std::string, size_t> by_name_;
};

void dump_f32(const std::string& dir, const std::string& name, const float* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(io::utf8_to_path(dir));
    std::ofstream f(io::utf8_to_path(dir) / name, std::ios::binary);
    if (f) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

bool load_f32_bin(const std::string& path, std::vector<float>& out, size_t expected) {
    std::ifstream f(io::utf8_to_path(path), std::ios::binary);
    if (!f) return false;
    out.resize(expected);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expected * sizeof(float)));
    return static_cast<size_t>(f.gcount()) == expected * sizeof(float);
}

std::vector<float> make_short_factors(const VoxCPM2LMConfig& cfg, int head_dim) {
    const int half = std::max(1, head_dim / 2);
    std::vector<float> f(static_cast<size_t>(half), 1.0f);
    if (static_cast<int>(cfg.rope_short_factor.size()) == half) {
        std::memcpy(f.data(), cfg.rope_short_factor.data(), static_cast<size_t>(half) * sizeof(float));
    }
    return f;
}

float compute_rope_attn_factor(const VoxCPM2LMConfig& cfg) {
    if (cfg.orig_max_position_embeddings <= 1 || cfg.max_position_embeddings <= cfg.orig_max_position_embeddings) {
        return 1.0f;
    }
    const double scale = static_cast<double>(cfg.max_position_embeddings) /
                         static_cast<double>(cfg.orig_max_position_embeddings);
    return static_cast<float>(std::sqrt(1.0 + std::log(scale) / std::log(static_cast<double>(cfg.orig_max_position_embeddings))));
}

void read_gguf_f32_array(const gguf_context* ctx, const char* key, std::vector<float>& out) {
    out.clear();
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_ARRAY) return;
    if (gguf_get_arr_type(ctx, idx) != GGUF_TYPE_FLOAT32) return;
    const size_t n = gguf_get_arr_n(ctx, idx);
    const void* data = gguf_get_arr_data(ctx, idx);
    out.resize(n);
    std::memcpy(out.data(), data, n * sizeof(float));
}

} // namespace

void VoxCPMLocEnc::configure(const VoxCPM2LMConfig& cfg) {
    hidden_dim = cfg.enc_hidden_dim;
    const float attn_factor = compute_rope_attn_factor(cfg);
    encoder.configure_backbone(
        cfg.enc_num_layers,
        cfg.enc_hidden_dim,
        cfg.enc_num_heads,
        cfg.num_kv_heads,
        cfg.enc_head_dim,
        cfg.rms_norm_eps,
        cfg.rope_theta,
        cfg.orig_max_position_embeddings,
        attn_factor,
        false,
        false,
        cfg.use_mup,
        cfg.scale_depth);
}

tensor::Tensor VoxCPMLocEnc::forward(
    const tensor::Tensor& audio_feats,
    const tensor::Tensor& pos_enc,
    const tensor::Tensor& freq_factors
) {
    tensor::Context& context = tensor::require_same_context(audio_feats, pos_enc, freq_factors);
    ggml_context* ctx = context.native_handle();
    const int64_t T = audio_feats.size(0);
    const tensor::Tensor x = in_proj.forward(audio_feats);         // [T, P, enc_hidden]
    ggml_tensor* sp = ggml_reshape_3d(ctx, special_token.tensor(), hidden_dim, 1, 1);
    ggml_tensor* sp_rep_raw = ggml_repeat_4d(ctx, sp, hidden_dim, 1, T, 1);
    const tensor::Tensor sp_rep = tensor::Tensor::from_ggml(context, sp_rep_raw, {T, 1, hidden_dim});
    const tensor::Tensor seq = tensor::Tensor::cat({sp_rep, x}, 1);  // [T, P + 1, enc_hidden]

    const tensor::Tensor out = encoder.forward_full(
        seq, pos_enc, freq_factors, {}, nullptr);
    return out.slice(1, 0, 1).contiguous().reshape({T, hidden_dim});
}

void VoxCPMLocDiTV2::configure(const VoxCPM2LMConfig& cfg) {
    hidden_dim = cfg.dit_hidden_dim;
    patch_size = cfg.patch_size;
    const float attn_factor = compute_rope_attn_factor(cfg);
    decoder.configure_backbone(
        cfg.dit_num_layers,
        cfg.dit_hidden_dim,
        cfg.dit_num_heads,
        cfg.num_kv_heads,
        cfg.dit_head_dim,
        cfg.rms_norm_eps,
        cfg.rope_theta,
        cfg.orig_max_position_embeddings,
        attn_factor,
        false,
        false,
        cfg.use_mup,
        cfg.scale_depth);
}

tensor::Tensor VoxCPMLocDiTV2::forward(
    const tensor::Tensor& x_in,
    const tensor::Tensor& mu_in,
    const tensor::Tensor& cond_in,
    const tensor::Tensor& t_sin,
    const tensor::Tensor& dt_sin,
    const tensor::Tensor& pos_seq,
    const tensor::Tensor& freq_factors
) {
    tensor::Context& context = tensor::require_same_context(
        x_in, mu_in, cond_in, t_sin, dt_sin, pos_seq, freq_factors);
    ggml_context* ctx = context.native_handle();
    const int64_t B = x_in.size(0);
    const int64_t mu_len = mu_in.size(1);
    const int64_t prefix = cond_in.size(1);

    const tensor::Tensor x_h = in_proj.forward(x_in);                // [B, P, H]
    const tensor::Tensor c_h = cond_proj.forward(cond_in);           // [B, prefix, H]
    const tensor::Tensor t_h = time_mlp.forward(t_sin) + delta_time_mlp.forward(dt_sin); // [H]
    ggml_tensor* t_tok_raw = ggml_repeat_4d(
        ctx, ggml_reshape_3d(ctx, t_h.as_ggml_1d(), hidden_dim, 1, 1), hidden_dim, 1, B, 1);
    const tensor::Tensor t_tok = tensor::Tensor::from_ggml(context, t_tok_raw, {B, 1, hidden_dim});

    const tensor::Tensor seq = tensor::Tensor::cat({mu_in, t_tok, c_h, x_h}, 1);
    const tensor::Tensor hidden = decoder.forward_full(
        seq, pos_seq, freq_factors, {}, nullptr);

    const int64_t x_start = mu_len + 1 + prefix;
    const tensor::Tensor h_out = hidden.slice(1, x_start, x_start + patch_size).contiguous();
    return out_proj.forward(h_out);
}

struct VoxCPM2LMModel::DecodeScratch {
    ggml_backend_t backend = nullptr;
    int kv_capacity = 0;
    int hidden = 2048;
    int dit_hidden = 1024;
    int patch_size = 4;
    int feat_dim = 64;
    int enc_pos_len = 5;
    int dit_seq_len = 11;

    std::unique_ptr<nn::KVCache> base_kv;
    std::unique_ptr<nn::KVCache> residual_kv;

    // Persistent graphs & input/output handles
    runtime::Graph dit_graph;
    runtime::Graph ar_graph;

    // DiT step buffers (x_in is single-batch and broadcast to B=2 inside dit_graph)
    tensor::Tensor dit_x_in;          // F32 [1, patch_size, feat_dim]
    tensor::Tensor dit_mu_in;         // F32 [2, 2, dit_hidden]
    tensor::Tensor dit_cond_in;       // F32 [2, patch_size, feat_dim]
    tensor::Tensor dit_t_sin;         // F32 [dit_hidden]
    tensor::Tensor dit_dt_sin;        // F32 [dit_hidden]
    tensor::Tensor dit_ode_cfg;       // F32 [4]: {dt, cfg, zstar_on, zstar_off}
    tensor::Tensor dit_x_next;        // F32 [1, patch_size, feat_dim]

    // AR step buffers (single-patch)
    tensor::Tensor ar_pred_feat;      // F32 [1, patch_size, feat_dim]
    tensor::Tensor ar_ctrl;           // I32 [2]: pos_id, valid_len
    tensor::Tensor ar_out;            // F32 [1, 2*dit_hidden + 2]

    ~DecodeScratch() {
        dit_graph.reset();
        ar_graph.reset();
        base_kv.reset();
        residual_kv.reset();
    }

    bool init(VoxCPM2LMModel& owner, ggml_backend_t b, int needed_cap) {
        backend = b;
        kv_capacity = std::min(owner.config.max_length, std::max(512, needed_cap));
        hidden = owner.config.hidden_size;
        dit_hidden = owner.config.dit_hidden_dim;
        patch_size = owner.config.patch_size;
        feat_dim = owner.config.feat_dim;
        enc_pos_len = patch_size + 1;
        dit_seq_len = 2 + 1 + patch_size + patch_size;

        nn::KVCacheConfig kv_cfg;
        kv_cfg.key_type = GGML_TYPE_Q8_0;
        kv_cfg.value_type = GGML_TYPE_Q8_0;
        base_kv = std::make_unique<nn::KVCache>();
        if (!base_kv->allocate(
                b, owner.config.head_dim, kv_capacity,
                owner.config.num_kv_heads, owner.config.num_layers, kv_cfg)) {
            return false;
        }
        residual_kv = std::make_unique<nn::KVCache>();
        if (!residual_kv->allocate(
                b, owner.config.head_dim, kv_capacity,
                owner.config.num_kv_heads, owner.config.residual_num_layers, kv_cfg)) {
            return false;
        }

        return build_dit_graph(owner) && build_ar_graph(owner);
    }

    bool build_dit_graph(VoxCPM2LMModel& owner) {
        const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(backend);
        tensor::Context ctx(backend, policy);

        const std::vector<float> ff_dit = make_short_factors(owner.config, owner.config.dit_head_dim);
        std::vector<int32_t> p_dit(static_cast<size_t>(dit_seq_len));
        std::iota(p_dit.begin(), p_dit.end(), 0);

        const tensor::Tensor freq_factors_dit = ctx.constant<float>(
            "dit.freq_factors", {std::max(1, owner.config.dit_head_dim / 2)},
            std::span<const float>(ff_dit));
        const tensor::Tensor pos_dit = ctx.constant<int32_t>(
            "dit.pos", {dit_seq_len}, std::span<const int32_t>(p_dit));

        dit_x_in = ctx.input<float>("dit.x_in", {1, patch_size, feat_dim});
        dit_mu_in = ctx.input<float>("dit.mu_in", {2, 2, dit_hidden});
        dit_cond_in = ctx.input<float>("dit.cond_in", {2, patch_size, feat_dim});
        dit_t_sin = ctx.input<float>("dit.t_sin", {dit_hidden});
        dit_dt_sin = ctx.input<float>("dit.dt_sin", {dit_hidden});
        dit_ode_cfg = ctx.input<float>("dit.ode_cfg", {4});

        ggml_context* gctx = ctx.native_handle();
        ggml_tensor* x_in_b2_raw = ggml_repeat(gctx, dit_x_in.as_ggml_3d(), dit_cond_in.as_ggml_3d());
        const tensor::Tensor x_in_b2 = tensor::Tensor::from_ggml(
            ctx, x_in_b2_raw, {2, patch_size, feat_dim});

        const tensor::Tensor dit_out = owner.feat_decoder.forward(
            x_in_b2, dit_mu_in, dit_cond_in, dit_t_sin, dit_dt_sin,
            pos_dit, freq_factors_dit);
        const tensor::Tensor dit_out_f32 = (dit_out.dtype() == GGML_TYPE_F32)
            ? dit_out
            : dit_out.cast(GGML_TYPE_F32);

        const int64_t patch_elems = static_cast<int64_t>(feat_dim) * patch_size;
        const tensor::Tensor v_pos = dit_out_f32.slice(0, 0, 1).contiguous().reshape({patch_elems});
        const tensor::Tensor v_neg = dit_out_f32.slice(0, 1, 2).contiguous().reshape({patch_elems});

        const tensor::Tensor dt_t = dit_ode_cfg.slice(0, 0, 1);
        const tensor::Tensor cfg_t = dit_ode_cfg.slice(0, 1, 2);
        const tensor::Tensor zstar_on = dit_ode_cfg.slice(0, 2, 3);
        const tensor::Tensor zstar_off = dit_ode_cfg.slice(0, 3, 4);

        ggml_tensor* v_pos_raw = v_pos.as_ggml_1d();
        ggml_tensor* v_neg_raw = v_neg.as_ggml_1d();
        ggml_tensor* dot_pn = ggml_sum(gctx, ggml_mul(gctx, v_pos_raw, v_neg_raw));
        ggml_tensor* norm_nn = ggml_sum(gctx, ggml_mul(gctx, v_neg_raw, v_neg_raw));
        const tensor::Tensor norm_nn_eps = tensor::Tensor::from_ggml(ctx, norm_nn, {1}) + 1e-8f;
        ggml_tensor* st_raw = ggml_div(gctx, dot_pn, norm_nn_eps.as_ggml_1d());
        ggml_tensor* st_star = ggml_add(
            gctx,
            ggml_mul(gctx, st_raw, zstar_on.as_ggml_1d()),
            zstar_off.as_ggml_1d());
        ggml_tensor* vn_scaled = ggml_mul(gctx, v_neg_raw, ggml_repeat(gctx, st_star, v_neg_raw));
        ggml_tensor* dphi = ggml_add(
            gctx, vn_scaled,
            ggml_mul(gctx, ggml_sub(gctx, v_pos_raw, vn_scaled), ggml_repeat(gctx, cfg_t.as_ggml_1d(), v_pos_raw)));

        ggml_tensor* x_flat = ggml_reshape_1d(gctx, dit_x_in.as_ggml_3d(), patch_elems);
        ggml_tensor* x_next_flat = ggml_sub(gctx, x_flat, ggml_mul(gctx, dphi, ggml_repeat(gctx, dt_t.as_ggml_1d(), dphi)));
        dit_x_next = tensor::Tensor::from_ggml(ctx, x_next_flat, {patch_elems})
                         .reshape({1, patch_size, feat_dim});

        runtime::Executor executor(backend, nullptr, policy);
        dit_graph = executor.build(ctx, dit_x_next, {.persistent = true});
        return dit_graph.is_valid();
    }

    bool build_ar_graph(VoxCPM2LMModel& owner) {
        const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(backend);
        tensor::Context ctx(backend, policy);

        const std::vector<float> ff_lm = make_short_factors(owner.config, owner.config.head_dim);
        const std::vector<float> ff_enc = make_short_factors(owner.config, owner.config.enc_head_dim);
        std::vector<int32_t> p_enc(static_cast<size_t>(enc_pos_len));
        std::iota(p_enc.begin(), p_enc.end(), 0);

        const tensor::Tensor freq_factors_lm = ctx.constant<float>(
            "ar.freq_lm", {std::max(1, owner.config.head_dim / 2)},
            std::span<const float>(ff_lm));
        const tensor::Tensor freq_factors_enc = ctx.constant<float>(
            "ar.freq_enc", {std::max(1, owner.config.enc_head_dim / 2)},
            std::span<const float>(ff_enc));
        const tensor::Tensor pos_enc = ctx.constant<int32_t>(
            "ar.pos_enc", {enc_pos_len}, std::span<const int32_t>(p_enc));

        ar_pred_feat = ctx.input<float>("ar.pred_feat", {1, patch_size, feat_dim});
        ar_ctrl = ctx.input<int32_t>("ar.ctrl", {2});

        const tensor::Tensor pos_view = ar_ctrl.slice(0, 0, 1);
        const tensor::Tensor len_view = ar_ctrl.slice(0, 1, 2);

        const tensor::Tensor enc_h = owner.feat_encoder.forward(
            ar_pred_feat, pos_enc, freq_factors_enc);                   // [1, enc_hidden]
        const tensor::Tensor curr_emb = owner.enc_to_lm_proj.forward(enc_h); // [1, hidden]

        tensor::Tensor lm_h = owner.base_lm.forward_decode(
            curr_emb, *base_kv, pos_view, len_view, freq_factors_lm);
        lm_h = owner.fsq_layer.forward(lm_h);                             // [1, hidden]

        const tensor::Tensor res_cat = tensor::Tensor::cat({lm_h, curr_emb}, 1); // [1, 2*hidden]
        const tensor::Tensor res_in = owner.fusion_concat_proj.forward(res_cat); // [1, hidden]
        const tensor::Tensor res_h = owner.residual_lm.forward_decode(
            res_in, *residual_kv, pos_view, len_view, tensor::Tensor{});

        const tensor::Tensor dit_h1 = owner.lm_to_dit_proj.forward(lm_h);  // [1, dit_hidden]
        const tensor::Tensor dit_h2 = owner.res_to_dit_proj.forward(res_h); // [1, dit_hidden]
        const tensor::Tensor stop_logits = owner.stop_head.forward(
            owner.stop_proj.forward(lm_h).silu());                         // [1, 2]

        ar_out = tensor::Tensor::cat({dit_h1, dit_h2, stop_logits}, 1);   // [1, 2*dit_hidden + 2]

        runtime::Executor executor(backend, nullptr, policy);
        ar_graph = executor.build(ctx, ar_out, {.persistent = true});
        return ar_graph.is_valid();
    }
};

VoxCPM2LMModel::VoxCPM2LMModel() {
    configure(config);
}

VoxCPM2LMModel::VoxCPM2LMModel(const VoxCPM2LMConfig& cfg) {
    configure(cfg);
}

VoxCPM2LMModel::~VoxCPM2LMModel() = default;

void VoxCPM2LMModel::configure(const VoxCPM2LMConfig& cfg) {
    config = cfg;
    const float attn_factor = compute_rope_attn_factor(cfg);

    base_lm.configure_backbone(
        cfg.num_layers, cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
        cfg.rms_norm_eps, cfg.rope_theta, cfg.orig_max_position_embeddings, attn_factor,
        false, true, cfg.use_mup, cfg.scale_depth);

    residual_lm.configure_backbone(
        cfg.residual_num_layers, cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
        cfg.rms_norm_eps, cfg.rope_theta, cfg.orig_max_position_embeddings, attn_factor,
        cfg.residual_no_rope, false, cfg.use_mup, cfg.scale_depth);

    feat_encoder.configure(cfg);
    feat_decoder.configure(cfg);
    fsq_layer.scale = cfg.fsq_scale;
}

bool VoxCPM2LMModel::load(const std::string& path, ggml_backend_t target_backend) {
    if (!target_backend) return false;
    scratch_.reset();
    host_text_emb_.clear();

    try {
        std::unique_ptr<io::GGUFSource> source;
        try {
            source = std::make_unique<io::GGUFSource>(path);
        } catch (const std::exception& error) {
            std::cerr << "[VoxCPM2 LM] " << error.what() << std::endl;
            return false;
        }

        const gguf_context* gctx = source->metadata_context();
        if (gctx) {
            VoxCPM2LMConfig cfg = config;
            io::read_u32(gctx, "voxcpm2.lm.hidden_size", cfg.hidden_size);
            io::read_u32(gctx, "voxcpm2.lm.intermediate_size", cfg.intermediate_size);
            io::read_u32(gctx, "voxcpm2.lm.num_hidden_layers", cfg.num_layers);
            io::read_u32(gctx, "voxcpm2.lm.num_attention_heads", cfg.num_heads);
            io::read_u32(gctx, "voxcpm2.lm.num_key_value_heads", cfg.num_kv_heads);
            io::read_u32(gctx, "voxcpm2.lm.head_dim", cfg.head_dim);
            io::read_u32(gctx, "voxcpm2.lm.vocab_size", cfg.vocab_size);
            io::read_u32(gctx, "voxcpm2.lm.max_position_embeddings", cfg.max_position_embeddings);
            io::read_u32(gctx, "voxcpm2.lm.orig_max_position_embeddings", cfg.orig_max_position_embeddings);
            io::read_f32(gctx, "voxcpm2.lm.rms_norm_eps", cfg.rms_norm_eps);
            io::read_f32(gctx, "voxcpm2.lm.rope_theta", cfg.rope_theta);
            read_gguf_f32_array(gctx, "voxcpm2.lm.rope_short_factor", cfg.rope_short_factor);
            io::read_bool(gctx, "voxcpm2.lm.use_mup", cfg.use_mup);
            io::read_f32(gctx, "voxcpm2.lm.scale_emb", cfg.scale_emb);
            io::read_f32(gctx, "voxcpm2.lm.scale_depth", cfg.scale_depth);

            io::read_u32(gctx, "voxcpm2.residual_lm_num_layers", cfg.residual_num_layers);
            io::read_bool(gctx, "voxcpm2.residual_lm_no_rope", cfg.residual_no_rope);

            io::read_u32(gctx, "voxcpm2.patch_size", cfg.patch_size);
            io::read_u32(gctx, "voxcpm2.feat_dim", cfg.feat_dim);
            io::read_u32(gctx, "voxcpm2.fsq_latent_dim", cfg.fsq_latent_dim);
            io::read_f32(gctx, "voxcpm2.fsq_scale", cfg.fsq_scale);
            io::read_u32(gctx, "voxcpm2.max_length", cfg.max_length);

            io::read_u32(gctx, "voxcpm2.enc.hidden_dim", cfg.enc_hidden_dim);
            io::read_u32(gctx, "voxcpm2.enc.ffn_dim", cfg.enc_ffn_dim);
            io::read_u32(gctx, "voxcpm2.enc.num_heads", cfg.enc_num_heads);
            io::read_u32(gctx, "voxcpm2.enc.num_layers", cfg.enc_num_layers);
            io::read_u32(gctx, "voxcpm2.enc.head_dim", cfg.enc_head_dim);

            io::read_u32(gctx, "voxcpm2.dit.hidden_dim", cfg.dit_hidden_dim);
            io::read_u32(gctx, "voxcpm2.dit.ffn_dim", cfg.dit_ffn_dim);
            io::read_u32(gctx, "voxcpm2.dit.num_heads", cfg.dit_num_heads);
            io::read_u32(gctx, "voxcpm2.dit.num_layers", cfg.dit_num_layers);
            io::read_u32(gctx, "voxcpm2.dit.head_dim", cfg.dit_head_dim);
            io::read_bool(gctx, "voxcpm2.dit.mean_mode", cfg.dit_mean_mode);
            io::read_f32(gctx, "voxcpm2.cfm.sigma_min", cfg.cfm_sigma_min);
            io::read_f32(gctx, "voxcpm2.cfm.inference_cfg_rate", cfg.cfm_inference_cfg_rate);

            configure(cfg);
        }

        static constexpr const char* kTextEmbName = "base_lm.embed_tokens.weight";
        std::optional<size_t> text_emb_idx;
        if (!host_text_emb_.load(*source, kTextEmbName, &text_emb_idx) ||
            host_text_emb_.dim() != config.hidden_size || !text_emb_idx.has_value()) {
            std::cerr << "[VoxCPM2 LM] missing or invalid text embedding table: " << kTextEmbName << std::endl;
            host_text_emb_.clear();
            return false;
        }

        FilteredSource filtered(*source, *text_emb_idx);
        const io::LoadResult loaded = io::load_into(*this, filtered, target_backend);
        if (!loaded) {
            std::cerr << "[VoxCPM2 LM] failed to load model parameters: " << loaded.error << std::endl;
            host_text_emb_.clear();
            return false;
        }
        this->set_backend(target_backend);
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[VoxCPM2 LM] exception: " << e.what() << std::endl;
        host_text_emb_.clear();
        return false;
    }
}

bool VoxCPM2LMModel::lookup_text_embeddings_f32(
    const std::vector<int32_t>& ids, std::vector<float>& out
) const {
    return host_text_emb_.lookup_f32(ids.data(), ids.size(), out);
}

void VoxCPM2LMModel::compute_sinusoidal_pos_emb(
    float value, int dim, float scale, std::vector<float>& out
) {
    const int half = dim / 2;
    out.resize(static_cast<size_t>(dim));
    const double log_10k_div = std::log(10000.0) / static_cast<double>(half - 1);
    for (int i = 0; i < half; ++i) {
        const double inv_f = std::exp(static_cast<double>(i) * (-log_10k_div));
        const double angle = static_cast<double>(scale) * static_cast<double>(value) * inv_f;
        out[static_cast<size_t>(i)] = static_cast<float>(std::sin(angle));
        out[static_cast<size_t>(half + i)] = static_cast<float>(std::cos(angle));
    }
}

std::vector<float> VoxCPM2LMModel::build_t_span(int n_timesteps, float sway_sampling_coef) {
    constexpr double kHalfPi = 1.57079632679489661923;
    const int N = std::max(1, n_timesteps);
    std::vector<float> t_span(static_cast<size_t>(N + 1));
    for (int i = 0; i <= N; ++i) {
        const double u = 1.0 - static_cast<double>(i) / static_cast<double>(N);
        const double s = u + static_cast<double>(sway_sampling_coef) * (std::cos(kHalfPi * u) - 1.0 + u);
        t_span[static_cast<size_t>(i)] = static_cast<float>(s);
    }
    return t_span;
}

VoxCPM2GenerateResult VoxCPM2LMModel::generate(
    const VoxCPM2Prompt& prompt,
    const VoxCPM2GenerationParams& params,
    ggml_backend_t target_backend,
    std::mt19937_64& rng,
    runtime::Workspace* workspace,
    const std::function<void(const float*, int, int)>& on_patch
) {
    VoxCPM2GenerateResult res;
    ggml_backend_t b = target_backend ? target_backend : backend();
    if (!b || prompt.seq_len <= 0) return res;

    try {
    const int T = prompt.seq_len;
    const int P = config.patch_size;
    const int D = config.feat_dim;
    const int H = config.hidden_size;
    const int DH = config.dit_hidden_dim;
    const int patch_elems = P * D;
    const int max_steps = std::max(1, params.max_len);
    const int needed_cap = std::min(config.max_length, T + max_steps + 16);

    if (!scratch_ || scratch_->backend != b || scratch_->kv_capacity < needed_cap) {
        scratch_ = std::make_unique<DecodeScratch>();
        if (!scratch_->init(*this, b, needed_cap)) {
            scratch_.reset();
            return res;
        }
    }

    // 1. Continuation context patches (matches voxcpm2.py lines 1054-1063)
    const bool has_continuation_audio = !prompt.audio_mask.empty() && prompt.audio_mask.back() > 0.5f;
    std::vector<float> pred_latents;
    if (has_continuation_audio) {
        std::vector<int> audio_indices;
        audio_indices.reserve(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) {
            if (prompt.audio_mask[static_cast<size_t>(t)] > 0.5f) {
                audio_indices.push_back(t);
            }
        }
        const int max_ctx = std::max(0, params.streaming_prefix_len - 1);
        const int ctx_len = std::min(max_ctx, static_cast<int>(audio_indices.size()));
        res.context_patches = ctx_len;
        const size_t start_idx = audio_indices.size() - static_cast<size_t>(ctx_len);
        for (size_t j = start_idx; j < audio_indices.size(); ++j) {
            const int idx = audio_indices[j];
            const float* src_patch = prompt.audio_feats.data() + static_cast<size_t>(idx) * patch_elems;
            pred_latents.insert(pred_latents.end(), src_patch, src_patch + patch_elems);
        }
    }

    // Initial prefix_feat_cond = feat[:, -1, ...] ([P, D])
    std::vector<float> prefix_feat_cond(static_cast<size_t>(patch_elems), 0.0f);
    if (prompt.audio_feats.size() >= static_cast<size_t>(T) * patch_elems) {
        const float* last_patch = prompt.audio_feats.data() + static_cast<size_t>(T - 1) * patch_elems;
        std::memcpy(prefix_feat_cond.data(), last_patch, static_cast<size_t>(patch_elems) * sizeof(float));
    }

    // 2. Host RAM lookup for text embeddings
    std::vector<float> text_emb_host;
    if (!lookup_text_embeddings_f32(prompt.text_tokens, text_emb_host)) {
        return res;
    }
    const float scale_emb = config.use_mup ? config.scale_emb : 1.0f;
    if (scale_emb != 1.0f) {
        for (float& v : text_emb_host) v *= scale_emb;
    }
    for (int t = 0; t < T; ++t) {
        const float m = prompt.text_mask[static_cast<size_t>(t)];
        if (m != 1.0f) {
            float* row = text_emb_host.data() + static_cast<size_t>(t) * H;
            for (int d = 0; d < H; ++d) row[d] *= m;
        }
    }

    // 3. Prefill graph -> fills base_kv + residual_kv, outputs initial dit_h1, dit_h2, stop_logits
    std::vector<float> init_out(static_cast<size_t>(2 * DH + 2));
    {
        const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(b);
        tensor::Context ctx(b, policy);
        ggml_context* gctx = ctx.native_handle();

        const tensor::Tensor t_emb_t = ctx.constant<float>(
            "prefill.text_emb", {T, H}, std::span<const float>(text_emb_host));
        const tensor::Tensor a_feat_t = ctx.constant<float>(
            "prefill.audio_feats", {T, P, D},
            std::span<const float>(prompt.audio_feats.data(), static_cast<size_t>(T) * patch_elems));
        const tensor::Tensor t_mask_1d = ctx.constant<float>(
            "prefill.text_mask", {T, 1}, std::span<const float>(prompt.text_mask));
        const tensor::Tensor a_mask_1d = ctx.constant<float>(
            "prefill.audio_mask", {T, 1}, std::span<const float>(prompt.audio_mask));

        const std::vector<float> ff_lm = make_short_factors(config, config.head_dim);
        const std::vector<float> ff_enc = make_short_factors(config, config.enc_head_dim);
        std::vector<int32_t> p_enc(static_cast<size_t>(scratch_->enc_pos_len));
        std::iota(p_enc.begin(), p_enc.end(), 0);

        const tensor::Tensor freq_lm_t = ctx.constant<float>(
            "prefill.freq_lm", {std::max(1, config.head_dim / 2)}, std::span<const float>(ff_lm));
        const tensor::Tensor freq_enc_t = ctx.constant<float>(
            "prefill.freq_enc", {std::max(1, config.enc_head_dim / 2)}, std::span<const float>(ff_enc));
        const tensor::Tensor pos_enc_t = ctx.constant<int32_t>(
            "prefill.pos_enc", {scratch_->enc_pos_len}, std::span<const int32_t>(p_enc));

        const tensor::Tensor t_mask_2d = tensor::Tensor::from_ggml(
            ctx, ggml_repeat_4d(gctx, t_mask_1d.as_ggml_2d(), H, T, 1, 1), {T, H});
        const tensor::Tensor a_mask_2d = tensor::Tensor::from_ggml(
            ctx, ggml_repeat_4d(gctx, a_mask_1d.as_ggml_2d(), H, T, 1, 1), {T, H});

        const tensor::Tensor f_enc = feat_encoder.forward(a_feat_t, pos_enc_t, freq_enc_t); // [T, enc_hidden]
        const tensor::Tensor f_emb = enc_to_lm_proj.forward(f_enc);                         // [T, H]
        const tensor::Tensor f_masked = f_emb * a_mask_2d;
        const tensor::Tensor combined = t_emb_t + f_masked;                                       // [T, H]

        std::vector<int32_t> pos_vals(static_cast<size_t>(T));
        std::iota(pos_vals.begin(), pos_vals.end(), 0);
        const tensor::Tensor pos_t = ctx.constant<int32_t>(
            "prefill.pos", {T}, std::span<const int32_t>(pos_vals));
        const std::vector<float> mask_vec = nn::functional::causal_mask(T, config.num_heads);
        const tensor::Tensor mask_t = ctx.constant<float>(
            "prefill.mask", {config.num_heads, T, T}, std::span<const float>(mask_vec));

        const tensor::Tensor enc_out = base_lm.forward_full(
            combined, pos_t, freq_lm_t, mask_t, scratch_->base_kv.get());
        const tensor::Tensor enc_fsq = fsq_layer.forward(enc_out);
        const tensor::Tensor enc_blended = enc_fsq * a_mask_2d + enc_out * t_mask_2d;

        const tensor::Tensor res_in = fusion_concat_proj.forward(
            tensor::Tensor::cat({enc_blended, f_masked}, 1));
        const tensor::Tensor res_out = residual_lm.forward_full(
            res_in, {}, {}, mask_t, scratch_->residual_kv.get());

        const tensor::Tensor lm_h_last = enc_blended.slice(0, T - 1, T).contiguous();
        const tensor::Tensor res_h_last = res_out.slice(0, T - 1, T).contiguous();

        const tensor::Tensor dit_h1 = lm_to_dit_proj.forward(lm_h_last);
        const tensor::Tensor dit_h2 = res_to_dit_proj.forward(res_h_last);
        const tensor::Tensor stop_logits = stop_head.forward(
            stop_proj.forward(lm_h_last).silu());

        const tensor::Tensor packed = tensor::Tensor::cat({dit_h1, dit_h2, stop_logits}, 1);
        runtime::Executor executor(b, workspace, policy);
        runtime::Graph graph = executor.build(ctx, packed);
        graph.run();
        graph.read_output(packed, init_out.data(), init_out.size());
    }

    if (!params.dump_dir.empty()) {
        dump_f32(params.dump_dir, "prefill_dit_h1.bin", init_out.data(), static_cast<size_t>(DH));
        dump_f32(params.dump_dir, "prefill_dit_h2.bin", init_out.data() + DH, static_cast<size_t>(DH));
        dump_f32(params.dump_dir, "prefill_stop_logits.bin", init_out.data() + 2 * DH, 2);
    }

    // Current step DiT condition & stop logits
    std::vector<float> step_state = init_out;
    const std::vector<float> t_span = build_t_span(params.inference_timesteps, params.sway_sampling_coef);
    const int n_t = static_cast<int>(t_span.size());
    const int zero_init_steps = std::max(1, static_cast<int>(static_cast<double>(n_t) * 0.04));

    // Precompute Euler schedule & sinusoidal timestep embeddings once per utterance.
    struct ActiveEulerStep {
        std::array<float, 4> ode_cfg{};
        std::vector<float> t_sin;
        std::vector<float> dt_sin;
    };
    std::vector<float> dt_sin_zero;
    compute_sinusoidal_pos_emb(0.0f, DH, 1000.0f, dt_sin_zero);

    std::vector<ActiveEulerStep> active_euler_steps;
    active_euler_steps.reserve(static_cast<size_t>(std::max(0, n_t - 1)));
    {
        float t_cur = t_span[0];
        float dt_cur = t_span[0] - t_span[1];
        for (int euler_step = 1; euler_step < n_t; ++euler_step) {
            if (!params.use_cfg_zero_star || euler_step > zero_init_steps) {
                ActiveEulerStep st;
                st.ode_cfg = {
                    dt_cur,
                    params.cfg_value,
                    params.use_cfg_zero_star ? 1.0f : 0.0f,
                    params.use_cfg_zero_star ? 0.0f : 1.0f,
                };
                compute_sinusoidal_pos_emb(t_cur, DH, 1000.0f, st.t_sin);
                if (config.dit_mean_mode) {
                    compute_sinusoidal_pos_emb(dt_cur, DH, 1000.0f, st.dt_sin);
                } else {
                    st.dt_sin = dt_sin_zero;
                }
                active_euler_steps.push_back(std::move(st));
            }
            t_cur -= dt_cur;
            if (euler_step < n_t - 1) {
                dt_cur = t_cur - t_span[static_cast<size_t>(euler_step + 1)];
            }
        }
    }

    std::vector<float> mu_buf(static_cast<size_t>(4 * DH), 0.0f);
    std::vector<float> cond_buf(static_cast<size_t>(2 * patch_elems), 0.0f);
    std::vector<float> x_cur(static_cast<size_t>(patch_elems), 0.0f);
    std::normal_distribution<float> std_norm(0.0f, 1.0f);

    for (int step_idx = 0; step_idx < max_steps; ++step_idx) {
        if (T + step_idx >= scratch_->kv_capacity) {
            break;
        }

        // Upload mu_in ([2*DH] in pos slot 0, zeros in neg slot 1) and cond_in (pos & neg equal)
        std::fill(mu_buf.begin(), mu_buf.end(), 0.0f);
        std::memcpy(mu_buf.data(), step_state.data(), static_cast<size_t>(2 * DH) * sizeof(float));
        std::memcpy(cond_buf.data(), prefix_feat_cond.data(), static_cast<size_t>(patch_elems) * sizeof(float));
        std::memcpy(cond_buf.data() + patch_elems, prefix_feat_cond.data(), static_cast<size_t>(patch_elems) * sizeof(float));

        scratch_->dit_graph.set_input(scratch_->dit_mu_in, mu_buf.data(), mu_buf.size());
        scratch_->dit_graph.set_input(scratch_->dit_cond_in, cond_buf.data(), cond_buf.size());

        // Sample initial noise z ~ N(0, I) * temperature (with optional z0.bin override on step 0)
        bool loaded_z0 = false;
        if (step_idx == 0 && !params.dump_dir.empty()) {
            const std::string z0_path = io::path_to_utf8(io::utf8_to_path(params.dump_dir) / "z0.bin");
            loaded_z0 = load_f32_bin(z0_path, x_cur, static_cast<size_t>(patch_elems));
        }
        if (!loaded_z0) {
            for (int k = 0; k < patch_elems; ++k) {
                x_cur[static_cast<size_t>(k)] = std_norm(rng) * params.temperature;
            }
        }

        // Solve Euler ODE on GPU (zero intermediate D2H transfers)
        if (!active_euler_steps.empty()) {
            scratch_->dit_graph.set_input(scratch_->dit_x_in, x_cur.data(), x_cur.size());
            const size_t n_act = active_euler_steps.size();
            for (size_t si = 0; si < n_act; ++si) {
                const ActiveEulerStep& st = active_euler_steps[si];
                scratch_->dit_graph.set_input(scratch_->dit_t_sin, st.t_sin.data(), st.t_sin.size());
                scratch_->dit_graph.set_input(scratch_->dit_dt_sin, st.dt_sin.data(), st.dt_sin.size());
                scratch_->dit_graph.set_input(scratch_->dit_ode_cfg, st.ode_cfg.data(), st.ode_cfg.size());
                scratch_->dit_graph.run();
                if (si + 1 < n_act) {
                    ggml_backend_tensor_copy(scratch_->dit_x_next.raw(), scratch_->dit_x_in.raw());
                }
            }
            scratch_->dit_graph.read_output(scratch_->dit_x_next, x_cur.data(), x_cur.size());
        }

        if (step_idx == 0 && !params.dump_dir.empty()) {
            dump_f32(params.dump_dir, "step0_pred_feat.bin", x_cur.data(), static_cast<size_t>(patch_elems));
        }

        pred_latents.insert(pred_latents.end(), x_cur.begin(), x_cur.end());
        prefix_feat_cond = x_cur;
        res.generated_patches = step_idx + 1;

        if (on_patch) {
            on_patch(x_cur.data(), step_idx, res.context_patches);
        }

        const bool stop_flag = step_state[static_cast<size_t>(2 * DH + 1)] > step_state[static_cast<size_t>(2 * DH)];
        if (step_idx > params.min_len && stop_flag) {
            break;
        }
        if (step_idx + 1 >= max_steps) {
            break;
        }

        // Advance AR LMs for the next patch step
        const int32_t pos_id = T + step_idx;
        const int32_t valid_len = pos_id + 1;
        const int32_t ctrl[2] = {pos_id, valid_len};
        scratch_->ar_graph.set_input(scratch_->ar_pred_feat, x_cur.data(), static_cast<size_t>(patch_elems));
        scratch_->ar_graph.set_input(scratch_->ar_ctrl, ctrl, 2);
        scratch_->ar_graph.run();
        scratch_->ar_graph.read_output(scratch_->ar_out, step_state.data(), step_state.size());
    }

    res.out_frames = static_cast<int>(pred_latents.size()) / D;
    res.latents = std::move(pred_latents);
    return res;
    } catch (const std::exception& e) {
        std::cerr << "[VoxCPM2 LM] exception: " << e.what() << std::endl;
        return VoxCPM2GenerateResult{};
    }
}

} // namespace voxcpm2
