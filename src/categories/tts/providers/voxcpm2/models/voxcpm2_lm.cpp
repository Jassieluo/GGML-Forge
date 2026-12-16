#include "providers/voxcpm2/models/voxcpm2_lm.h"

#include "ggml-alloc.h"
#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"
#include "ops/ops.h"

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

namespace voxcpm2 {
namespace {

class FilteredSource final : public nn::io::Source {
public:
    FilteredSource(nn::io::Source& inner, size_t excluded_index)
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
    size_t excluded_ = 0;
    std::vector<size_t> map_;
    std::unordered_map<std::string, size_t> by_name_;
};

bool read_gguf_u32(const gguf_context* ctx, const char* key, int& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_UINT32) {
        out = static_cast<int>(gguf_get_val_u32(ctx, idx));
        return true;
    }
    if (t == GGUF_TYPE_INT32) {
        out = gguf_get_val_i32(ctx, idx);
        return true;
    }
    return false;
}

bool read_gguf_f32(const gguf_context* ctx, const char* key, float& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_FLOAT32) {
        out = gguf_get_val_f32(ctx, idx);
        return true;
    }
    if (t == GGUF_TYPE_FLOAT64) {
        out = static_cast<float>(gguf_get_val_f64(ctx, idx));
        return true;
    }
    return false;
}

bool read_gguf_bool(const gguf_context* ctx, const char* key, bool& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_BOOL) return false;
    out = gguf_get_val_bool(ctx, idx);
    return true;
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

void dump_f32(const std::string& dir, const std::string& name, const float* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(std::filesystem::u8path(dir));
    std::ofstream f(std::filesystem::u8path(dir) / name, std::ios::binary);
    if (f) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

bool load_f32_bin(const std::string& path, std::vector<float>& out, size_t expected) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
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

ggml_tensor* VoxCPMLocEnc::forward(
    nn::Context& context,
    ggml_tensor* audio_feats,
    ggml_tensor* pos_enc,
    ggml_tensor* freq_factors,
    ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    const int64_t T = audio_feats->ne[2];
    ggml_tensor* x = in_proj.forward(context, audio_feats); // [enc_hidden, P, T]
    ggml_tensor* sp = ggml_reshape_3d(ctx, special_token.tensor(), hidden_dim, 1, 1);
    ggml_tensor* sp_rep = ggml_repeat_4d(ctx, sp, hidden_dim, 1, T, 1);
    ggml_tensor* seq = ggml_concat(ctx, sp_rep, x, 1);      // [enc_hidden, P + 1, T]

    ggml_tensor* out = encoder.forward_full(
        context, seq, pos_enc, freq_factors, nullptr, nullptr, selected_backend);
    ggml_tensor* cls = ggml_cont(
        ctx, ggml_view_3d(ctx, out, hidden_dim, 1, T, out->nb[1], out->nb[2], 0));
    return ggml_reshape_2d(ctx, cls, hidden_dim, T);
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

ggml_tensor* VoxCPMLocDiTV2::forward(
    nn::Context& context,
    ggml_tensor* x_in,
    ggml_tensor* mu_in,
    ggml_tensor* cond_in,
    ggml_tensor* t_sin,
    ggml_tensor* dt_sin,
    ggml_tensor* pos_seq,
    ggml_tensor* freq_factors,
    ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    const int64_t B = x_in->ne[2];
    const int64_t mu_len = mu_in->ne[1];
    const int64_t prefix = cond_in->ne[1];

    ggml_tensor* x_h = in_proj.forward(context, x_in);       // [H, P, B]
    ggml_tensor* c_h = cond_proj.forward(context, cond_in);  // [H, prefix, B]
    ggml_tensor* t_h = ggml_add(
        ctx, time_mlp.forward(context, t_sin), delta_time_mlp.forward(context, dt_sin)); // [H]
    ggml_tensor* t_tok = ggml_repeat_4d(
        ctx, ggml_reshape_3d(ctx, t_h, hidden_dim, 1, 1), hidden_dim, 1, B, 1);

    ggml_tensor* seq = ggml_concat(ctx, mu_in, t_tok, 1);
    seq = ggml_concat(ctx, seq, c_h, 1);
    seq = ggml_concat(ctx, seq, x_h, 1);

    ggml_tensor* hidden = decoder.forward_full(
        context, seq, pos_seq, freq_factors, nullptr, nullptr, selected_backend);

    const size_t x_offset = static_cast<size_t>(mu_len + 1 + prefix) * hidden->nb[1];
    ggml_tensor* h_out = ggml_cont(
        ctx, ggml_view_3d(ctx, hidden, hidden_dim, patch_size, B, hidden->nb[1], hidden->nb[2], x_offset));
    return out_proj.forward(context, h_out);
}

struct VoxCPM2LMModel::DecodeScratch {
    ggml_backend_t backend = nullptr;
    bool is_cpu = true;
    int kv_capacity = 0;
    int hidden = 2048;
    int dit_hidden = 1024;
    int patch_size = 4;
    int feat_dim = 64;
    int enc_pos_len = 5;
    int dit_seq_len = 11;

    std::unique_ptr<nn::KVCache> base_kv;
    std::unique_ptr<nn::KVCache> residual_kv;

    // Persistent graphs & input handles
    nn::StaticGraph dit_graph;
    nn::StaticGraph ar_graph;

    ggml_tensor* freq_factors_lm = nullptr;   // F32 [head_dim/2]
    ggml_tensor* freq_factors_enc = nullptr;  // F32 [enc_head_dim/2]
    ggml_tensor* freq_factors_dit = nullptr;  // F32 [dit_head_dim/2]
    ggml_tensor* pos_enc = nullptr;           // I32 [patch_size + 1] = {0..4}
    ggml_tensor* pos_dit = nullptr;           // I32 [dit_seq_len] = {0..10}

    // DiT step buffers (x_in is single-batch and broadcast to B=2 inside dit_graph)
    ggml_tensor* dit_x_in = nullptr;          // F32 [feat_dim, patch_size, 1]
    ggml_tensor* dit_mu_in = nullptr;         // F32 [dit_hidden, 2, 2]
    ggml_tensor* dit_cond_in = nullptr;       // F32 [feat_dim, patch_size, 2]
    ggml_tensor* dit_t_sin = nullptr;         // F32 [dit_hidden]
    ggml_tensor* dit_dt_sin = nullptr;        // F32 [dit_hidden]
    ggml_tensor* dit_ode_cfg = nullptr;       // F32 [4]: {dt, cfg, zstar_on, zstar_off}

    // AR step buffers (single-patch)
    ggml_tensor* ar_pred_feat = nullptr;      // F32 [feat_dim, patch_size, 1]
    ggml_tensor* ar_ctrl = nullptr;           // I32 [2]: pos_id, valid_len

    ~DecodeScratch() {
        dit_graph.reset();
        ar_graph.reset();
        base_kv.reset();
        residual_kv.reset();
    }

    bool init(VoxCPM2LMModel& owner, ggml_backend_t b, int needed_cap) {
        backend = b;
        const char* bname = ggml_backend_name(b);
        is_cpu = (!bname || std::strcmp(bname, "CPU") == 0);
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
        const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(backend);
        if (!dit_graph.init(backend, policy, 16 * 1024 * 1024)) return false;

        freq_factors_dit = dit_graph.add_input<float>(
            "dit.freq_factors", {std::max(1, owner.config.dit_head_dim / 2)});
        pos_dit = dit_graph.add_input<int32_t>("dit.pos", {dit_seq_len});
        dit_x_in = dit_graph.add_input<float>("dit.x_in", {feat_dim, patch_size, 1});
        dit_mu_in = dit_graph.add_input<float>("dit.mu_in", {dit_hidden, 2, 2});
        dit_cond_in = dit_graph.add_input<float>("dit.cond_in", {feat_dim, patch_size, 2});
        dit_t_sin = dit_graph.add_input<float>("dit.t_sin", {dit_hidden});
        dit_dt_sin = dit_graph.add_input<float>("dit.dt_sin", {dit_hidden});
        dit_ode_cfg = dit_graph.add_input<float>("dit.ode_cfg", {4});
        if (!dit_graph.allocate_inputs()) return false;

        const auto ff_dit = make_short_factors(owner.config, owner.config.dit_head_dim);
        std::vector<int32_t> p_dit(static_cast<size_t>(dit_seq_len));
        std::iota(p_dit.begin(), p_dit.end(), 0);
        dit_graph.set_input(freq_factors_dit, ff_dit.data(), ff_dit.size());
        dit_graph.set_input(pos_dit, p_dit.data(), p_dit.size());

        nn::Context& ctx_ref = dit_graph.context();
        ggml_context* ctx = ctx_ref.native_handle();
        ggml_tensor* x_in_b2 = ggml_repeat(ctx, dit_x_in, dit_cond_in);
        ggml_tensor* dit_out = owner.feat_decoder->forward(
            ctx_ref, x_in_b2, dit_mu_in, dit_cond_in, dit_t_sin, dit_dt_sin,
            pos_dit, freq_factors_dit, backend);
        ggml_tensor* dit_out_f32 = (dit_out->type == GGML_TYPE_F32)
            ? dit_out
            : ggml_cast(ctx, dit_out, GGML_TYPE_F32);

        const int64_t patch_elems = static_cast<int64_t>(feat_dim) * patch_size;
        ggml_tensor* v_pos = ggml_reshape_1d(ctx, ggml_cont(ctx, ggml_view_3d(
            ctx, dit_out_f32, feat_dim, patch_size, 1, dit_out_f32->nb[1], dit_out_f32->nb[2], 0)), patch_elems);
        ggml_tensor* v_neg = ggml_reshape_1d(ctx, ggml_cont(ctx, ggml_view_3d(
            ctx, dit_out_f32, feat_dim, patch_size, 1, dit_out_f32->nb[1], dit_out_f32->nb[2], dit_out_f32->nb[2])), patch_elems);

        ggml_tensor* dt_t = ggml_view_1d(ctx, dit_ode_cfg, 1, 0);
        ggml_tensor* cfg_t = ggml_view_1d(ctx, dit_ode_cfg, 1, sizeof(float));
        ggml_tensor* zstar_on = ggml_view_1d(ctx, dit_ode_cfg, 1, 2 * sizeof(float));
        ggml_tensor* zstar_off = ggml_view_1d(ctx, dit_ode_cfg, 1, 3 * sizeof(float));

        ggml_tensor* dot_pn = ggml_sum(ctx, ggml_mul(ctx, v_pos, v_neg));
        ggml_tensor* norm_nn = ggml_sum(ctx, ggml_mul(ctx, v_neg, v_neg));
        ggml_tensor* st_raw = ggml_div(ctx, dot_pn, nn::functional::add_scalar(ctx, norm_nn, 1e-8f));
        ggml_tensor* st_star = ggml_add(ctx, ggml_mul(ctx, st_raw, zstar_on), zstar_off);
        ggml_tensor* vn_scaled = ggml_mul(ctx, v_neg, ggml_repeat(ctx, st_star, v_neg));
        ggml_tensor* dphi = ggml_add(
            ctx, vn_scaled, ggml_mul(ctx, ggml_sub(ctx, v_pos, vn_scaled), ggml_repeat(ctx, cfg_t, v_pos)));

        ggml_tensor* x_flat = ggml_reshape_1d(ctx, dit_x_in, patch_elems);
        ggml_tensor* x_next_flat = ggml_sub(ctx, x_flat, ggml_mul(ctx, dphi, ggml_repeat(ctx, dt_t, dphi)));
        ggml_tensor* x_next = ggml_reshape_3d(ctx, x_next_flat, feat_dim, patch_size, 1);
        return dit_graph.compile(x_next, 4096, nullptr, true);
    }

    bool build_ar_graph(VoxCPM2LMModel& owner) {
        const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(backend);
        if (!ar_graph.init(backend, policy, 32 * 1024 * 1024)) return false;

        freq_factors_lm = ar_graph.add_input<float>(
            "ar.freq_lm", {std::max(1, owner.config.head_dim / 2)});
        freq_factors_enc = ar_graph.add_input<float>(
            "ar.freq_enc", {std::max(1, owner.config.enc_head_dim / 2)});
        pos_enc = ar_graph.add_input<int32_t>("ar.pos_enc", {enc_pos_len});
        ar_pred_feat = ar_graph.add_input<float>("ar.pred_feat", {feat_dim, patch_size, 1});
        ar_ctrl = ar_graph.add_input<int32_t>("ar.ctrl", {2});
        if (!ar_graph.allocate_inputs()) return false;

        const auto ff_lm = make_short_factors(owner.config, owner.config.head_dim);
        const auto ff_enc = make_short_factors(owner.config, owner.config.enc_head_dim);
        std::vector<int32_t> p_enc(static_cast<size_t>(enc_pos_len));
        std::iota(p_enc.begin(), p_enc.end(), 0);
        ar_graph.set_input(freq_factors_lm, ff_lm.data(), ff_lm.size());
        ar_graph.set_input(freq_factors_enc, ff_enc.data(), ff_enc.size());
        ar_graph.set_input(pos_enc, p_enc.data(), p_enc.size());

        nn::Context& ctx_ref = ar_graph.context();
        ggml_context* ctx = ctx_ref.native_handle();
        ggml_tensor* pos_view = ggml_view_1d(ctx, ar_ctrl, 1, 0);
        ggml_tensor* len_view = ggml_view_1d(ctx, ar_ctrl, 1, sizeof(int32_t));

        ggml_tensor* enc_h = owner.feat_encoder->forward(
            ctx_ref, ar_pred_feat, pos_enc, freq_factors_enc, backend); // [enc_hidden, 1]
        ggml_tensor* curr_emb = owner.enc_to_lm_proj->forward(ctx_ref, enc_h); // [hidden, 1]

        ggml_tensor* lm_h = owner.base_lm->forward_decode(
            ctx_ref, curr_emb, *base_kv, pos_view, len_view, freq_factors_lm, backend);
        lm_h = owner.fsq_layer->forward(ctx_ref, lm_h); // [hidden, 1]

        ggml_tensor* res_cat = ggml_concat(ctx, lm_h, curr_emb, 0); // [2*hidden, 1]
        ggml_tensor* res_in = owner.fusion_concat_proj->forward(ctx_ref, res_cat); // [hidden, 1]
        ggml_tensor* res_h = owner.residual_lm->forward_decode(
            ctx_ref, res_in, *residual_kv, pos_view, len_view, nullptr, backend);

        ggml_tensor* dit_h1 = owner.lm_to_dit_proj->forward(ctx_ref, lm_h);  // [dit_hidden, 1]
        ggml_tensor* dit_h2 = owner.res_to_dit_proj->forward(ctx_ref, res_h); // [dit_hidden, 1]
        ggml_tensor* stop_logits = owner.stop_head->forward(
            ctx_ref, ggml_silu(ctx, owner.stop_proj->forward(ctx_ref, lm_h))); // [2, 1]

        ggml_tensor* packed = ggml_concat(ctx, dit_h1, dit_h2, 0);
        ggml_tensor* ar_out = ggml_concat(ctx, packed, stop_logits, 0); // [2*dit_hidden + 2, 1]

        return ar_graph.compile(ar_out, 8192, nullptr, true);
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
    clear_submodules();

    const float attn_factor = compute_rope_attn_factor(cfg);

    base_lm = &submodule<MiniCPMBackbone>("base_lm");
    base_lm->configure_backbone(
        cfg.num_layers, cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
        cfg.rms_norm_eps, cfg.rope_theta, cfg.orig_max_position_embeddings, attn_factor,
        false, true, cfg.use_mup, cfg.scale_depth);

    residual_lm = &submodule<MiniCPMBackbone>("residual_lm");
    residual_lm->configure_backbone(
        cfg.residual_num_layers, cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
        cfg.rms_norm_eps, cfg.rope_theta, cfg.orig_max_position_embeddings, attn_factor,
        cfg.residual_no_rope, false, cfg.use_mup, cfg.scale_depth);

    feat_encoder = &submodule<VoxCPMLocEnc>("feat_encoder");
    feat_encoder->configure(cfg);

    feat_decoder = &submodule<VoxCPMLocDiTV2>("feat_decoder");
    feat_decoder->configure(cfg);

    fsq_layer = &submodule<ScalarQuantizationLayer>("fsq_layer");
    fsq_layer->scale = cfg.fsq_scale;

    enc_to_lm_proj = &submodule<nn::Linear>("enc_to_lm_proj");
    lm_to_dit_proj = &submodule<nn::Linear>("lm_to_dit_proj");
    res_to_dit_proj = &submodule<nn::Linear>("res_to_dit_proj");
    fusion_concat_proj = &submodule<nn::Linear>("fusion_concat_proj");
    stop_proj = &submodule<nn::Linear>("stop_proj");
    stop_head = &submodule<nn::Linear>("stop_head");
}

bool VoxCPM2LMModel::load(const std::string& path, ggml_backend_t target_backend) {
    if (!target_backend) return false;
    scratch_.reset();
    host_text_emb_.clear();

    try {
        std::unique_ptr<nn::io::GGUFSource> source;
        try {
            source = std::make_unique<nn::io::GGUFSource>(path);
        } catch (const std::exception& error) {
            std::cerr << "[VoxCPM2 LM] " << error.what() << std::endl;
            return false;
        }

        const gguf_context* gctx = source->metadata_context();
        if (gctx) {
            VoxCPM2LMConfig cfg = config;
            read_gguf_u32(gctx, "voxcpm2.lm.hidden_size", cfg.hidden_size);
            read_gguf_u32(gctx, "voxcpm2.lm.intermediate_size", cfg.intermediate_size);
            read_gguf_u32(gctx, "voxcpm2.lm.num_hidden_layers", cfg.num_layers);
            read_gguf_u32(gctx, "voxcpm2.lm.num_attention_heads", cfg.num_heads);
            read_gguf_u32(gctx, "voxcpm2.lm.num_key_value_heads", cfg.num_kv_heads);
            read_gguf_u32(gctx, "voxcpm2.lm.head_dim", cfg.head_dim);
            read_gguf_u32(gctx, "voxcpm2.lm.vocab_size", cfg.vocab_size);
            read_gguf_u32(gctx, "voxcpm2.lm.max_position_embeddings", cfg.max_position_embeddings);
            read_gguf_u32(gctx, "voxcpm2.lm.orig_max_position_embeddings", cfg.orig_max_position_embeddings);
            read_gguf_f32(gctx, "voxcpm2.lm.rms_norm_eps", cfg.rms_norm_eps);
            read_gguf_f32(gctx, "voxcpm2.lm.rope_theta", cfg.rope_theta);
            read_gguf_f32_array(gctx, "voxcpm2.lm.rope_short_factor", cfg.rope_short_factor);
            read_gguf_bool(gctx, "voxcpm2.lm.use_mup", cfg.use_mup);
            read_gguf_f32(gctx, "voxcpm2.lm.scale_emb", cfg.scale_emb);
            read_gguf_f32(gctx, "voxcpm2.lm.scale_depth", cfg.scale_depth);

            read_gguf_u32(gctx, "voxcpm2.residual_lm_num_layers", cfg.residual_num_layers);
            read_gguf_bool(gctx, "voxcpm2.residual_lm_no_rope", cfg.residual_no_rope);

            read_gguf_u32(gctx, "voxcpm2.patch_size", cfg.patch_size);
            read_gguf_u32(gctx, "voxcpm2.feat_dim", cfg.feat_dim);
            read_gguf_u32(gctx, "voxcpm2.fsq_latent_dim", cfg.fsq_latent_dim);
            read_gguf_f32(gctx, "voxcpm2.fsq_scale", cfg.fsq_scale);
            read_gguf_u32(gctx, "voxcpm2.max_length", cfg.max_length);

            read_gguf_u32(gctx, "voxcpm2.enc.hidden_dim", cfg.enc_hidden_dim);
            read_gguf_u32(gctx, "voxcpm2.enc.ffn_dim", cfg.enc_ffn_dim);
            read_gguf_u32(gctx, "voxcpm2.enc.num_heads", cfg.enc_num_heads);
            read_gguf_u32(gctx, "voxcpm2.enc.num_layers", cfg.enc_num_layers);
            read_gguf_u32(gctx, "voxcpm2.enc.head_dim", cfg.enc_head_dim);

            read_gguf_u32(gctx, "voxcpm2.dit.hidden_dim", cfg.dit_hidden_dim);
            read_gguf_u32(gctx, "voxcpm2.dit.ffn_dim", cfg.dit_ffn_dim);
            read_gguf_u32(gctx, "voxcpm2.dit.num_heads", cfg.dit_num_heads);
            read_gguf_u32(gctx, "voxcpm2.dit.num_layers", cfg.dit_num_layers);
            read_gguf_u32(gctx, "voxcpm2.dit.head_dim", cfg.dit_head_dim);
            read_gguf_bool(gctx, "voxcpm2.dit.mean_mode", cfg.dit_mean_mode);
            read_gguf_f32(gctx, "voxcpm2.cfm.sigma_min", cfg.cfm_sigma_min);
            read_gguf_f32(gctx, "voxcpm2.cfm.inference_cfg_rate", cfg.cfm_inference_cfg_rate);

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
        nn::io::LoadResult loaded = nn::io::load_into(*this, filtered, target_backend);
        if (!loaded) {
            std::cerr << "[VoxCPM2 LM] failed to load model parameters: " << loaded.error << std::endl;
            host_text_emb_.clear();
            return false;
        }
        this->to(target_backend);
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
    nn::Workspace* workspace,
    const std::function<void(const float*, int, int)>& on_patch
) {
    VoxCPM2GenerateResult res;
    ggml_backend_t b = target_backend ? target_backend : backend;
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
        const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(b);
        nn::Context ctx(32 * 1024 * 1024, b);
        ctx.set_compute_policy(policy);
        ggml_context* gctx = ctx.native_handle();

        ggml_tensor* t_emb_t = ctx.constant<float>(
            "prefill.text_emb", {H, T}, nn::data::copy(text_emb_host.data(), text_emb_host.size()));
        ggml_tensor* a_feat_t = ctx.constant<float>(
            "prefill.audio_feats", {D, P, T},
            nn::data::copy(prompt.audio_feats.data(), static_cast<size_t>(T) * patch_elems));
        ggml_tensor* t_mask_1d = ctx.constant<float>(
            "prefill.text_mask", {1, T}, nn::data::copy(prompt.text_mask.data(), T));
        ggml_tensor* a_mask_1d = ctx.constant<float>(
            "prefill.audio_mask", {1, T}, nn::data::copy(prompt.audio_mask.data(), T));

        ggml_tensor* t_mask_2d = ggml_repeat_4d(gctx, t_mask_1d, H, T, 1, 1);
        ggml_tensor* a_mask_2d = ggml_repeat_4d(gctx, a_mask_1d, H, T, 1, 1);

        ggml_tensor* f_enc = feat_encoder->forward(
            ctx, a_feat_t, scratch_->pos_enc, scratch_->freq_factors_enc, b); // [enc_hidden, T]
        ggml_tensor* f_emb = enc_to_lm_proj->forward(ctx, f_enc);                // [H, T]
        ggml_tensor* f_masked = ggml_mul(gctx, f_emb, a_mask_2d);
        ggml_tensor* combined = ggml_add(gctx, t_emb_t, f_masked);               // [H, T]

        std::vector<int32_t> pos_vals(static_cast<size_t>(T));
        std::iota(pos_vals.begin(), pos_vals.end(), 0);
        ggml_tensor* pos_t = ctx.constant<int32_t>(
            "prefill.pos", {T}, nn::data::copy(pos_vals.data(), T));
        const auto mask_vec = nn::functional::causal_mask(T, config.num_heads);
        ggml_tensor* mask_t = ctx.constant<float>(
            "prefill.mask", {T, T, config.num_heads}, nn::data::copy(mask_vec.data(), mask_vec.size()));

        ggml_tensor* enc_out = base_lm->forward_full(
            ctx, combined, pos_t, scratch_->freq_factors_lm, mask_t, scratch_->base_kv.get(), b);
        ggml_tensor* enc_fsq = fsq_layer->forward(ctx, enc_out);
        ggml_tensor* enc_blended = ggml_add(
            gctx, ggml_mul(gctx, enc_fsq, a_mask_2d), ggml_mul(gctx, enc_out, t_mask_2d));

        ggml_tensor* res_in = fusion_concat_proj->forward(
            ctx, ggml_concat(gctx, enc_blended, f_masked, 0));
        ggml_tensor* res_out = residual_lm->forward_full(
            ctx, res_in, nullptr, nullptr, mask_t, scratch_->residual_kv.get(), b);

        const size_t last_off = static_cast<size_t>(T - 1) * enc_blended->nb[1];
        ggml_tensor* lm_h_last = ggml_cont(
            gctx, ggml_view_2d(gctx, enc_blended, H, 1, enc_blended->nb[1], last_off));
        ggml_tensor* res_h_last = ggml_cont(
            gctx, ggml_view_2d(gctx, res_out, H, 1, res_out->nb[1], static_cast<size_t>(T - 1) * res_out->nb[1]));

        ggml_tensor* dit_h1 = lm_to_dit_proj->forward(ctx, lm_h_last);
        ggml_tensor* dit_h2 = res_to_dit_proj->forward(ctx, res_h_last);
        ggml_tensor* stop_logits = stop_head->forward(
            ctx, ggml_silu(gctx, stop_proj->forward(ctx, lm_h_last)));

        ggml_tensor* packed = ggml_concat(gctx, ggml_concat(gctx, dit_h1, dit_h2, 0), stop_logits, 0);
        ggml_cgraph* graph = ctx.build(packed, 8192);

        nn::Executor executor(b, workspace, policy);
        executor.prepare(ctx, graph);
        ctx.materialize();
        executor.compute(ctx, graph);
        executor.synchronize();

        ggml_backend_tensor_get(packed, init_out.data(), 0, init_out.size() * sizeof(float));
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
            const auto z0_path = (std::filesystem::u8path(params.dump_dir) / "z0.bin").string();
            loaded_z0 = load_f32_bin(z0_path, x_cur, static_cast<size_t>(patch_elems));
        }
        if (!loaded_z0) {
            for (int k = 0; k < patch_elems; ++k) {
                x_cur[static_cast<size_t>(k)] = std_norm(rng) * params.temperature;
            }
        }

        // Solve Euler ODE on GPU (zero intermediate D2H syncs)
        if (!active_euler_steps.empty()) {
            scratch_->dit_graph.set_input(scratch_->dit_x_in, x_cur.data(), x_cur.size());
            const size_t n_act = active_euler_steps.size();
            for (size_t si = 0; si < n_act; ++si) {
                const auto& st = active_euler_steps[si];
                scratch_->dit_graph.set_input(scratch_->dit_t_sin, st.t_sin.data(), st.t_sin.size());
                scratch_->dit_graph.set_input(scratch_->dit_dt_sin, st.dt_sin.data(), st.dt_sin.size());
                scratch_->dit_graph.set_input(scratch_->dit_ode_cfg, st.ode_cfg.data(), st.ode_cfg.size());
                scratch_->dit_graph.compute();
                if (si + 1 < n_act) {
                    ggml_backend_tensor_copy_async(b, b, scratch_->dit_graph.output(), scratch_->dit_x_in);
                }
            }
            scratch_->dit_graph.synchronize();
            scratch_->dit_graph.read_output(x_cur.data(), x_cur.size());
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
        scratch_->ar_graph.compute_and_read(step_state.data(), step_state.size());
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
