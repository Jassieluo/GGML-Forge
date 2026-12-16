#include "providers/voxcpm2/models/voxcpm2_lm.h"

#include "ggml-alloc.h"
#include "ggml-impl.h"
#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"

#include <algorithm>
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

std::atomic<uint64_t> g_next_voxcpm2_graph_uid{30000};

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
    ggml_tensor* x = voxcpm_linear_forward(context, in_proj, audio_feats); // [enc_hidden, P, T]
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

    ggml_tensor* x_h = voxcpm_linear_forward(context, in_proj, x_in);       // [H, P, B]
    ggml_tensor* c_h = voxcpm_linear_forward(context, cond_proj, cond_in);  // [H, prefix, B]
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
    return voxcpm_linear_forward(context, out_proj, h_out);
}

struct VoxCPM2LMModel::TextEmbeddingStore {
    std::vector<uint8_t> data;
    ggml_type storage_type = GGML_TYPE_COUNT;
    int64_t dim = 0;
    int64_t vocab = 0;
    size_t row_bytes = 0;
};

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

    // Persistent device buffers
    ggml_context* dev_ctx = nullptr;
    ggml_backend_buffer_t dev_buffer = nullptr;

    ggml_tensor* freq_factors_lm = nullptr;   // F32 [head_dim/2]
    ggml_tensor* freq_factors_enc = nullptr;  // F32 [enc_head_dim/2]
    ggml_tensor* freq_factors_dit = nullptr;  // F32 [dit_head_dim/2]
    ggml_tensor* pos_enc = nullptr;           // I32 [patch_size + 1] = {0..4}
    ggml_tensor* pos_dit = nullptr;           // I32 [dit_seq_len] = {0..10}

    // DiT step buffers (static B = 2)
    ggml_tensor* dit_x_in = nullptr;          // F32 [feat_dim, patch_size, 2]
    ggml_tensor* dit_mu_in = nullptr;         // F32 [dit_hidden, 2, 2]
    ggml_tensor* dit_cond_in = nullptr;       // F32 [feat_dim, patch_size, 2]
    ggml_tensor* dit_t_sin = nullptr;         // F32 [dit_hidden]
    ggml_tensor* dit_dt_sin = nullptr;        // F32 [dit_hidden]

    // AR step buffers (single-patch)
    ggml_tensor* ar_pred_feat = nullptr;      // F32 [feat_dim, patch_size, 1]
    ggml_tensor* ar_ctrl = nullptr;           // I32 [2]: pos_id, valid_len

    // Host-pinned mirrors
    ggml_context* host_ctx = nullptr;
    ggml_backend_buffer_t host_buffer = nullptr;
    float* dit_x_in_host = nullptr;           // [2 * patch_size * feat_dim]
    float* dit_mu_in_host = nullptr;          // [2 * 2 * dit_hidden]
    float* dit_cond_in_host = nullptr;        // [2 * patch_size * feat_dim]
    float* dit_t_sin_host = nullptr;          // [dit_hidden]
    float* dit_dt_sin_host = nullptr;         // [dit_hidden]
    float* dit_v_out_host = nullptr;          // [2 * patch_size * feat_dim]
    float* ar_pred_feat_host = nullptr;       // [patch_size * feat_dim]
    int32_t* ar_ctrl_host = nullptr;          // [2]
    float* ar_out_host = nullptr;             // [2 * dit_hidden + 2]

    std::vector<float> fallback_dit_out;
    std::vector<float> fallback_ar_out;

    struct GraphHolder {
        std::unique_ptr<nn::Context> ctx;
        ggml_cgraph* graph = nullptr;
        ggml_tensor* out = nullptr;
        std::unique_ptr<nn::Executor> executor;
    };
    GraphHolder dit_graph;
    GraphHolder ar_graph;

    ~DecodeScratch() {
        dit_graph.executor.reset();
        dit_graph.ctx.reset();
        ar_graph.executor.reset();
        ar_graph.ctx.reset();
        base_kv.reset();
        residual_kv.reset();
        if (host_buffer) ggml_backend_buffer_free(host_buffer);
        if (host_ctx) ggml_free(host_ctx);
        if (dev_buffer) ggml_backend_buffer_free(dev_buffer);
        if (dev_ctx) ggml_free(dev_ctx);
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
        kv_cfg.key_type = GGML_TYPE_F16;
        kv_cfg.value_type = GGML_TYPE_F16;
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

        ggml_init_params d_init{ggml_tensor_overhead() * 32, nullptr, true};
        dev_ctx = ggml_init(d_init);
        if (!dev_ctx) return false;

        freq_factors_lm = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_F32, std::max(1, owner.config.head_dim / 2));
        freq_factors_enc = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_F32, std::max(1, owner.config.enc_head_dim / 2));
        freq_factors_dit = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_F32, std::max(1, owner.config.dit_head_dim / 2));
        pos_enc = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_I32, enc_pos_len);
        pos_dit = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_I32, dit_seq_len);

        dit_x_in = ggml_new_tensor_3d(dev_ctx, GGML_TYPE_F32, feat_dim, patch_size, 2);
        dit_mu_in = ggml_new_tensor_3d(dev_ctx, GGML_TYPE_F32, dit_hidden, 2, 2);
        dit_cond_in = ggml_new_tensor_3d(dev_ctx, GGML_TYPE_F32, feat_dim, patch_size, 2);
        dit_t_sin = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_F32, dit_hidden);
        dit_dt_sin = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_F32, dit_hidden);

        ar_pred_feat = ggml_new_tensor_3d(dev_ctx, GGML_TYPE_F32, feat_dim, patch_size, 1);
        ar_ctrl = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_I32, 2);

        dev_buffer = ggml_backend_alloc_ctx_tensors(dev_ctx, b);
        if (!dev_buffer) return false;

        // Upload static RoPE factors & fixed position IDs
        {
            const auto ff_lm = make_short_factors(owner.config, owner.config.head_dim);
            const auto ff_enc = make_short_factors(owner.config, owner.config.enc_head_dim);
            const auto ff_dit = make_short_factors(owner.config, owner.config.dit_head_dim);
            ggml_backend_tensor_set(freq_factors_lm, ff_lm.data(), 0, ff_lm.size() * sizeof(float));
            ggml_backend_tensor_set(freq_factors_enc, ff_enc.data(), 0, ff_enc.size() * sizeof(float));
            ggml_backend_tensor_set(freq_factors_dit, ff_dit.data(), 0, ff_dit.size() * sizeof(float));

            std::vector<int32_t> p_enc(static_cast<size_t>(enc_pos_len));
            std::iota(p_enc.begin(), p_enc.end(), 0);
            ggml_backend_tensor_set(pos_enc, p_enc.data(), 0, p_enc.size() * sizeof(int32_t));

            std::vector<int32_t> p_dit(static_cast<size_t>(dit_seq_len));
            std::iota(p_dit.begin(), p_dit.end(), 0);
            ggml_backend_tensor_set(pos_dit, p_dit.data(), 0, p_dit.size() * sizeof(int32_t));
        }

        // Allocate pinned host buffers
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        ggml_backend_buffer_type_t host_buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        const int patch_elems = patch_size * feat_dim;
        if (host_buft) {
            ggml_init_params h_init{ggml_tensor_overhead() * 16, nullptr, true};
            host_ctx = ggml_init(h_init);
            if (host_ctx) {
                ggml_tensor* h_dx = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, 2 * patch_elems);
                ggml_tensor* h_dmu = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, 4 * dit_hidden);
                ggml_tensor* h_dcond = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, 2 * patch_elems);
                ggml_tensor* h_dt = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, dit_hidden);
                ggml_tensor* h_ddt = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, dit_hidden);
                ggml_tensor* h_dv = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, 2 * patch_elems);
                ggml_tensor* h_af = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, patch_elems);
                ggml_tensor* h_ac = ggml_new_tensor_1d(host_ctx, GGML_TYPE_I32, 2);
                ggml_tensor* h_ao = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, 2 * dit_hidden + 2);
                host_buffer = ggml_backend_alloc_ctx_tensors_from_buft(host_ctx, host_buft);
                if (host_buffer) {
                    dit_x_in_host = static_cast<float*>(h_dx->data);
                    dit_mu_in_host = static_cast<float*>(h_dmu->data);
                    dit_cond_in_host = static_cast<float*>(h_dcond->data);
                    dit_t_sin_host = static_cast<float*>(h_dt->data);
                    dit_dt_sin_host = static_cast<float*>(h_ddt->data);
                    dit_v_out_host = static_cast<float*>(h_dv->data);
                    ar_pred_feat_host = static_cast<float*>(h_af->data);
                    ar_ctrl_host = static_cast<int32_t*>(h_ac->data);
                    ar_out_host = static_cast<float*>(h_ao->data);
                } else {
                    ggml_free(host_ctx);
                    host_ctx = nullptr;
                }
            }
        }
        fallback_dit_out.resize(static_cast<size_t>(2 * patch_elems));
        fallback_ar_out.resize(static_cast<size_t>(2 * dit_hidden + 2));

        return build_dit_graph(owner) && build_ar_graph(owner);
    }

    bool build_dit_graph(VoxCPM2LMModel& owner) {
        const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(backend);
        dit_graph.ctx = std::make_unique<nn::Context>(16 * 1024 * 1024);
        dit_graph.ctx->set_compute_policy(policy);
        dit_graph.out = owner.feat_decoder->forward(
            *dit_graph.ctx, dit_x_in, dit_mu_in, dit_cond_in, dit_t_sin, dit_dt_sin,
            pos_dit, freq_factors_dit, backend);
        dit_graph.graph = dit_graph.ctx->build(dit_graph.out, 4096);
        dit_graph.graph->uid = g_next_voxcpm2_graph_uid.fetch_add(1, std::memory_order_relaxed);
        dit_graph.executor = std::make_unique<nn::Executor>(backend, nullptr, policy);
        dit_graph.executor->prepare(*dit_graph.ctx, dit_graph.graph);
        dit_graph.ctx->materialize();
        return true;
    }

    bool build_ar_graph(VoxCPM2LMModel& owner) {
        const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(backend);
        ar_graph.ctx = std::make_unique<nn::Context>(32 * 1024 * 1024);
        ar_graph.ctx->set_compute_policy(policy);
        ggml_context* ctx = ar_graph.ctx->native_handle();

        ggml_tensor* pos_view = ggml_view_1d(ctx, ar_ctrl, 1, 0);
        ggml_tensor* len_view = ggml_view_1d(ctx, ar_ctrl, 1, sizeof(int32_t));

        ggml_tensor* enc_h = owner.feat_encoder->forward(
            *ar_graph.ctx, ar_pred_feat, pos_enc, freq_factors_enc, backend); // [enc_hidden, 1]
        ggml_tensor* curr_emb = owner.enc_to_lm_proj->forward(*ar_graph.ctx, enc_h); // [hidden, 1]

        ggml_tensor* lm_h = owner.base_lm->forward_decode(
            *ar_graph.ctx, curr_emb, *base_kv, pos_view, len_view, freq_factors_lm, backend);
        lm_h = owner.fsq_layer->forward(*ar_graph.ctx, lm_h); // [hidden, 1]

        ggml_tensor* res_cat = ggml_concat(ctx, lm_h, curr_emb, 0); // [2*hidden, 1]
        ggml_tensor* res_in = owner.fusion_concat_proj->forward(*ar_graph.ctx, res_cat); // [hidden, 1]
        ggml_tensor* res_h = owner.residual_lm->forward_decode(
            *ar_graph.ctx, res_in, *residual_kv, pos_view, len_view, nullptr, backend);

        ggml_tensor* dit_h1 = owner.lm_to_dit_proj->forward(*ar_graph.ctx, lm_h);  // [dit_hidden, 1]
        ggml_tensor* dit_h2 = owner.res_to_dit_proj->forward(*ar_graph.ctx, res_h); // [dit_hidden, 1]
        ggml_tensor* stop_logits = owner.stop_head->forward(
            *ar_graph.ctx, ggml_silu(ctx, owner.stop_proj->forward(*ar_graph.ctx, lm_h))); // [2, 1]

        ggml_tensor* packed = ggml_concat(ctx, dit_h1, dit_h2, 0);
        ar_graph.out = ggml_concat(ctx, packed, stop_logits, 0); // [2*dit_hidden + 2, 1]

        ar_graph.graph = ar_graph.ctx->build(ar_graph.out, 8192);
        ar_graph.graph->uid = g_next_voxcpm2_graph_uid.fetch_add(1, std::memory_order_relaxed);
        ar_graph.executor = std::make_unique<nn::Executor>(backend, nullptr, policy);
        ar_graph.executor->prepare(*ar_graph.ctx, ar_graph.graph);
        ar_graph.ctx->materialize();
        return true;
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
    text_emb_store_.reset();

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
        const auto text_emb_idx = source->find(kTextEmbName);
        if (!text_emb_idx.has_value()) {
            std::cerr << "[VoxCPM2 LM] missing tensor: " << kTextEmbName << std::endl;
            return false;
        }

        const auto& info = source->info(*text_emb_idx);
        if (info.storage_shape.size() < 2 || info.storage_shape[0] != config.hidden_size) {
            std::cerr << "[VoxCPM2 LM] unexpected text embedding shape" << std::endl;
            return false;
        }
        const ggml_type st = info.storage_type;
        const auto* traits = ggml_get_type_traits(st);
        const size_t block_size = static_cast<size_t>(ggml_blck_size(st));
        const size_t rb = ggml_row_size(st, info.storage_shape[0]);
        if (!traits || block_size == 0 || (static_cast<size_t>(info.storage_shape[0]) % block_size) != 0) {
            std::cerr << "[VoxCPM2 LM] unsupported text embedding storage type" << std::endl;
            return false;
        }

        auto store = std::make_unique<TextEmbeddingStore>();
        store->storage_type = st;
        store->dim = info.storage_shape[0];
        store->vocab = info.storage_shape[1];
        store->row_bytes = rb;
        const size_t total_bytes = store->row_bytes * static_cast<size_t>(store->vocab);
        store->data.resize(total_bytes);
        constexpr size_t kChunk = 16 * 1024 * 1024;
        for (size_t offset = 0; offset < total_bytes;) {
            const size_t nbytes = std::min(kChunk, total_bytes - offset);
            if (!source->read(*text_emb_idx, offset, store->data.data() + offset, nbytes)) {
                std::cerr << "[VoxCPM2 LM] failed to read text embedding table into host RAM" << std::endl;
                return false;
            }
            offset += nbytes;
        }
        text_emb_store_ = std::move(store);

        FilteredSource filtered(*source, *text_emb_idx);
        nn::io::LoadResult loaded = nn::io::load_into(*this, filtered, target_backend);
        if (!loaded) {
            std::cerr << "[VoxCPM2 LM] failed to load model parameters: " << loaded.error << std::endl;
            text_emb_store_.reset();
            return false;
        }
        this->to(target_backend);
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[VoxCPM2 LM] exception: " << e.what() << std::endl;
        text_emb_store_.reset();
        return false;
    }
}

bool VoxCPM2LMModel::lookup_text_embeddings_f32(
    const std::vector<int32_t>& ids, std::vector<float>& out
) const {
    if (!text_emb_store_ || text_emb_store_->data.empty()) return false;
    const int64_t D = text_emb_store_->dim;
    const int64_t V = text_emb_store_->vocab;
    const size_t row_bytes = text_emb_store_->row_bytes;
    const ggml_type st = text_emb_store_->storage_type;
    const auto* traits = ggml_get_type_traits(st);
    const auto* base = text_emb_store_->data.data();

    out.assign(ids.size() * static_cast<size_t>(D), 0.0f);
    for (size_t t = 0; t < ids.size(); ++t) {
        const int64_t row = std::clamp<int64_t>(ids[t], 0, V - 1);
        const uint8_t* src_row = base + static_cast<size_t>(row) * row_bytes;
        float* dst_row = out.data() + t * static_cast<size_t>(D);
        if (st == GGML_TYPE_F32) {
            std::memcpy(dst_row, src_row, static_cast<size_t>(D) * sizeof(float));
        } else if (traits && traits->to_float) {
            traits->to_float(src_row, dst_row, D);
        } else {
            return false;
        }
    }
    return true;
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
        nn::Context ctx(32 * 1024 * 1024);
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
        const auto mask_vec = build_causal_mask(T, config.num_heads);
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

    std::vector<float> dt_sin_zero;
    compute_sinusoidal_pos_emb(0.0f, DH, 1000.0f, dt_sin_zero);

    std::vector<float> mu_buf(static_cast<size_t>(4 * DH), 0.0f);
    std::vector<float> cond_buf(static_cast<size_t>(2 * patch_elems), 0.0f);
    std::vector<float> x_in_buf(static_cast<size_t>(2 * patch_elems), 0.0f);
    std::vector<float> x_cur(static_cast<size_t>(patch_elems), 0.0f);
    std::vector<float> t_sin_buf(static_cast<size_t>(DH), 0.0f);
    std::vector<float> dt_sin_buf(static_cast<size_t>(DH), 0.0f);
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

        if (scratch_->dit_mu_in_host && scratch_->dit_cond_in_host) {
            std::memcpy(scratch_->dit_mu_in_host, mu_buf.data(), mu_buf.size() * sizeof(float));
            std::memcpy(scratch_->dit_cond_in_host, cond_buf.data(), cond_buf.size() * sizeof(float));
            ggml_backend_tensor_set(scratch_->dit_mu_in, scratch_->dit_mu_in_host, 0, mu_buf.size() * sizeof(float));
            ggml_backend_tensor_set(scratch_->dit_cond_in, scratch_->dit_cond_in_host, 0, cond_buf.size() * sizeof(float));
        } else {
            ggml_backend_tensor_set(scratch_->dit_mu_in, mu_buf.data(), 0, mu_buf.size() * sizeof(float));
            ggml_backend_tensor_set(scratch_->dit_cond_in, cond_buf.data(), 0, cond_buf.size() * sizeof(float));
        }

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

        // Solve Euler ODE (UnifiedCFM::solve_euler)
        float t_cur = t_span[0];
        float dt_cur = t_span[0] - t_span[1];
        for (int euler_step = 1; euler_step < n_t; ++euler_step) {
            if (!params.use_cfg_zero_star || euler_step > zero_init_steps) {
                std::memcpy(x_in_buf.data(), x_cur.data(), static_cast<size_t>(patch_elems) * sizeof(float));
                std::memcpy(x_in_buf.data() + patch_elems, x_cur.data(), static_cast<size_t>(patch_elems) * sizeof(float));

                compute_sinusoidal_pos_emb(t_cur, DH, 1000.0f, t_sin_buf);
                if (config.dit_mean_mode) {
                    compute_sinusoidal_pos_emb(dt_cur, DH, 1000.0f, dt_sin_buf);
                } else {
                    dt_sin_buf = dt_sin_zero;
                }

                if (scratch_->dit_x_in_host && scratch_->dit_t_sin_host && scratch_->dit_dt_sin_host) {
                    std::memcpy(scratch_->dit_x_in_host, x_in_buf.data(), x_in_buf.size() * sizeof(float));
                    std::memcpy(scratch_->dit_t_sin_host, t_sin_buf.data(), t_sin_buf.size() * sizeof(float));
                    std::memcpy(scratch_->dit_dt_sin_host, dt_sin_buf.data(), dt_sin_buf.size() * sizeof(float));
                    ggml_backend_tensor_set(scratch_->dit_x_in, scratch_->dit_x_in_host, 0, x_in_buf.size() * sizeof(float));
                    ggml_backend_tensor_set(scratch_->dit_t_sin, scratch_->dit_t_sin_host, 0, t_sin_buf.size() * sizeof(float));
                    ggml_backend_tensor_set(scratch_->dit_dt_sin, scratch_->dit_dt_sin_host, 0, dt_sin_buf.size() * sizeof(float));
                } else {
                    ggml_backend_tensor_set(scratch_->dit_x_in, x_in_buf.data(), 0, x_in_buf.size() * sizeof(float));
                    ggml_backend_tensor_set(scratch_->dit_t_sin, t_sin_buf.data(), 0, t_sin_buf.size() * sizeof(float));
                    ggml_backend_tensor_set(scratch_->dit_dt_sin, dt_sin_buf.data(), 0, dt_sin_buf.size() * sizeof(float));
                }

                scratch_->dit_graph.executor->compute(*scratch_->dit_graph.ctx, scratch_->dit_graph.graph);
                if (!scratch_->is_cpu) {
                    scratch_->dit_graph.executor->synchronize();
                }

                float* v_out = scratch_->dit_v_out_host ? scratch_->dit_v_out_host : scratch_->fallback_dit_out.data();
                ggml_backend_tensor_get(scratch_->dit_graph.out, v_out, 0, static_cast<size_t>(2 * patch_elems) * sizeof(float));

                const float* v_pos = v_out;
                const float* v_neg = v_out + patch_elems;
                float st_star = 1.0f;
                if (params.use_cfg_zero_star) {
                    double dot_pn = 0.0;
                    double norm_nn = 0.0;
                    for (int k = 0; k < patch_elems; ++k) {
                        const double vp = v_pos[k];
                        const double vn = v_neg[k];
                        dot_pn += vp * vn;
                        norm_nn += vn * vn;
                    }
                    st_star = static_cast<float>(dot_pn / (norm_nn + 1e-8));
                }

                for (int k = 0; k < patch_elems; ++k) {
                    const float vn_scaled = v_neg[k] * st_star;
                    const float dphi = vn_scaled + params.cfg_value * (v_pos[k] - vn_scaled);
                    x_cur[static_cast<size_t>(k)] -= dt_cur * dphi;
                }
            }
            t_cur -= dt_cur;
            if (euler_step < n_t - 1) {
                dt_cur = t_cur - t_span[static_cast<size_t>(euler_step + 1)];
            }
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
        if (scratch_->ar_pred_feat_host && scratch_->ar_ctrl_host) {
            std::memcpy(scratch_->ar_pred_feat_host, x_cur.data(), static_cast<size_t>(patch_elems) * sizeof(float));
            scratch_->ar_ctrl_host[0] = pos_id;
            scratch_->ar_ctrl_host[1] = valid_len;
            ggml_backend_tensor_set(scratch_->ar_pred_feat, scratch_->ar_pred_feat_host, 0, static_cast<size_t>(patch_elems) * sizeof(float));
            ggml_backend_tensor_set(scratch_->ar_ctrl, scratch_->ar_ctrl_host, 0, 2 * sizeof(int32_t));
        } else {
            const int32_t ctrl[2] = {pos_id, valid_len};
            ggml_backend_tensor_set(scratch_->ar_pred_feat, x_cur.data(), 0, static_cast<size_t>(patch_elems) * sizeof(float));
            ggml_backend_tensor_set(scratch_->ar_ctrl, ctrl, 0, sizeof(ctrl));
        }

        scratch_->ar_graph.executor->compute(*scratch_->ar_graph.ctx, scratch_->ar_graph.graph);
        if (!scratch_->is_cpu) {
            scratch_->ar_graph.executor->synchronize();
        }

        float* ar_out = scratch_->ar_out_host ? scratch_->ar_out_host : scratch_->fallback_ar_out.data();
        ggml_backend_tensor_get(scratch_->ar_graph.out, ar_out, 0, step_state.size() * sizeof(float));
        std::memcpy(step_state.data(), ar_out, step_state.size() * sizeof(float));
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
