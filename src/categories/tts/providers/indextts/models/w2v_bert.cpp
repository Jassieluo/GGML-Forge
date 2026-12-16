#include "providers/indextts/models/w2v_bert.h"

#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace indextts {

ggml_tensor* W2VBertConvModule::forward(
    nn::Context& context,
    ggml_tensor* x,
    ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* h = ln.forward(context, x);                 // [1024, T]
    ggml_tensor* h_lc = ggml_cont(ctx, ggml_transpose(ctx, h)); // [T, 1024]
    h_lc = conv1d_lcn_forward(context, pw1, h_lc, backend); // [T, 2048]
    // GLU along ne[1] (channel dim): transpose to [2048, T], split halves -> [1024, T]
    ggml_tensor* h_cl = ggml_cont(ctx, ggml_transpose(ctx, h_lc)); // [2048, T]
    const int64_t T = h_cl->ne[1];
    ggml_tensor* a = ggml_view_2d(ctx, h_cl, hidden_size, T, h_cl->nb[1], 0);
    ggml_tensor* b = ggml_view_2d(ctx, h_cl, hidden_size, T, h_cl->nb[1],
                                  static_cast<size_t>(hidden_size) * sizeof(float));
    ggml_tensor* glu_cl = ggml_mul(ctx, a, ggml_sigmoid(ctx, b)); // [1024, T]
    ggml_tensor* glu_lc = ggml_cont(ctx, ggml_transpose(ctx, glu_cl)); // [T, 1024]

    h_lc = dw.forward(context, glu_lc, backend); // [T, 1024]
    h = ggml_cont(ctx, ggml_transpose(ctx, h_lc)); // [1024, T]
    h = dw_ln.forward(context, h);
    h = ggml_silu(ctx, h);
    h_lc = ggml_cont(ctx, ggml_transpose(ctx, h)); // [T, 1024]
    h_lc = conv1d_lcn_forward(context, pw2, h_lc, backend); // [T, 1024]
    return ggml_cont(ctx, ggml_transpose(ctx, h_lc)); // [1024, T]
}

ggml_tensor* W2VBertAttention::forward(
    nn::Context& context,
    ggml_tensor* x,
    ggml_tensor* rel_flat_idx,
    ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    const int64_t T = x->ne[1];
    const int H = cfg.num_heads;
    const int D = cfg.head_dim;
    const int R = cfg.left_max_pos + cfg.right_max_pos + 1; // 73
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

    ggml_tensor* q_proj = indextts_linear_forward(context, q, x); // [1024, T]
    ggml_tensor* k_proj = indextts_linear_forward(context, k, x);
    ggml_tensor* v_proj = indextts_linear_forward(context, v, x);

    // [D, H, T] -> permute(0, 2, 1, 3) -> [D, T, H]
    ggml_tensor* Q = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, q_proj, D, H, T), 0, 2, 1, 3));
    ggml_tensor* K = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, k_proj, D, H, T), 0, 2, 1, 3));
    ggml_tensor* V = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, v_proj, D, H, T), 0, 2, 1, 3));

    // Content scores: [T(k), T(q), H]
    ggml_tensor* scores = ggml_mul_mat(ctx, K, Q);

    // Asymmetric relative_key positional attention: QE = dist_emb @ Q -> [R=73, T(q), H]
    ggml_tensor* QE = ggml_mul_mat(ctx, dist_emb.tensor(), Q);
    ggml_tensor* QE_flat = ggml_reshape_2d(ctx, ggml_cont(ctx, QE), 1, R * T * H);
    ggml_tensor* rel_scores_flat = ggml_get_rows(ctx, QE_flat, rel_flat_idx); // [1, T*T*H]
    ggml_tensor* rel_scores = ggml_reshape_3d(ctx, rel_scores_flat, T, T, H);

    scores = ggml_scale(ctx, ggml_add(ctx, scores, rel_scores), inv_sqrt_d);
    ggml_tensor* probs = ggml_soft_max(ctx, scores);

    // Context: V [D, T(k), H] -> V_T [T(k), D, H], probs [T(k), T(q), H] -> mul_mat(V_T, probs) -> [D, T(q), H]
    ggml_tensor* V_t = ggml_cont(ctx, ggml_permute(ctx, V, 1, 0, 2, 3));
    ggml_tensor* attn_out = ggml_mul_mat(ctx, V_t, probs); // [D, T, H]
    attn_out = ggml_cont(ctx, ggml_permute(ctx, attn_out, 0, 2, 1, 3)); // [D, H, T]
    attn_out = ggml_reshape_2d(ctx, attn_out, H * D, T); // [1024, T]
    (void)backend;
    return indextts_linear_forward(context, out, attn_out);
}

ggml_tensor* W2VBertLayer::forward(
    nn::Context& context,
    ggml_tensor* x,
    ggml_tensor* rel_flat_idx,
    ggml_backend_t backend
) {
    ggml_context* ctx = context.native_handle();
    // 1. FFN1 (0.5x residual)
    ggml_tensor* f1 = ffn1.forward(context, ffn1_ln.forward(context, x));
    x = ggml_add(ctx, x, ggml_scale(ctx, f1, 0.5f));
    // 2. Self-Attention
    ggml_tensor* att = attn.forward(context, attn_ln.forward(context, x), rel_flat_idx, backend);
    x = ggml_add(ctx, x, att);
    // 3. Causal Conformer ConvModule
    x = ggml_add(ctx, x, conv.forward(context, x, backend));
    // 4. FFN2 (0.5x residual) + Final LayerNorm
    ggml_tensor* f2 = ffn2.forward(context, ffn2_ln.forward(context, x));
    x = ggml_add(ctx, x, ggml_scale(ctx, f2, 0.5f));
    return final_ln.forward(context, x);
}

IndexW2VBertModel::IndexW2VBertModel(const W2VBertConfig& cfg)
    : fp_ln(submodule<IndexLayerNorm>("fp_ln", cfg.norm_eps)), cfg_(cfg) {
    for (int i = 0; i < cfg_.num_layers; ++i) {
        layers.emplace_back(cfg_);
    }
}

bool IndexW2VBertModel::load(const std::string& gguf_path, ggml_backend_t backend) {
    if (!backend) return false;
    try {
        nn::io::GGUFSource source(gguf_path);
        auto loaded = nn::io::load_into(*this, source, backend);
        if (!loaded) {
            std::cerr << "[IndexTTS W2VBert] load failed: " << loaded.error << std::endl;
            return false;
        }
        weights_ = loaded.state;
        this->to(backend);
        backend_ = backend;
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[IndexTTS W2VBert] open failed: " << e.what() << std::endl;
        return false;
    }
}

std::vector<float> IndexW2VBertModel::encode(
    const float* features_160,
    int n_frames,
    ggml_backend_t backend,
    nn::Workspace* workspace
) const {
    if (!loaded_ || !features_160 || n_frames <= 0) return {};
    ggml_backend_t target = backend ? backend : backend_;

    // Precompute flat index table for asymmetric [-64, 8] relative_key attention:
    // QE has shape [R=73, T, H]. Target scores shape is [T(k), T(q), H].
    const int H = cfg_.num_heads;
    const int R = cfg_.left_max_pos + cfg_.right_max_pos + 1;
    std::vector<int32_t> flat_idx(static_cast<size_t>(n_frames) * n_frames * H);
    for (int h = 0; h < H; ++h) {
        for (int q = 0; q < n_frames; ++q) {
            for (int k = 0; k < n_frames; ++k) {
                const int d = std::clamp(k - q, -cfg_.left_max_pos, cfg_.right_max_pos) + cfg_.left_max_pos;
                const size_t dst = static_cast<size_t>(k) + static_cast<size_t>(n_frames) * (q + static_cast<size_t>(n_frames) * h);
                flat_idx[dst] = d + R * (q + n_frames * h);
            }
        }
    }

    nn::ComputePolicy policy = nn::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    nn::Context context(32 * 1024 * 1024, target);
    context.set_compute_policy(policy);
    ggml_context* ctx = context.native_handle();

    ggml_tensor* feat = context.constant<float>("w2v.feat", {cfg_.feat_in_dim, n_frames},
                                                nn::data::copy(features_160, static_cast<size_t>(n_frames) * cfg_.feat_in_dim));
    ggml_tensor* rel_idx = context.constant<int32_t>("w2v.rel_idx", {static_cast<int64_t>(flat_idx.size())},
                                                     nn::data::copy(flat_idx));

    auto* self = const_cast<IndexW2VBertModel*>(this);
    ggml_tensor* h = indextts_linear_forward(context, self->fp_proj, self->fp_ln.forward(context, feat));

    for (int i = 0; i < cfg_.num_layers; ++i) {
        h = self->layers[static_cast<size_t>(i)].forward(context, h, rel_idx, target);
    }

    // Normalize with precomputed (hidden - mean) / std
    ggml_tensor* mean_f32 = (self->sem_mean.tensor()->type == GGML_TYPE_F32)
        ? self->sem_mean.tensor()
        : ggml_cast(ctx, self->sem_mean.tensor(), GGML_TYPE_F32);
    ggml_tensor* std_f32 = (self->sem_std.tensor()->type == GGML_TYPE_F32)
        ? self->sem_std.tensor()
        : ggml_cast(ctx, self->sem_std.tensor(), GGML_TYPE_F32);
    h = ggml_div(ctx, ggml_sub(ctx, h, mean_f32), std_f32);

    ggml_cgraph* graph = context.build(h, 8192);
    nn::Workspace local_ws(target);
    nn::Workspace* ws = workspace ? workspace : &local_ws;
    nn::Executor executor(target, ws, policy);
    executor.prepare(context, graph);
    context.materialize();
    executor.compute(context, graph);
    executor.synchronize();

    std::vector<float> out(static_cast<size_t>(ggml_nelements(h)));
    ggml_backend_tensor_get(h, out.data(), 0, out.size() * sizeof(float));
    return out;
}

} // namespace indextts
