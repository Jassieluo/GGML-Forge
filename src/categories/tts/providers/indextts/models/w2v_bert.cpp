#include "providers/indextts/models/w2v_bert.h"

#include "gguf.h"
#include "io/gguf.h"
#include "io/load.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/policy.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <span>

namespace indextts {

tensor::Tensor W2VBertConvModule::forward(
    tensor::Context& context,
    const tensor::Tensor& x
) {
    tensor::Tensor h = ln.forward(context, x);                 // [T, 1024]
    const tensor::Tensor h_cl = pw1.forward(context, h.transpose(0, 1).contiguous()); // [2048, T]
    const tensor::Tensor h_td = h_cl.transpose(0, 1).contiguous(); // [T, 2048]
    const tensor::Tensor a = h_td.slice(1, 0, hidden_size).contiguous();
    const tensor::Tensor b = h_td.slice(1, hidden_size, hidden_size * 2).contiguous();
    const tensor::Tensor glu = a * b.sigmoid();                // [T, 1024]

    tensor::Tensor dw_td = dw.forward(context, glu.transpose(0, 1).contiguous())
                             .transpose(0, 1)
                             .contiguous();                    // [T, 1024]
    dw_td = dw_ln.forward(context, dw_td).silu();
    return pw2.forward(context, dw_td.transpose(0, 1).contiguous())
              .transpose(0, 1)
              .contiguous();                                   // [T, 1024]
}

tensor::Tensor W2VBertAttention::forward(
    tensor::Context& context,
    const tensor::Tensor& x,
    const tensor::Tensor& rel_flat_idx
) {
    ggml_context* ctx = context.native_handle();
    const int64_t T = x.size(0);
    const int H = cfg.num_heads;
    const int D = cfg.head_dim;
    const int R = cfg.left_max_pos + cfg.right_max_pos + 1; // 73
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

    const tensor::Tensor Q_t = q.forward(context, x).reshape({T, H, D}).permute({1, 0, 2}).contiguous();
    const tensor::Tensor K_t = k.forward(context, x).reshape({T, H, D}).permute({1, 0, 2}).contiguous();
    const tensor::Tensor V_t_in = v.forward(context, x).reshape({T, H, D}).permute({1, 0, 2}).contiguous();

    ggml_tensor* Q = Q_t.as_ggml_3d();
    ggml_tensor* K = K_t.as_ggml_3d();
    ggml_tensor* V = V_t_in.as_ggml_3d();

    // Content scores: [T(k), T(q), H]
    ggml_tensor* scores = ggml_mul_mat(ctx, K, Q);

    // Asymmetric relative_key positional attention: QE = dist_emb @ Q -> [R=73, T(q), H]
    ggml_tensor* QE = ggml_mul_mat(ctx, dist_emb.tensor(), Q);
    ggml_tensor* QE_flat = ggml_reshape_2d(ctx, ggml_cont(ctx, QE), 1, R * T * H);
    ggml_tensor* rel_scores_flat = ggml_get_rows(ctx, QE_flat, rel_flat_idx.as_ggml_1d()); // [1, T*T*H]
    ggml_tensor* rel_scores = ggml_reshape_3d(ctx, rel_scores_flat, T, T, H);

    scores = ggml_scale(ctx, ggml_add(ctx, scores, rel_scores), inv_sqrt_d);
    ggml_tensor* probs = ggml_soft_max(ctx, scores);

    // Context: V [D, T(k), H] -> V_T [T(k), D, H], probs [T(k), T(q), H] -> mul_mat(V_T, probs) -> [D, T(q), H]
    ggml_tensor* V_t = ggml_cont(ctx, ggml_permute(ctx, V, 1, 0, 2, 3));
    ggml_tensor* attn_raw = ggml_mul_mat(ctx, V_t, probs); // GGML [D, T, H] -> PyTorch [H, T, D]
    const tensor::Tensor attn_out = tensor::Tensor::from_ggml(context, attn_raw, {H, T, D})
                                        .permute({1, 0, 2})
                                        .contiguous()
                                        .reshape({T, static_cast<int64_t>(H) * D});
    return out.forward(context, attn_out);
}

tensor::Tensor W2VBertLayer::forward(
    tensor::Context& context,
    const tensor::Tensor& x_in,
    const tensor::Tensor& rel_flat_idx
) {
    // 1. FFN1 (0.5x residual)
    const tensor::Tensor f1 = ffn1.forward(context, ffn1_ln.forward(context, x_in));
    tensor::Tensor x = x_in + f1 * 0.5f;
    // 2. Self-Attention
    const tensor::Tensor att = attn.forward(context, attn_ln.forward(context, x), rel_flat_idx);
    x = x + att;
    // 3. Causal Conformer ConvModule
    x = x + conv.forward(context, x);
    // 4. FFN2 (0.5x residual) + Final LayerNorm
    const tensor::Tensor f2 = ffn2.forward(context, ffn2_ln.forward(context, x));
    x = x + f2 * 0.5f;
    return final_ln.forward(context, x);
}

IndexW2VBertModel::IndexW2VBertModel(const W2VBertConfig& cfg)
    : fp_ln(cfg.norm_eps), cfg_(cfg) {
    layers.reserve(static_cast<size_t>(std::max(0, cfg_.num_layers)));
    for (int i = 0; i < cfg_.num_layers; ++i) {
        layers.emplace_back(cfg_);
    }
}

bool IndexW2VBertModel::load(const std::string& gguf_path, ggml_backend_t backend) {
    if (!backend) return false;
    try {
        io::GGUFSource source(gguf_path);
        const io::LoadResult loaded = io::load_into(*this, source, backend);
        if (!loaded) {
            std::cerr << "[IndexTTS W2VBert] load failed: " << loaded.error << std::endl;
            return false;
        }
        this->set_backend(backend);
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
    runtime::Workspace* workspace
) const {
    if (!loaded_ || !features_160 || n_frames <= 0) return {};
    ggml_backend_t target = backend ? backend : backend_;

    // Precompute flat index table for asymmetric [-64, 8] relative_key attention:
    // QE has shape [R=73, T, H]. Target scores shape is [T(k), T(q), H].
    const int H = cfg_.num_heads;
    const int R = cfg_.left_max_pos + cfg_.right_max_pos + 1;
    std::vector<int32_t> flat_idx(static_cast<size_t>(n_frames) * n_frames * H);
    for (int h = 0; h < H; ++h) {
        for (int q_idx = 0; q_idx < n_frames; ++q_idx) {
            for (int k_idx = 0; k_idx < n_frames; ++k_idx) {
                const int d = std::clamp(k_idx - q_idx, -cfg_.left_max_pos, cfg_.right_max_pos) + cfg_.left_max_pos;
                const size_t dst = static_cast<size_t>(k_idx) +
                    static_cast<size_t>(n_frames) * (q_idx + static_cast<size_t>(n_frames) * h);
                flat_idx[dst] = d + R * (q_idx + n_frames * h);
            }
        }
    }

    runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    tensor::Context context(target, policy);
    tensor::Context::BackendGuard guard = context.use_backend(target);

    const tensor::Tensor feat = context.constant<float>(
        "w2v.feat", {n_frames, cfg_.feat_in_dim},
        std::span<const float>(features_160, static_cast<size_t>(n_frames) * cfg_.feat_in_dim));
    const tensor::Tensor rel_idx = context.constant<int32_t>(
        "w2v.rel_idx", {static_cast<int64_t>(flat_idx.size())},
        std::span<const int32_t>(flat_idx));

    IndexW2VBertModel* self = const_cast<IndexW2VBertModel*>(this);
    tensor::Tensor h = self->fp_proj.forward(context, self->fp_ln.forward(context, feat));

    for (int i = 0; i < cfg_.num_layers; ++i) {
        h = self->layers[static_cast<size_t>(i)].forward(context, h, rel_idx);
    }

    // Normalize with precomputed (hidden - mean) / std
    ggml_context* ctx = context.native_handle();
    ggml_tensor* mean_f32 = (self->sem_mean.tensor()->type == GGML_TYPE_F32)
        ? self->sem_mean.tensor()
        : ggml_cast(ctx, self->sem_mean.tensor(), GGML_TYPE_F32);
    ggml_tensor* std_f32 = (self->sem_std.tensor()->type == GGML_TYPE_F32)
        ? self->sem_std.tensor()
        : ggml_cast(ctx, self->sem_std.tensor(), GGML_TYPE_F32);
    ggml_tensor* norm_raw = ggml_div(ctx, ggml_sub(ctx, h.as_ggml_2d(), mean_f32), std_f32);
    const tensor::Tensor out = tensor::Tensor::from_ggml(context, norm_raw, h.shape());

    runtime::Executor executor(target, workspace, policy);
    runtime::Graph graph = executor.build(context, out);
    graph.run();
    return graph.read_output<float>(out);
}

} // namespace indextts
