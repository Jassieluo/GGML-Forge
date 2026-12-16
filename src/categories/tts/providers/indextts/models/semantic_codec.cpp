#include "providers/indextts/models/semantic_codec.h"

#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"

#include <algorithm>
#include <cstring>
#include <iostream>

namespace indextts {

IndexSemanticCodecModel::IndexSemanticCodecModel(const SemanticCodecConfig& cfg)
    : cfg_(cfg) {
    vq_op.stride = 1; vq_op.padding = 0;
    dec_emb.stride = 1; dec_emb.padding = 3;
    dec_n.eps = 1e-6f;
    for (int i = 0; i < cfg_.vocos_num_layers; ++i) {
        dec_b.emplace_back(cfg_.vocos_dim, 1e-6f);
    }
    dec_fn.eps = 1e-6f;
    up.stride = 1; up.padding = 1;
}

bool IndexSemanticCodecModel::load(const std::string& gguf_path, ggml_backend_t backend) {
    if (!backend) return false;
    try {
        nn::io::GGUFSource source(gguf_path);
        auto loaded = nn::io::load_into(*this, source, backend);
        if (!loaded) {
            std::cerr << "[IndexTTS Codec] load_into failed: " << loaded.error << std::endl;
            return false;
        }
        weights_ = loaded.state;
        this->to(backend);
        backend_ = backend;
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[IndexTTS Codec] load exception: " << e.what() << std::endl;
        return false;
    }
}

std::vector<float> IndexSemanticCodecModel::decode(
    const int32_t* codes,
    int n_codes,
    ggml_backend_t backend,
    nn::Workspace* workspace
) const {
    if (!loaded_ || !codes || n_codes <= 0) return {};
    ggml_backend_t target = backend ? backend : backend_;

    std::vector<int32_t> clamped(static_cast<size_t>(n_codes));
    for (int i = 0; i < n_codes; ++i) {
        clamped[static_cast<size_t>(i)] = std::clamp(codes[i], 0, cfg_.codebook_size - 1);
    }

    nn::ComputePolicy policy = nn::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    nn::Context context(32 * 1024 * 1024);
    context.set_compute_policy(policy);
    ggml_context* ctx = context.native_handle();

    auto* self = const_cast<IndexSemanticCodecModel*>(this);
    ggml_tensor* ids = context.constant<int32_t>(
        "codec.ids", {n_codes}, nn::data::copy(clamped));
    ggml_tensor* emb = ggml_get_rows(ctx, self->vq_cb.tensor(), ids); // [8, T]

    // Transpose [8, T] -> [T, 8] for Conv1d out_project -> [T, 1024]
    ggml_tensor* emb_lc = ggml_cont(ctx, ggml_transpose(ctx, emb));
    ggml_tensor* q_lc = conv1d_lcn_forward(context, self->vq_op, emb_lc, target); // [T, 1024]

    // VocosBackbone
    ggml_tensor* h_lc = conv1d_lcn_forward(context, self->dec_emb, q_lc, target); // [T, 384]
    ggml_tensor* h_cl = ggml_cont(ctx, ggml_transpose(ctx, h_lc)); // [384, T]
    h_cl = self->dec_n.forward(context, h_cl, target);
    for (size_t i = 0; i < self->dec_b.size(); ++i) {
        h_cl = self->dec_b[i].forward(context, h_cl, target);
    }
    h_cl = self->dec_fn.forward(context, h_cl, target);
    h_cl = indextts_linear_forward(context, self->dec_proj, h_cl); // [1024, T]

    // 2x nearest upsample along length (ne[1]) + Conv1d(k=3, p=1)
    ggml_tensor* up_cl = nn::functional::interpolate_nearest_2x(ctx, h_cl); // [1024, 2*T]
    ggml_tensor* up_lc = conv1d_lcn_forward(context, self->up, ggml_cont(ctx, ggml_transpose(ctx, up_cl)), target); // [2*T, 1024]
    ggml_tensor* out = ggml_cont(ctx, ggml_transpose(ctx, up_lc)); // [1024, 2*T]

    ggml_cgraph* graph = context.build(out, 4096);
    nn::Workspace local_ws(target);
    nn::Workspace* ws = workspace ? workspace : &local_ws;
    nn::Executor executor(target, ws, policy);
    executor.prepare(context, graph);
    context.materialize();
    executor.compute(context, graph);
    executor.synchronize();

    std::vector<float> res(static_cast<size_t>(ggml_nelements(out)));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
    return res;
}

} // namespace indextts
