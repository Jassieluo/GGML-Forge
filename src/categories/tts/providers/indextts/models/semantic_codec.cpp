#include "providers/indextts/models/semantic_codec.h"

#include "gguf.h"
#include "io/gguf.h"
#include "io/load.h"
#include "nn/functional/interpolation.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/policy.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <span>

namespace indextts {

IndexSemanticCodecModel::IndexSemanticCodecModel(const SemanticCodecConfig& cfg)
    : cfg_(cfg) {
    vq_op.stride = 1; vq_op.padding = 0;
    dec_emb.stride = 1; dec_emb.padding = 3;
    dec_n.eps = 1e-6f;
    dec_b.reserve(static_cast<size_t>(std::max(0, cfg_.vocos_num_layers)));
    for (int i = 0; i < cfg_.vocos_num_layers; ++i) {
        dec_b.emplace_back(cfg_.vocos_dim, 1e-6f);
    }
    dec_fn.eps = 1e-6f;
    up.stride = 1; up.padding = 1;
}

bool IndexSemanticCodecModel::load(const std::string& gguf_path, ggml_backend_t backend) {
    if (!backend) return false;
    try {
        io::GGUFSource source(gguf_path);
        const io::LoadResult loaded = io::load_into(*this, source, backend);
        if (!loaded) {
            std::cerr << "[IndexTTS Codec] load_into failed: " << loaded.error << std::endl;
            return false;
        }
        this->set_backend(backend);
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
    runtime::Workspace* workspace
) const {
    if (!loaded_ || !codes || n_codes <= 0) return {};
    ggml_backend_t target = backend ? backend : backend_;

    std::vector<int32_t> clamped(static_cast<size_t>(n_codes));
    for (int i = 0; i < n_codes; ++i) {
        clamped[static_cast<size_t>(i)] = std::clamp(codes[i], 0, cfg_.codebook_size - 1);
    }

    runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    tensor::Context context(target, policy);
    tensor::Context::BackendGuard guard = context.use_backend(target);

    IndexSemanticCodecModel* self = const_cast<IndexSemanticCodecModel*>(this);
    const tensor::Tensor ids = context.constant<int32_t>(
        "codec.ids", {n_codes}, std::span<const int32_t>(clamped));
    ggml_tensor* emb_raw = ggml_get_rows(
        context.native_handle(), self->vq_cb.tensor(), ids.as_ggml_1d()); // GGML [8, T]
    const tensor::Tensor emb = tensor::Tensor::from_ggml(
        context, emb_raw, {n_codes, cfg_.codebook_dim});

    // Transpose [T, 8] -> [8, T] for Conv1d out_project -> [1024, T]
    const tensor::Tensor emb_cl = emb.transpose(0, 1).contiguous();
    const tensor::Tensor q_cl = self->vq_op.forward(context, emb_cl);    // [1024, T]

    // VocosBackbone
    tensor::Tensor h_cl = self->dec_emb.forward(context, q_cl);          // [384, T]
    tensor::Tensor h_td = h_cl.transpose(0, 1).contiguous();             // [T, 384]
    h_td = self->dec_n.forward(context, h_td);
    for (size_t i = 0; i < self->dec_b.size(); ++i) {
        h_td = self->dec_b[i].forward(context, h_td);
    }
    h_td = self->dec_fn.forward(context, h_td);
    h_td = self->dec_proj.forward(context, h_td);                        // [T, 1024]

    // 2x nearest upsample along T + Conv1d(k=3, p=1)
    const tensor::Tensor up_td = nn::functional::interpolate_nearest_2x(context, h_td); // [2*T, 1024]
    const tensor::Tensor up_cl = self->up.forward(context, up_td.transpose(0, 1).contiguous()); // [1024, 2*T]
    const tensor::Tensor out = up_cl.transpose(0, 1).contiguous();       // [2*T, 1024]

    runtime::Executor executor(target, workspace, policy);
    runtime::Graph graph = executor.build(context, out);
    graph.run();
    return graph.read_output<float>(out);
}

} // namespace indextts
