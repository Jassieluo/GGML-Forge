#include "providers/gpt_sovits/models/hubert/hubert.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "io/gguf.h"
#include "io/load.h"
#include "nn/nn.h"
#include "ops/ops.h"
#include "runtime/executor.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <exception>
#include <memory>

namespace gpt_sovits {

bool HubertModel::load(const std::string& path, ggml_backend_t backend) {
    if (!backend) return false;
    std::unique_ptr<io::GGUFSource> source;
    try {
        source = std::make_unique<io::GGUFSource>(path);
    } catch (const std::exception& error) {
        std::cerr << "[HuBERT] " << error.what() << "\n";
        return false;
    }

    const gguf_context* metadata = source->metadata_context();
    const int64_t architecture_key = gguf_find_key(metadata, "general.architecture");
    const int64_t version_key = gguf_find_key(metadata, "gpt_sovits.version");
    if (architecture_key < 0 || gguf_get_kv_type(metadata, architecture_key) != GGUF_TYPE_STRING ||
        std::string(gguf_get_val_str(metadata, architecture_key)) != "gpt_sovits_hubert" ||
        version_key < 0 || gguf_get_kv_type(metadata, version_key) != GGUF_TYPE_STRING ||
        coarse_version_from_string(gguf_get_val_str(metadata, version_key)) == 0) {
        std::cerr << "[HuBERT] Invalid architecture or version metadata.\n";
        return false;
    }

    io::LoadResult loaded = io::load_into(*this, *source, backend);
    if (!loaded) {
        std::cerr << "[HuBERT] " << loaded.error << "\n";
        return false;
    }
    this->to(backend);
    return true;
}

tensor::Tensor HubertFeatureExtractor::forward(tensor::Context& context, const tensor::Tensor& audio) {
    nn::GELU gelu_erf(false);
    // Layer 0: Conv1D (kernel=10, stride=5, no-padding) -> [512, L0]
    tensor::Tensor x = layers[0].forward(context, audio);

    // Layer 0 GroupNorm (groups=512, channels=512) -> nn::InstanceNorm ([B, C, L])
    x = first_norm.forward(context, x.unsqueeze(0)).squeeze(0);
    x = gelu_erf.forward(context, x);

    // Layer 1 to 6: Conv1D + GELU
    for (int i = 1; i < 7; ++i) {
        x = gelu_erf.forward(context, layers[i].forward(context, x));
    }
    return x.transpose(0, 1).contiguous();
}

tensor::Tensor HubertFeatureProjection::forward(tensor::Context& context, const tensor::Tensor& x) {
    return projection(context, norm(context, x));
}

tensor::Tensor HubertPositionEncoder::forward(tensor::Context& context, const tensor::Tensor& x_proj) {
    const int64_t seq_len = x_proj.size(0);
    tensor::Tensor x_pos_input = x_proj.transpose(0, 1).contiguous().unsqueeze(0);
    ggml_tensor* pos_emb_raw = nn::F::detail::conv1d_no_transpose(
        context.native_handle(), x_pos_input.as_ggml_3d(), weight.tensor(), nullptr,
        1, 64, 1, 16, resolve_backend(context));
    if (!pos_emb_raw) {
        return {};
    }
    tensor::Tensor pos_emb = tensor::Tensor::from_ggml(
        context, pos_emb_raw, {1, 768, pos_emb_raw->ne[0]});
    pos_emb = pos_emb.slice(2, 0, seq_len).squeeze(0).transpose(0, 1).contiguous();
    tensor::Tensor b = tensor::Tensor::from_ggml(context, bias.tensor(), {1, 768});
    nn::GELU gelu_erf(false);
    return gelu_erf.forward(context, (pos_emb + b).contiguous());
}

tensor::Tensor HubertModel::forward(tensor::Context& context, const tensor::Tensor& audio) {
    tensor::Tensor x = feature_extractor.forward(context, audio);
    if (!x.defined()) return {};
    tensor::Tensor projected = feature_projection.forward(context, x);
    if (!projected.defined()) return {};
    tensor::Tensor position = position_encoder.forward(context, projected);
    if (!position.defined()) return {};
    tensor::Tensor hidden = encoder_ln(context, (projected + position).contiguous());
    return encoder(context, hidden);
}

struct ggml_tensor* HubertRunner::forward(struct ggml_context* ctx_graph, const float* audio_data, int audio_len) {
    if (audio_len == 0) {
        ggml_tensor* out = ggml_new_tensor_2d(ctx_graph, GGML_TYPE_F32, 768, 0);
        ggml_set_name(out, "hubert.output");
        return out;
    }

    const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(backend_);
    tensor::Context execution_context(backend_, policy);
    tensor::Tensor input_audio_tensor = execution_context.input<float>("hubert.audio", {1, audio_len});

    tensor::Tensor hidden_states = model_.forward(execution_context, input_audio_tensor);
    if (!hidden_states.defined()) {
        std::cerr << "[CNHuBERT] Positional convolution is unsupported by the selected backend.\n";
        return nullptr;
    }
    const int64_t seq_len = hidden_states.size(0);

    try {
        runtime::Executor executor(backend_, workspace_, policy);
        runtime::Graph graph = executor.build(execution_context, hidden_states);
        graph.set_input<float>(input_audio_tensor, audio_data, static_cast<size_t>(audio_len));
        graph.run();

        ggml_tensor* out_tensor = ggml_new_tensor_2d(ctx_graph, GGML_TYPE_F32, 768, seq_len);
        ggml_set_name(out_tensor, "hubert.output");
        graph.read_output<float>(
            hidden_states,
            static_cast<float*>(out_tensor->data),
            static_cast<size_t>(768) * static_cast<size_t>(seq_len));
        return out_tensor;
    } catch (const std::exception& error) {
        std::cerr << "[CNHuBERT] " << error.what() << "\n";
        return nullptr;
    }
}

} // namespace gpt_sovits
