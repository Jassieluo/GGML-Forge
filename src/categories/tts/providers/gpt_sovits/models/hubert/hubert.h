#pragma once

#include "providers/gpt_sovits/models/debug.h"
#include "providers/gpt_sovits/models/model_profile.h"
#include "nn/nn.h"
#include "runtime/workspace.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <string>
#include <vector>

struct gguf_context;

namespace gpt_sovits {

struct HubertFeatureExtractor : public nn::Module {
    nn::InstanceNorm first_norm;
    std::vector<nn::Conv1d> layers;

    NN_MODULE(first_norm, layers)

    HubertFeatureExtractor() {
        first_norm.eps = 1e-5f;
        const int strides[7] = {5, 2, 2, 2, 2, 2, 2};
        layers.resize(7);
        for (int i = 0; i < 7; ++i) {
            layers[i].stride = strides[i];
        }
    }
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x);
};

struct HubertFeatureProjection : public nn::Module {
    nn::LayerNorm norm{1e-5f};
    nn::Linear projection;

    NN_MODULE(norm, projection)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x);
};

struct HubertPositionEncoder : public nn::Module {
    nn::Parameter weight = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::conv1d_weight);
    nn::Parameter bias = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::bias);

    NN_MODULE(weight, bias)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x);
};

// CNHuBERT Graph Builder
struct HubertModel : public nn::Module {
    HubertFeatureExtractor feature_extractor;
    HubertFeatureProjection feature_projection;
    HubertPositionEncoder position_encoder;
    nn::TransformerEncoder encoder{12, 12, 64, nn::ActivationType::GELU_ERF, 1e-5f, false};
    nn::LayerNorm encoder_ln{1e-5f};

    NN_MODULE(feature_extractor, feature_projection, position_encoder, encoder, encoder_ln)

    HubertModel() {
        for (nn::Conv1d& conv : feature_extractor.layers) {
            conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        }
        feature_projection.projection.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        position_encoder.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        for (size_t idx : {size_t{0}, size_t{1}, size_t{10}, size_t{11}}) {
            nn::TransformerEncoderLayer& layer = encoder.layers[idx];
            layer.self_attn.q_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
            layer.self_attn.k_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
            layer.self_attn.v_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
            layer.self_attn.out_proj.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
            layer.ffn.w1.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
            layer.ffn.w2.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        }
    }

    bool load(const std::string& path, ggml_backend_t backend);
    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& audio);
};

class HubertRunner {
public:
    HubertRunner(HubertModel& model, ggml_backend_t backend, runtime::Workspace* workspace = nullptr)
        : model_(model), backend_(backend), workspace_(workspace) {}
    ggml_tensor* forward(ggml_context* output_context, const float* audio, int audio_length);

private:
    HubertModel& model_;
    ggml_backend_t backend_ = nullptr;
    runtime::Workspace* workspace_ = nullptr;
};

} // namespace gpt_sovits
