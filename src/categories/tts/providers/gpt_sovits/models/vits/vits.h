#pragma once

#include "providers/gpt_sovits/models/model_profile.h"
#include "providers/gpt_sovits/models/vits/cfm_modules.h"
#include "providers/gpt_sovits/models/debug.h"
#include "nn/nn.h"
#include "providers/gpt_sovits/models/vits/encoder.h"
#include "providers/gpt_sovits/models/vits/conditioning.h"
#include "providers/gpt_sovits/models/vits/generator.h"
#include "runtime/workspace.h"
#include "tensor/context.h"
#include "tensor/tensor.h"
#include "gguf.h"
#include <cmath>
#include <memory>
#include <optional>
#include <random>
#include <type_traits>
#include <vector>
#include <string>
#include <unordered_map>

namespace gpt_sovits {

struct VITSModel;

struct DBCacheConfig {
    std::string mode = "off"; // "off", "auto", "f4", "f8", "f16"
    int fn_override = -1;     // >= 0 overrides mode
    float threshold = 0.02f;
    int warmup = 8;
    int downsample = 4;
    int warmup_interval = 1;
    int max_cached = -1;
    int max_cont = -1;
    float max_accum = 0.0f;
    bool fd_ignore_prompt = false;
    bool trace = false;
    bool force = false;

    int resolve_fn(int depth, int steps) const;
    static DBCacheConfig from_env();
};

struct DBCacheBranchState {
    bool valid = false;
    int hits = 0;
    int misses = 0;
    int cached_steps = 0;
    int cont = 0;
    float acc = 0.0f;
    float last_fd = 0.0f;

    bool can_cache(int step, float fd, const DBCacheConfig& cfg);
    void record_miss();
};

struct VITSRunState {
    std::vector<float> prompt_mel;
    std::vector<float> prompt_features;
};

class WN : public nn::Module {
public:
    int hidden_channels = 0;
    int kernel_size = 0;
    int dilation_rate = 0;
    int n_layers = 0;

    std::vector<nn::Conv1d> in_layers;
    std::vector<nn::Conv1d> res_skip_layers;
    nn::Conv1d cond_layer;

    NN_MODULE(in_layers, res_skip_layers, cond_layer)

    WN() = default;
    WN(int hidden_channels, int kernel_size, int dilation_rate, int n_layers)
        : hidden_channels(hidden_channels), kernel_size(kernel_size), dilation_rate(dilation_rate), n_layers(n_layers) {
        in_layers.resize(static_cast<size_t>(n_layers));
        res_skip_layers.resize(static_cast<size_t>(n_layers));
        for (int i = 0; i < n_layers; ++i) {
            int dilation = static_cast<int>(std::pow(static_cast<float>(dilation_rate), i));
            int padding = static_cast<int>((kernel_size * dilation - dilation) / 2);

            nn::Conv1d& in_conv = in_layers[static_cast<size_t>(i)];
            in_conv.padding = padding;
            in_conv.dilation = dilation;
        }
    }

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& x_mask,
        const tensor::Tensor& g);
};

class ResidualCouplingLayer : public nn::Module {
public:
    WN wn;
    nn::Conv1d pre;
    nn::Conv1d post;
    bool reverse = false;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("enc", self.wn);
        fn("pre", self.pre);
        fn("post", self.post);
    }

    ResidualCouplingLayer() = default;

    ResidualCouplingLayer(int channels, int hidden_channels, int kernel_size, int dilation_rate, int n_layers, bool reverse)
        : wn(hidden_channels, kernel_size, dilation_rate, n_layers),
          reverse(reverse) {
        (void)channels;
    }

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& x_mask,
        const tensor::Tensor& g);
};

class WNEncoder : public nn::Module {
public:
    WN wn;
    nn::Conv1d pre;
    nn::Conv1d proj;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("enc", self.wn);
        fn("pre", self.pre);
        fn("proj", self.proj);
    }

    WNEncoder() = default;

    WNEncoder(int in_channels, int out_channels, int hidden_channels, int kernel_size, int dilation_rate, int n_layers)
        : wn(hidden_channels, kernel_size, dilation_rate, n_layers) {
        (void)in_channels;
        (void)out_channels;
    }

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x,
        const tensor::Tensor& g);
};

struct SemanticStack : public nn::Module {
    nn::Conv1d ssl_projection;
    nn::Conv1d output_projection;
    nn::Embedding text_embedding;
    vits::Encoder ssl_encoder{3, 2, 96};
    vits::Encoder text_encoder{6, 2, 96};
    vits::MRTE mrte;
    vits::Encoder output_encoder{3, 2, 96};

    NN_MODULE(
        ssl_projection, output_projection, text_embedding,
        ssl_encoder, text_encoder, mrte, output_encoder)
};

struct QuantizerStack : public nn::Module {
    nn::Embedding codebook;

    NN_MODULE(codebook)
};

struct SpeakerStack : public nn::Module {
    nn::Linear projection;
    nn::PReLU activation;
    nn::Linear output_projection;

    NN_MODULE(projection, activation, output_projection)
};

// SoVITS VITS Generator Graph Builder Base Class
struct VITSModel : public nn::Module {
    SemanticStack semantic;
    QuantizerStack quantizer;
    nn::Conv1d prompt_ssl_projection;
    vits::ReferenceEncoder reference_encoder;
    std::optional<vits::Generator> generator;
    std::optional<SpeakerStack> speaker;

    int cfm_steps = 0;
    float cfm_cfg_rate = -1.0f; // < 0 uses profile.default_cfg_rate
    float noise_scale = 0.5f;
    DBCacheConfig dbcache;
    bool has_dbcache_override = false;

    ModelProfile profile;
    std::string model_fingerprint;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn);

    bool read_metadata(const struct gguf_context* ctx_gguf, const std::string& exact_version);
    struct EncodeResult {
        tensor::Tensor y2;
        tensor::Tensor ge;
        tensor::Tensor ge_512;
        int T_y = 0;
    };

    EncodeResult encode_semantic_base(
        tensor::Context& context,
        const tensor::Tensor& phone_ids,
        const tensor::Tensor& prompt_semantics,
        const tensor::Tensor& refer_audio
    );

    bool load(const std::string& path, ggml_backend_t backend);
    bool configure_modules();

    static std::unique_ptr<VITSModel> create(const std::string& path);
    static std::unique_ptr<VITSModel> create_for_version(const std::string& version);

    virtual tensor::Tensor forward_from_latent(
        tensor::Context& context,
        const tensor::Tensor& latent,
        const tensor::Tensor& speaker_embedding,
        VITSRunState& state
    ) = 0;

    virtual tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& phone_ids,
        const tensor::Tensor& phone_lengths,
        const tensor::Tensor& word2ph,
        const tensor::Tensor& bert_features,
        const tensor::Tensor& prompt_semantics,
        const tensor::Tensor& refer_audio,
        VITSRunState& state,
        float speed
    ) = 0;

    tensor::Tensor compute_speaker_embedding(
        tensor::Context& context,
        const tensor::Tensor& mel_spec,
        const tensor::Tensor& sv_emb
    );

    void refresh_profile();

    virtual ~VITSModel() = default;
};

// VITS Classic Generator (V1 / V2 / V2Pro)
struct ClassicFlowStack : public nn::Module {
    nn::ModuleDict<ResidualCouplingLayer> flows;

    NN_MODULE(flows)
};

struct VITSModelClassic : public VITSModel {
    ClassicFlowStack flow;

    VITSModelClassic() {
        for (int i = 0; i < 4; ++i) {
            int flow_index = i * 2;
            flow.flows.emplace(std::to_string(flow_index), 192, 192, 5, 1, 4, true);
        }
    }

    tensor::Tensor forward_from_latent(
        tensor::Context& context,
        const tensor::Tensor& latent,
        const tensor::Tensor& speaker_embedding,
        VITSRunState& state
    ) override;

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& phone_ids,
        const tensor::Tensor& phone_lengths,
        const tensor::Tensor& word2ph,
        const tensor::Tensor& bert_features,
        const tensor::Tensor& prompt_semantics,
        const tensor::Tensor& refer_audio,
        VITSRunState& state,
        float speed
    ) override;
};

struct FlowMatchingInputs {
    tensor::Tensor x;
    tensor::Tensor prompt_x;
    tensor::Tensor prompt_mask;
    tensor::Tensor pos_tensor;
};

// VITS Flow Matching / DiT Generator (V3 / V4 / V5)
struct VITSModelCFM : public VITSModel {
    nn::Conv1d bridge_projection;
    WNEncoder wns1{512, 512, 512, 5, 1, 8};
    vits::FlowMatchingEstimator estimator;

    explicit VITSModelCFM(bool use_step_embedding = true)
        : estimator(use_step_embedding) {}

    tensor::Tensor forward_from_latent(
        tensor::Context& context,
        const tensor::Tensor& latent,
        const tensor::Tensor& speaker_embedding,
        VITSRunState& state
    ) override;

    tensor::Tensor condition_features(
        tensor::Context& context,
        const tensor::Tensor& semantic_features,
        const tensor::Tensor& speaker_embedding);

    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& phone_ids,
        const tensor::Tensor& phone_lengths,
        const tensor::Tensor& word2ph,
        const tensor::Tensor& bert_features,
        const tensor::Tensor& prompt_semantics,
        const tensor::Tensor& refer_audio,
        VITSRunState& state,
        float speed
    ) override;

    bool synthesize_staged(
        const std::vector<int32_t>& target_phone_ids,
        const std::vector<int32_t>& pred_semantics,
        const std::vector<float>& speaker_embedding,
        VITSRunState& state,
        float speed,
        ggml_backend_t backend,
        runtime::Workspace* workspace,
        std::vector<float>& out_audio
    );

private:
    FlowMatchingInputs prepare_inputs(
        tensor::Context& context,
        int T_mel,
        int cur_len,
        int prompt_len,
        const tensor::Tensor& prompt_mel_tensor,
        std::mt19937& gen);
    tensor::Tensor integrate(
        tensor::Context& context,
        const FlowMatchingInputs& inputs,
        const tensor::Tensor& text_embed);
};

template <typename Self, typename Fn>
void VITSModel::_nn_visit_fields(this Self& self, Fn&& fn) {
    fn("semantic", self.semantic);
    fn("quantizer", self.quantizer);
    fn("prompt_ssl_projection", self.prompt_ssl_projection);
    fn("reference_encoder", self.reference_encoder);
    fn("generator", self.generator);
    fn("speaker", self.speaker);

    using BasePtr = std::conditional_t<
        std::is_const_v<std::remove_reference_t<Self>>,
        const VITSModel*,
        VITSModel*>;
    using ClassicPtr = std::conditional_t<
        std::is_const_v<std::remove_reference_t<Self>>,
        const VITSModelClassic*,
        VITSModelClassic*>;
    using CfmPtr = std::conditional_t<
        std::is_const_v<std::remove_reference_t<Self>>,
        const VITSModelCFM*,
        VITSModelCFM*>;

    BasePtr base = &self;
    if (ClassicPtr classic = dynamic_cast<ClassicPtr>(base)) {
        fn("flow", classic->flow);
    } else if (CfmPtr cfm = dynamic_cast<CfmPtr>(base)) {
        fn("bridge_projection", cfm->bridge_projection);
        fn("wns1", cfm->wns1);
        fn("estimator", cfm->estimator);
    }
}

} // namespace gpt_sovits
