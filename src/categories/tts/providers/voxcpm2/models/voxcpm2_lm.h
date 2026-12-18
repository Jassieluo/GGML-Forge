#pragma once

#include "providers/voxcpm2/models/common.h"
#include "runtime/workspace.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace voxcpm2 {

struct VoxCPM2LMConfig {
    // Base MiniCPM4 LM
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int num_layers = 28;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 128;
    int vocab_size = 73448;
    int max_position_embeddings = 32768;
    int orig_max_position_embeddings = 32768;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    std::vector<float> rope_short_factor; // [head_dim / 2], default all 1.0 if empty
    bool use_mup = false;
    float scale_emb = 12.0f;
    float scale_depth = 1.4f;

    // Residual Acoustic LM
    int residual_num_layers = 8;
    bool residual_no_rope = true;

    // Audio / Patch geometry
    int patch_size = 4;
    int feat_dim = 64;
    int fsq_latent_dim = 512;
    float fsq_scale = 9.0f;
    int max_length = 8192;

    // Local Encoder (VoxCPMLocEnc)
    int enc_hidden_dim = 1024;
    int enc_ffn_dim = 4096;
    int enc_num_heads = 16;
    int enc_num_layers = 12;
    int enc_head_dim = 128;

    // Local DiT (VoxCPMLocDiTV2) + CFM
    int dit_hidden_dim = 1024;
    int dit_ffn_dim = 4096;
    int dit_num_heads = 16;
    int dit_num_layers = 12;
    int dit_head_dim = 128;
    bool dit_mean_mode = false;
    float cfm_sigma_min = 1e-6f;
    float cfm_inference_cfg_rate = 2.0f;
};

struct VoxCPMLocEnc : public nn::Module {
    nn::Parameter special_token = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine);
    nn::Linear in_proj;
    MiniCPMBackbone encoder;

    int hidden_dim = 1024;

    NN_MODULE(special_token, in_proj, encoder)

    void configure(const VoxCPM2LMConfig& cfg);

    // Input: [T, patch_size, feat_dim]. Returns [T, hidden_dim] (CLS output at index 0).
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& audio_feats,
        const tensor::Tensor& pos_enc,
        const tensor::Tensor& freq_factors);
};

struct TimestepEmbedding : public nn::Module {
    nn::Linear linear_1;
    nn::Linear linear_2;

    NN_MODULE(linear_1, linear_2)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& sample) {
        const tensor::Tensor h = linear_1.forward(context, sample).silu();
        return linear_2.forward(context, h);
    }
};

struct VoxCPMLocDiTV2 : public nn::Module {
    nn::Linear in_proj;
    nn::Linear cond_proj;
    nn::Linear out_proj;
    TimestepEmbedding time_mlp;
    TimestepEmbedding delta_time_mlp;
    MiniCPMBackbone decoder;

    int hidden_dim = 1024;
    int patch_size = 4;

    NN_MODULE(in_proj, cond_proj, out_proj, time_mlp, delta_time_mlp, decoder)

    void configure(const VoxCPM2LMConfig& cfg);

    // x_in: [B=2, patch_size, feat_dim]
    // mu_in: [B=2, 2, hidden_dim]
    // cond_in: [B=2, patch_size, feat_dim]
    // t_sin: [hidden_dim], dt_sin: [hidden_dim]
    // pos_seq: [2 + 1 + 2*patch_size] I32
    tensor::Tensor forward(
        tensor::Context& context,
        const tensor::Tensor& x_in,
        const tensor::Tensor& mu_in,
        const tensor::Tensor& cond_in,
        const tensor::Tensor& t_sin,
        const tensor::Tensor& dt_sin,
        const tensor::Tensor& pos_seq,
        const tensor::Tensor& freq_factors);
};

struct ScalarQuantizationLayer : public nn::Module {
    nn::Linear in_proj;
    nn::Linear out_proj;
    float scale = 9.0f;

    NN_MODULE(in_proj, out_proj)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& hidden) {
        tensor::Tensor h = in_proj.forward(context, hidden).tanh() * scale;
        ggml_tensor* rounded = ggml_round(context.native_handle(), h.as_ggml_1d());
        h = tensor::Tensor::from_ggml(context, rounded, h.shape()) * (1.0f / scale);
        return out_proj.forward(context, h);
    }
};

struct VoxCPM2GenerationParams {
    int min_len = 2;
    int max_len = 2000;
    int inference_timesteps = 10;
    float cfg_value = 2.0f;
    float temperature = 1.0f;
    float sway_sampling_coef = 1.0f;
    bool use_cfg_zero_star = true;
    int streaming_prefix_len = 4;
    std::string dump_dir;
};

struct VoxCPM2Prompt {
    std::vector<int32_t> text_tokens; // [T]
    std::vector<float> text_mask;     // [T] (0 or 1)
    std::vector<float> audio_mask;    // [T] (0 or 1)
    std::vector<float> audio_feats;   // [T, patch_size, feat_dim]
    int seq_len = 0;
};

struct VoxCPM2GenerateResult {
    std::vector<float> latents; // [out_frames, feat_dim] (includes context_len prefix patches)
    int out_frames = 0;
    int generated_patches = 0;
    int context_patches = 0;
};

class VoxCPM2LMModel : public nn::Module {
public:
    VoxCPM2LMConfig config;

    MiniCPMBackbone base_lm;
    MiniCPMBackbone residual_lm;
    VoxCPMLocEnc feat_encoder;
    VoxCPMLocDiTV2 feat_decoder;
    ScalarQuantizationLayer fsq_layer;
    nn::Linear enc_to_lm_proj;
    nn::Linear lm_to_dit_proj;
    nn::Linear res_to_dit_proj;
    nn::Linear fusion_concat_proj;
    nn::Linear stop_proj;
    nn::Linear stop_head;

    NN_MODULE(
        base_lm,
        residual_lm,
        feat_encoder,
        feat_decoder,
        fsq_layer,
        enc_to_lm_proj,
        lm_to_dit_proj,
        res_to_dit_proj,
        fusion_concat_proj,
        stop_proj,
        stop_head)

    VoxCPM2LMModel();
    explicit VoxCPM2LMModel(const VoxCPM2LMConfig& cfg);
    ~VoxCPM2LMModel();

    void configure(const VoxCPM2LMConfig& cfg);
    bool load(const std::string& path, ggml_backend_t target_backend);

    // Build sinusoidal positional embedding matching VoxCPMLocDiT::SinusoidalPosEmb(t, dim, scale=1000).
    static void compute_sinusoidal_pos_emb(float value, int dim, float scale, std::vector<float>& out);

    // Build sway-sampled t_span [0..inference_timesteps] from 1 -> 0.
    static std::vector<float> build_t_span(int n_timesteps, float sway_sampling_coef);

    // Optional on_patch callback receives (patch_data [patch_size * feat_dim], patch_idx, context_patches).
    VoxCPM2GenerateResult generate(
        const VoxCPM2Prompt& prompt,
        const VoxCPM2GenerationParams& params,
        ggml_backend_t target_backend,
        std::mt19937_64& rng,
        runtime::Workspace* workspace = nullptr,
        const std::function<void(const float*, int, int)>& on_patch = nullptr);

private:
    nn::HostEmbeddingTable host_text_emb_;
    bool lookup_text_embeddings_f32(const std::vector<int32_t>& ids, std::vector<float>& out) const;

    struct DecodeScratch;
    std::unique_ptr<DecodeScratch> scratch_;
};

} // namespace voxcpm2
