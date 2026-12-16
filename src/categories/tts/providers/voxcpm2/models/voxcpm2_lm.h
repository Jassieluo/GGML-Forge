#pragma once

#include "providers/voxcpm2/models/common.h"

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

struct VoxCPMLocEnc : public nn::Module<VoxCPMLocEnc> {
    nn::Parameter& special_token = parameter("special_token", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));
    nn::Linear& in_proj = submodule<nn::Linear>("in_proj");
    MiniCPMBackbone& encoder = submodule<MiniCPMBackbone>("encoder");

    int hidden_dim = 1024;

    void configure(const VoxCPM2LMConfig& cfg);

    // Input: [feat_dim, patch_size, T]. Returns [hidden_dim, T] (CLS output at index 0).
    ggml_tensor* forward(
        nn::Context& context,
        ggml_tensor* audio_feats,
        ggml_tensor* pos_enc,
        ggml_tensor* freq_factors,
        ggml_backend_t selected_backend = nullptr);
};

struct TimestepEmbedding : public nn::Module<TimestepEmbedding> {
    nn::Linear& linear_1 = submodule<nn::Linear>("linear_1");
    nn::Linear& linear_2 = submodule<nn::Linear>("linear_2");

    ggml_tensor* forward(nn::Context& context, ggml_tensor* sample) {
        ggml_tensor* h = ggml_silu(context.native_handle(), linear_1.forward(context, sample));
        return linear_2.forward(context, h);
    }
};

struct VoxCPMLocDiTV2 : public nn::Module<VoxCPMLocDiTV2> {
    nn::Linear& in_proj = submodule<nn::Linear>("in_proj");
    nn::Linear& cond_proj = submodule<nn::Linear>("cond_proj");
    nn::Linear& out_proj = submodule<nn::Linear>("out_proj");
    TimestepEmbedding& time_mlp = submodule<TimestepEmbedding>("time_mlp");
    TimestepEmbedding& delta_time_mlp = submodule<TimestepEmbedding>("delta_time_mlp");
    MiniCPMBackbone& decoder = submodule<MiniCPMBackbone>("decoder");

    int hidden_dim = 1024;
    int patch_size = 4;

    void configure(const VoxCPM2LMConfig& cfg);

    // x_in: [feat_dim, patch_size, B=2]
    // mu_in: [hidden_dim, 2, B=2]
    // cond_in: [feat_dim, patch_size, B=2]
    // t_sin: [hidden_dim], dt_sin: [hidden_dim]
    // pos_11: [2 + 1 + 2*patch_size] I32
    ggml_tensor* forward(
        nn::Context& context,
        ggml_tensor* x_in,
        ggml_tensor* mu_in,
        ggml_tensor* cond_in,
        ggml_tensor* t_sin,
        ggml_tensor* dt_sin,
        ggml_tensor* pos_seq,
        ggml_tensor* freq_factors,
        ggml_backend_t selected_backend = nullptr);
};

struct ScalarQuantizationLayer : public nn::Module<ScalarQuantizationLayer> {
    nn::Linear& in_proj = submodule<nn::Linear>("in_proj");
    nn::Linear& out_proj = submodule<nn::Linear>("out_proj");
    float scale = 9.0f;

    ggml_tensor* forward(nn::Context& context, ggml_tensor* hidden) {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* h = ggml_tanh(ctx, in_proj.forward(context, hidden));
        h = ggml_round(ctx, ggml_scale(ctx, h, scale));
        h = ggml_scale(ctx, h, 1.0f / scale);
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

class VoxCPM2LMModel : public nn::Module<VoxCPM2LMModel> {
public:
    VoxCPM2LMConfig config;

    MiniCPMBackbone* base_lm = nullptr;
    MiniCPMBackbone* residual_lm = nullptr;
    VoxCPMLocEnc* feat_encoder = nullptr;
    VoxCPMLocDiTV2* feat_decoder = nullptr;
    ScalarQuantizationLayer* fsq_layer = nullptr;
    nn::Linear* enc_to_lm_proj = nullptr;
    nn::Linear* lm_to_dit_proj = nullptr;
    nn::Linear* res_to_dit_proj = nullptr;
    nn::Linear* fusion_concat_proj = nullptr;
    nn::Linear* stop_proj = nullptr;
    nn::Linear* stop_head = nullptr;

    VoxCPM2LMModel();
    explicit VoxCPM2LMModel(const VoxCPM2LMConfig& cfg);
    ~VoxCPM2LMModel() override;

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
        nn::Workspace* workspace = nullptr,
        const std::function<void(const float*, int, int)>& on_patch = nullptr);

private:
    struct TextEmbeddingStore;
    std::unique_ptr<TextEmbeddingStore> text_emb_store_;
    bool lookup_text_embeddings_f32(const std::vector<int32_t>& ids, std::vector<float>& out) const;

    struct DecodeScratch;
    std::unique_ptr<DecodeScratch> scratch_;
};

} // namespace voxcpm2
