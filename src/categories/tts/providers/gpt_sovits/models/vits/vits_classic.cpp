#include "providers/gpt_sovits/models/vits/vits.h"
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <random>
#include <array>
#include <vector>

namespace gpt_sovits {
namespace {

tensor::Tensor conv1d_tc(nn::Conv1d& conv, const tensor::Tensor& x_tc) {
    return conv.forward(x_tc.transpose(0, 1).contiguous()).transpose(0, 1).contiguous();
}

} // namespace

tensor::Tensor VITSModelClassic::forward_from_latent(
    const tensor::Tensor& latent,
    const tensor::Tensor& speaker_embedding,
    VITSRunState& state
) {
    (void)state;
    tensor::Tensor ge = speaker_embedding.defined()
        ? speaker_embedding.reshape({1, speaker_embedding.numel()})
        : tensor::Tensor{};
    return generator->forward(latent, ge);
}

tensor::Tensor VITSModelClassic::forward(
    const tensor::Tensor& phone_ids,
    const tensor::Tensor& phone_lengths,
    const tensor::Tensor& word2ph,
    const tensor::Tensor& bert_features,
    const tensor::Tensor& prompt_semantics,
    const tensor::Tensor& refer_audio,
    VITSRunState& state,
    float speed
) {
    (void)phone_lengths;
    (void)word2ph;
    (void)bert_features;
    (void)state;
    tensor::Context& context = tensor::require_same_context(
        phone_ids, phone_lengths, word2ph, bert_features, prompt_semantics, refer_audio);
    ggml_context* ctx_graph = context.native_handle();
    if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-Classic] Entering forward..." << std::endl;
    EncodeResult res = encode_semantic_base(phone_ids, prompt_semantics, refer_audio);
    if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-Classic] encode_semantic_base completed successfully." << std::endl;
    tensor::Tensor y2 = res.y2;
    tensor::Tensor ge = res.ge;
    int T_y = res.T_y;

    if (!y2.defined()) {
        return {};
    }

    // Step 9: Speed scaling
    if (speed != 1.0f && speed > 0.0f) {
        int target_frames = static_cast<int>(T_y / speed) + 1;
        if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-Classic] Speed scaling: " << T_y << " -> " << target_frames << " frames" << std::endl;
        y2 = nn::F::interpolate_linear(y2, target_frames);
        if (!y2.defined()) {
            return {};
        }
        T_y = target_frames;
    }
    if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-Classic] Step 9 speed scaling done." << std::endl;

    // Step 10: proj - Conv1d(192, 384, 1) -> split to m_p (192) and logs (192)
    tensor::Tensor stats = conv1d_tc(semantic.output_projection, y2);
    std::vector<tensor::Tensor> parts = stats.chunk(2, -1);
    tensor::Tensor m_p = parts[0].contiguous();
    tensor::Tensor logs_p = parts[1].contiguous();
    if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-Classic] Step 10 proj done." << std::endl;

    // Step 11: Flow reverse (ResidualCouplingBlock)
    static const std::array<float, 192 * 192> flip_data = [] {
        std::array<float, 192 * 192> values{};
        for (int row = 0; row < 192; ++row) values[row * 192 + (191 - row)] = 1.0f;
        return values;
    }();

    auto flip_ch = [&](const tensor::Tensor& t) -> tensor::Tensor {
        tensor::Tensor P = context.constant<float>(
            "vits.flow.flip", {192, 192}, flip_data.data(), flip_data.size());
        ggml_tensor* out = ggml_cont(ctx_graph, ggml_mul_mat(ctx_graph, P.raw(), t.as_ggml_2d()));
        return tensor::Tensor::from_ggml(context, out, {T_y, 192});
    };

    float scale = noise_scale;
    if (const char* noise_scale_env = std::getenv("VITS_NOISE_SCALE")) {
        scale = std::strtof(noise_scale_env, nullptr);
    }
    std::random_device rd;
    uint32_t seed = rd();
    if (const char* seed_env = std::getenv("VITS_RANDOM_SEED")) {
        seed = static_cast<uint32_t>(std::strtoul(seed_env, nullptr, 10));
    }
    std::mt19937 noise_generator(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> noise_host(static_cast<size_t>(192) * T_y);
    for (float& value : noise_host) {
        value = normal(noise_generator) * scale;
    }
    tensor::Tensor noise = context.constant<float>(
        "vits.flow.noise", {T_y, 192}, noise_host);

    tensor::Tensor z = m_p + noise * logs_p.exp();
    for (int fi : {6, 4, 2, 0}) {
        z = flip_ch(z);
        if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-Classic] Flow " << fi << " starting..." << std::endl;
        z = flow.flows.at(std::to_string(fi)).forward(z, tensor::Tensor{}, ge);
        if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-Classic] Flow " << fi << " done." << std::endl;
    }
    z = z.contiguous();
    if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-Classic] Flow done. z: [" << z.size(1) << ", " << z.size(0) << "]" << std::endl;

    if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-Classic] Running generator..." << std::endl;
    tensor::Tensor synth = generator->forward(z, ge);
    if (GPT_SOVITS_DEBUG_ENABLED()) std::cout << "[VITS-Classic] Generator completed." << std::endl;
    return synth;
}

} // namespace gpt_sovits
