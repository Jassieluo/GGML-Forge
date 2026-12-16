#include "providers/indextts/models/bigvgan.h"

#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"

#include <iostream>

namespace indextts {

IndexBigVGANModel::IndexBigVGANModel() {
    conv_pre.stride = 1;
    conv_pre.padding = 3;
    conv_pre.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

    for (size_t s = 0; s < kUpRates.size(); ++s) {
        auto& up = ups.emplace_back();
        up.stride = kUpRates[s];
        up.padding = (kUpKernels[s] - kUpRates[s]) / 2;
        up.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        for (int k : kResKernels) {
            auto& rb = resblocks.emplace_back(k);
            if (s >= 1) {
                rb.for_each_parameter([](std::string_view, nn::Parameter& param) {
                    if (param.spec().usage == nn::Parameter::Usage::conv1d_weight) {
                        param.set_sensitivity(nn::Parameter::Sensitivity::high);
                    }
                });
            }
        }
    }

    conv_post.stride = 1;
    conv_post.padding = 3;
    conv_post.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

bool IndexBigVGANModel::load(const std::string& gguf_path, ggml_backend_t backend) {
    if (!backend) return false;
    try {
        nn::io::GGUFSource source(gguf_path);
        auto loaded = nn::io::load_into(*this, source, backend);
        if (!loaded) {
            std::cerr << "[IndexTTS BigVGAN] load_into failed: " << loaded.error << std::endl;
            return false;
        }
        weights_ = loaded.state;
        this->to(backend);
        backend_ = backend;
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[IndexTTS BigVGAN] load exception: " << e.what() << std::endl;
        return false;
    }
}

std::vector<float> IndexBigVGANModel::decode(
    const float* mel_80,
    int n_frames,
    ggml_backend_t backend,
    nn::Workspace* workspace
) const {
    if (!loaded_ || !mel_80 || n_frames <= 0) return {};
    ggml_backend_t target = backend ? backend : backend_;

    nn::ComputePolicy policy = nn::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    nn::Context context(32 * 1024 * 1024, target);
    context.set_compute_policy(policy);
    ggml_context* ctx = context.native_handle();

    auto* self = const_cast<IndexBigVGANModel*>(this);
    ggml_tensor* x = context.constant<float>(
        "bg.mel", {n_frames, 80}, nn::data::copy(mel_80, static_cast<size_t>(n_frames) * 80));

    x = self->conv_pre.forward_lcn(context, x);
    for (size_t s = 0; s < self->ups.size(); ++s) {
        x = self->ups[s].forward_lcn(context, x);
        ggml_tensor* sum = self->resblocks[s * 3].forward(context, x, target);
        sum = ggml_add(ctx, sum, self->resblocks[s * 3 + 1].forward(context, x, target));
        sum = ggml_add(ctx, sum, self->resblocks[s * 3 + 2].forward(context, x, target));
        x = ggml_scale(ctx, sum, 1.0f / 3.0f);
    }

    x = self->post_act.forward(context, x, target);
    x = self->conv_post.forward_lcn(context, x); // [T_out, 1]
    x = ggml_clamp(ctx, ggml_reshape_1d(ctx, x, x->ne[0]), -1.0f, 1.0f);

    ggml_cgraph* graph = context.build(x, 8192);
    nn::Workspace local_ws(target);
    nn::Workspace* ws = workspace ? workspace : &local_ws;
    nn::Executor executor(target, ws, policy);
    executor.prepare(context, graph);
    context.materialize();
    executor.compute(context, graph);
    executor.synchronize();

    std::vector<float> wav(static_cast<size_t>(ggml_nelements(x)));
    ggml_backend_tensor_get(x, wav.data(), 0, wav.size() * sizeof(float));
    return wav;
}

} // namespace indextts
