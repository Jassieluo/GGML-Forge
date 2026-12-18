#include "providers/indextts/models/bigvgan.h"

#include "gguf.h"
#include "io/gguf.h"
#include "io/load.h"
#include "nn/functional/activation.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/policy.h"

#include <iostream>
#include <span>

namespace indextts {

tensor::Tensor BigVGANAliasFreeAct::forward(
    tensor::Context& context, const tensor::Tensor& x_cl
) {
    // alias_free_activation1d expects F32/F16 matching tensors on CPU/CUDA; keep F32 for parity
    const tensor::Tensor x_f32 = (x_cl.dtype() == GGML_TYPE_F32)
        ? x_cl
        : x_cl.cast(GGML_TYPE_F32);
    return nn::functional::alias_free_activation1d(
        context, x_f32,
        up_filter.tensor(), down_filter.tensor(),
        alpha.tensor(), beta.tensor());
}

BigVGANResBlock::BigVGANResBlock(int k) : kernel(k) {
    static constexpr int kDilations[3] = {1, 3, 5};
    c1.resize(3);
    c2.resize(3);
    for (int i = 0; i < 3; ++i) {
        c1[static_cast<size_t>(i)].stride = 1;
        c1[static_cast<size_t>(i)].dilation = kDilations[i];
        c1[static_cast<size_t>(i)].padding = (kernel - 1) * kDilations[i] / 2;

        c2[static_cast<size_t>(i)].stride = 1;
        c2[static_cast<size_t>(i)].dilation = 1;
        c2[static_cast<size_t>(i)].padding = (kernel - 1) / 2;
    }
    act.resize(6);
}

tensor::Tensor BigVGANResBlock::forward(
    tensor::Context& context, const tensor::Tensor& x_cl
) {
    tensor::Tensor cur = x_cl;
    for (int i = 0; i < 3; ++i) {
        tensor::Tensor xt = act[static_cast<size_t>(2 * i)].forward(context, cur);
        xt = c1[static_cast<size_t>(i)].forward(context, xt);
        xt = act[static_cast<size_t>(2 * i + 1)].forward(context, xt);
        xt = c2[static_cast<size_t>(i)].forward(context, xt);
        cur = cur + xt;
    }
    return cur;
}

IndexBigVGANModel::IndexBigVGANModel() {
    conv_pre.stride = 1;
    conv_pre.padding = 3;
    conv_pre.weight.set_sensitivity(nn::Parameter::Sensitivity::high);

    ups.resize(kUpRates.size());
    resblocks.reserve(kUpRates.size() * kResKernels.size());
    for (size_t s = 0; s < kUpRates.size(); ++s) {
        ups[s].stride = kUpRates[s];
        ups[s].padding = (kUpKernels[s] - kUpRates[s]) / 2;
        ups[s].weight.set_sensitivity(nn::Parameter::Sensitivity::high);
        for (int k : kResKernels) {
            BigVGANResBlock& rb = resblocks.emplace_back(k);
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
        io::GGUFSource source(gguf_path);
        const io::LoadResult loaded = io::load_into(*this, source, backend);
        if (!loaded) {
            std::cerr << "[IndexTTS BigVGAN] load_into failed: " << loaded.error << std::endl;
            return false;
        }
        this->set_backend(backend);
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
    runtime::Workspace* workspace
) const {
    if (!loaded_ || !mel_80 || n_frames <= 0) return {};
    ggml_backend_t target = backend ? backend : backend_;

    runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    tensor::Context context(target, policy);
    tensor::Context::BackendGuard guard = context.use_backend(target);

    IndexBigVGANModel* self = const_cast<IndexBigVGANModel*>(this);
    tensor::Tensor x = context.constant<float>(
        "bg.mel", {80, n_frames}, std::span<const float>(mel_80, static_cast<size_t>(n_frames) * 80));

    x = self->conv_pre.forward(context, x);
    for (size_t s = 0; s < self->ups.size(); ++s) {
        x = self->ups[s].forward(context, x);
        tensor::Tensor sum = self->resblocks[s * 3].forward(context, x);
        sum = sum + self->resblocks[s * 3 + 1].forward(context, x);
        sum = sum + self->resblocks[s * 3 + 2].forward(context, x);
        x = sum * (1.0f / 3.0f);
    }

    x = self->post_act.forward(context, x);
    x = self->conv_post.forward(context, x); // [1, T_out]
    x = x.reshape({x.size(1)});
    ggml_tensor* clamped = ggml_clamp(context.native_handle(), x.as_ggml_1d(), -1.0f, 1.0f);
    const tensor::Tensor out = tensor::Tensor::from_ggml(context, clamped, x.shape());

    runtime::Executor executor(target, workspace, policy);
    runtime::Graph graph = executor.build(context, out);
    graph.run();
    return graph.read_output<float>(out);
}

} // namespace indextts
