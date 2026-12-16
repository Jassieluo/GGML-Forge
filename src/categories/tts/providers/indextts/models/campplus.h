#pragma once

#include "nn/nn.h"
#include "providers/indextts/models/common.h"

#include <string>
#include <vector>

namespace indextts {

struct FoldedBN1d : public nn::Module<FoldedBN1d> {
    nn::Parameter& scale = parameter("scale", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));
    nn::Parameter& shift = parameter("shift", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x_lc) {
        ggml_context* ctx = context.native_handle();
        const int64_t C = scale.tensor()->ne[0];
        ggml_tensor* s = ggml_reshape_2d(ctx, scale.tensor(), 1, C);
        ggml_tensor* b = ggml_reshape_2d(ctx, shift.tensor(), 1, C);
        return ggml_add(ctx, ggml_mul(ctx, x_lc, s), b);
    }
};

struct CampResBlock : public nn::Module<CampResBlock> {
    nn::Conv2d& conv1 = submodule<nn::Conv2d>("c1");
    nn::Conv2d& conv2 = submodule<nn::Conv2d>("c2");
    nn::Conv2d* sc = nullptr;
    bool has_shortcut = false;

    explicit CampResBlock(int stride_h = 1, bool with_sc = false)
        : has_shortcut(with_sc) {
        conv1.stride_width = 1;
        conv1.stride_height = stride_h;
        conv1.padding_width = 1;
        conv1.padding_height = 1;

        conv2.stride_width = 1;
        conv2.stride_height = 1;
        conv2.padding_width = 1;
        conv2.padding_height = 1;

        if (has_shortcut) {
            sc = &submodule<nn::Conv2d>("sc");
            sc->stride_width = 1;
            sc->stride_height = stride_h;
            sc->padding_width = 0;
            sc->padding_height = 0;
        }
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x) {
        ggml_context* ctx = context.native_handle();
        ggml_tensor* out = ggml_relu(ctx, conv1.forward(context, x));
        out = conv2.forward(context, out);
        ggml_tensor* res = sc ? sc->forward(context, x) : x;
        return ggml_relu(ctx, ggml_add(ctx, out, res));
    }
};

struct CampLayer : public nn::Module<CampLayer> {
    nn::Conv1d& loc = submodule<nn::Conv1d>("loc");
    nn::Conv1d& l1 = submodule<nn::Conv1d>("l1");
    nn::Conv1d& l2 = submodule<nn::Conv1d>("l2");

    explicit CampLayer(int dilation_v, int kernel_v) {
        loc.stride = 1;
        loc.padding = (kernel_v - 1) / 2 * dilation_v;
        loc.dilation = dilation_v;

        l1.stride = 1; l1.padding = 0;
        l2.stride = 1; l2.padding = 0;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x_lc, ggml_backend_t backend);
};

struct CampDenseLayer : public nn::Module<CampDenseLayer> {
    FoldedBN1d& bn1 = submodule<FoldedBN1d>("bn1");
    nn::Conv1d& l1 = submodule<nn::Conv1d>("l1");
    FoldedBN1d& bn2 = submodule<FoldedBN1d>("bn2");
    CampLayer& cam;

    CampDenseLayer(int dilation_v, int kernel_v)
        : cam(submodule<CampLayer>("cam", dilation_v, kernel_v)) {
        l1.stride = 1;
        l1.padding = 0;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x_lc, ggml_backend_t backend);
};

struct CampDenseBlock : public nn::Module<CampDenseBlock> {
    nn::ModuleList<CampDenseLayer>& layers = submodule<nn::ModuleList<CampDenseLayer>>("d");

    CampDenseBlock(int n_layers, int dilation_v, int kernel_v) {
        for (int i = 0; i < n_layers; ++i) {
            layers.emplace_back(dilation_v, kernel_v);
        }
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x_lc, ggml_backend_t backend) {
        ggml_context* ctx = context.native_handle();
        for (size_t i = 0; i < layers.size(); ++i) {
            ggml_tensor* y = layers[i].forward(context, x_lc, backend);
            x_lc = ggml_concat(ctx, x_lc, y, 1);
        }
        return x_lc;
    }
};

struct CampTransit : public nn::Module<CampTransit> {
    FoldedBN1d& bn = submodule<FoldedBN1d>("bn");
    nn::Conv1d& conv = submodule<nn::Conv1d>("conv");

    CampTransit() {
        conv.stride = 1;
        conv.padding = 0;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x_lc, ggml_backend_t backend) {
        (void)backend;
        ggml_context* ctx = context.native_handle();
        return conv.forward_lcn(context, ggml_relu(ctx, bn.forward(context, x_lc)));
    }
};

class IndexCAMPPlusModel final : public nn::Module<IndexCAMPPlusModel> {
public:
    nn::Conv2d& h_c1 = submodule<nn::Conv2d>("h_c1", 1, 1);
    CampResBlock& h_l1_0 = submodule<CampResBlock>("h_l1_0", 2, true);
    CampResBlock& h_l1_1 = submodule<CampResBlock>("h_l1_1", 1, false);
    CampResBlock& h_l2_0 = submodule<CampResBlock>("h_l2_0", 2, true);
    CampResBlock& h_l2_1 = submodule<CampResBlock>("h_l2_1", 1, false);
    nn::Conv2d& h_c2 = submodule<nn::Conv2d>("h_c2");

    nn::Conv1d& tdnn = submodule<nn::Conv1d>("tdnn");
    CampDenseBlock& b1 = submodule<CampDenseBlock>("b1", 12, 1, 3);
    CampTransit& t1 = submodule<CampTransit>("t1");
    CampDenseBlock& b2 = submodule<CampDenseBlock>("b2", 24, 2, 3);
    CampTransit& t2 = submodule<CampTransit>("t2");
    CampDenseBlock& b3 = submodule<CampDenseBlock>("b3", 16, 2, 3);
    CampTransit& t3 = submodule<CampTransit>("t3");
    FoldedBN1d& out_bn = submodule<FoldedBN1d>("out_bn");
    nn::Linear& dense = submodule<nn::Linear>("dense");

    IndexCAMPPlusModel();

    bool load(const std::string& gguf_path, ggml_backend_t backend);
    bool is_loaded() const noexcept { return loaded_; }

    // Input fbank: [n_frames * 80], row-major (mel=80 fastest).
    // Returns 192-dim speaker embedding.
    std::vector<float> encode(
        const float* fbank_80,
        int n_frames,
        ggml_backend_t backend,
        nn::Workspace* workspace = nullptr
    ) const;

private:
    ggml_backend_t backend_ = nullptr;
    std::shared_ptr<const nn::StateDict> weights_;
    bool loaded_ = false;
};

} // namespace indextts
