#pragma once

#include "nn/nn.h"
#include "providers/indextts/models/common.h"
#include "runtime/workspace.h"

#include <optional>
#include <string>
#include <vector>

namespace indextts {

struct FoldedBN1d : public nn::Module {
    nn::Parameter scale = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine);
    nn::Parameter shift = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine);

    NN_MODULE(scale, shift)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x_cl) {
        ggml_context* ctx = context.native_handle();
        const int64_t C = scale.tensor()->ne[0];
        ggml_tensor* s = ggml_reshape_2d(ctx, scale.tensor(), 1, C);
        ggml_tensor* b = ggml_reshape_2d(ctx, shift.tensor(), 1, C);
        ggml_tensor* out = ggml_add(ctx, ggml_mul(ctx, x_cl.as_ggml_2d(), s), b);
        return tensor::Tensor::from_ggml(context, out, x_cl.shape());
    }
};

struct CampResBlock : public nn::Module {
    nn::Conv2d conv1;
    nn::Conv2d conv2;
    std::optional<nn::Conv2d> sc;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("c1", self.conv1);
        fn("c2", self.conv2);
        fn("sc", self.sc);
    }

    CampResBlock() = default;
    explicit CampResBlock(int stride_h, bool with_sc = false) {
        conv1.stride_width = 1;
        conv1.stride_height = stride_h;
        conv1.padding_width = 1;
        conv1.padding_height = 1;

        conv2.stride_width = 1;
        conv2.stride_height = 1;
        conv2.padding_width = 1;
        conv2.padding_height = 1;

        if (with_sc) {
            sc.emplace();
            sc->stride_width = 1;
            sc->stride_height = stride_h;
            sc->padding_width = 0;
            sc->padding_height = 0;
        }
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x) {
        tensor::Tensor out = conv1.forward(context, x).relu();
        out = conv2.forward(context, out);
        const tensor::Tensor res = sc ? sc->forward(context, x) : x;
        return (out + res).relu();
    }
};

struct CampLayer : public nn::Module {
    nn::Conv1d loc;
    nn::Conv1d l1;
    nn::Conv1d l2;

    NN_MODULE(loc, l1, l2)

    CampLayer() = default;
    CampLayer(int dilation_v, int kernel_v) {
        loc.stride = 1;
        loc.padding = (kernel_v - 1) / 2 * dilation_v;
        loc.dilation = dilation_v;

        l1.stride = 1; l1.padding = 0;
        l2.stride = 1; l2.padding = 0;
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x_cl);
};

struct CampDenseLayer : public nn::Module {
    FoldedBN1d bn1;
    nn::Conv1d l1;
    FoldedBN1d bn2;
    CampLayer cam;

    NN_MODULE(bn1, l1, bn2, cam)

    CampDenseLayer() = default;
    CampDenseLayer(int dilation_v, int kernel_v)
        : cam(dilation_v, kernel_v) {
        l1.stride = 1;
        l1.padding = 0;
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x_cl);
};

struct CampDenseBlock : public nn::Module {
    std::vector<CampDenseLayer> layers;

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        fn("d", self.layers);
    }

    CampDenseBlock() = default;
    CampDenseBlock(int n_layers, int dilation_v, int kernel_v) {
        layers.reserve(static_cast<size_t>(std::max(0, n_layers)));
        for (int i = 0; i < n_layers; ++i) {
            layers.emplace_back(dilation_v, kernel_v);
        }
    }

    tensor::Tensor forward(tensor::Context& context, tensor::Tensor x_cl) {
        for (size_t i = 0; i < layers.size(); ++i) {
            const tensor::Tensor y = layers[i].forward(context, x_cl);
            x_cl = tensor::Tensor::cat({x_cl, y}, 0);
        }
        return x_cl;
    }
};

struct CampTransit : public nn::Module {
    FoldedBN1d bn;
    nn::Conv1d conv;

    NN_MODULE(bn, conv)

    CampTransit() {
        conv.stride = 1;
        conv.padding = 0;
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x_cl) {
        return conv.forward(context, bn.forward(context, x_cl).relu());
    }
};

class IndexCAMPPlusModel final : public nn::Module {
public:
    nn::Conv2d h_c1{1, 1};
    CampResBlock h_l1_0{2, true};
    CampResBlock h_l1_1{1, false};
    CampResBlock h_l2_0{2, true};
    CampResBlock h_l2_1{1, false};
    nn::Conv2d h_c2;

    nn::Conv1d tdnn;
    CampDenseBlock b1{12, 1, 3};
    CampTransit t1;
    CampDenseBlock b2{24, 2, 3};
    CampTransit t2;
    CampDenseBlock b3{16, 2, 3};
    CampTransit t3;
    FoldedBN1d out_bn;
    nn::Linear dense;

    NN_MODULE(h_c1, h_l1_0, h_l1_1, h_l2_0, h_l2_1, h_c2, tdnn, b1, t1, b2, t2, b3, t3, out_bn, dense)

    IndexCAMPPlusModel();

    bool load(const std::string& gguf_path, ggml_backend_t backend);
    bool is_loaded() const noexcept { return loaded_; }

    // Input fbank: [n_frames * 80], row-major (mel=80 fastest).
    // Returns 192-dim speaker embedding.
    std::vector<float> encode(
        const float* fbank_80,
        int n_frames,
        ggml_backend_t backend,
        runtime::Workspace* workspace = nullptr
    ) const;

private:
    ggml_backend_t backend_ = nullptr;
    bool loaded_ = false;
};

} // namespace indextts
