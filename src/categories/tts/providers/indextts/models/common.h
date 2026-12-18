#pragma once

#include "nn/nn.h"
#include "nn/functional/padding.h"
#include "ops/ops.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace indextts {

inline tensor::Tensor pad1d_cl(
    tensor::Context& context,
    const tensor::Tensor& x,
    int pad_left,
    int pad_right,
    ggml_ops_ext::ops_pad_mode mode = ggml_ops_ext::ops_pad_mode::constant,
    float value = 0.0f
) {
    if (pad_left == 0 && pad_right == 0) return x;
    ggml_ops_ext::ops_pad_nd_config cfg;
    cfg.spatial_dims = 1;
    cfg.input_size[0] = static_cast<int32_t>(x.size(-1));
    cfg.padding_before[0] = pad_left;
    cfg.padding_after[0] = pad_right;
    cfg.mode = mode;
    cfg.value = value;
    return nn::functional::pad1d(context, x, cfg);
}

// ConvNeXtBlock operating on [T, D] or [B, T, D] layout (channels last).
struct IndexConvNeXtBlock : public nn::Module {
    nn::Conv1d dwconv;
    nn::LayerNorm norm;
    nn::Linear pwconv1;
    nn::Linear pwconv2;
    nn::Parameter gamma = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine);

    NN_MODULE(dwconv, norm, pwconv1, pwconv2, gamma)

    IndexConvNeXtBlock() = default;
    explicit IndexConvNeXtBlock(int dim, float eps = 1e-6f) {
        dwconv.stride = 1;
        dwconv.padding = 3;
        dwconv.dilation = 1;
        dwconv.groups = dim;
        norm.eps = eps;
    }

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& x_td) {
        const tensor::Tensor x_cl = x_td.transpose(-2, -1).contiguous();
        const tensor::Tensor h_cl = dwconv.forward(context, x_cl);
        tensor::Tensor h_td = h_cl.transpose(-2, -1).contiguous();
        h_td = norm.forward(context, h_td);
        h_td = pwconv1.forward(context, h_td);
        nn::GELU gelu(false);
        h_td = gelu.forward(context, h_td);
        h_td = pwconv2.forward(context, h_td);
        ggml_tensor* scaled = ggml_mul(context.native_handle(), h_td.as_ggml_nd(), gamma.tensor());
        return x_td + tensor::Tensor::from_ggml(context, scaled, h_td.shape());
    }
};

} // namespace indextts
