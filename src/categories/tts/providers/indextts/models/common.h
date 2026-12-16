#pragma once

#include "nn/nn.h"
#include "ops/ops.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace indextts {

inline ggml_tensor* pad1d_lcn(
    nn::Context& context,
    ggml_tensor* x,
    int pad_left,
    int pad_right,
    ggml_ops_ext::ops_pad_mode mode = ggml_ops_ext::ops_pad_mode::constant,
    float value = 0.0f,
    ggml_backend_t backend = nullptr
) {
    if (pad_left == 0 && pad_right == 0) return x;
    ggml_ops_ext::ops_pad_nd_config cfg;
    cfg.spatial_dims = 1;
    cfg.input_size[0] = static_cast<int32_t>(x->ne[0]);
    cfg.padding_before[0] = pad_left;
    cfg.padding_after[0] = pad_right;
    cfg.mode = mode;
    cfg.value = value;
    ggml_tensor* out = nn::functional::pad1d(context.native_handle(), x, cfg, backend);
    if (!out) {
        throw std::runtime_error(
            "pad1d_lcn returned nullptr (in=[" + std::to_string(x->ne[0]) + "," +
            std::to_string(x->ne[1]) + "] type=" + std::to_string((int)x->type) +
            " lp=" + std::to_string(pad_left) + " rp=" + std::to_string(pad_right) + ")");
    }
    return out;
}

// ConvNeXtBlock operating on [D, T, B] linear/feature layout (channels fastest).
struct IndexConvNeXtBlock : public nn::Module<IndexConvNeXtBlock> {
    nn::Conv1d& dwconv = submodule<nn::Conv1d>("dwconv");
    nn::LayerNorm& norm = submodule<nn::LayerNorm>("norm");
    nn::Linear& pwconv1 = submodule<nn::Linear>("pwconv1");
    nn::Linear& pwconv2 = submodule<nn::Linear>("pwconv2");
    nn::Parameter& gamma = parameter("gamma", nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::norm_affine));

    IndexConvNeXtBlock(int dim, float eps = 1e-6f) {
        dwconv.stride = 1;
        dwconv.padding = 3;
        dwconv.dilation = 1;
        dwconv.groups = dim;
        norm.eps = eps;
    }

    ggml_tensor* forward(nn::Context& context, ggml_tensor* x_dt, ggml_backend_t backend = nullptr) {
        (void)backend;
        ggml_context* ctx = context.native_handle();
        // x_dt: [D, T, B] -> [T, D, B]
        ggml_tensor* x_td = ggml_cont(ctx, ggml_transpose(ctx, x_dt));
        ggml_tensor* h_td = dwconv.forward_lcn(context, x_td);
        ggml_tensor* h_dt = ggml_cont(ctx, ggml_transpose(ctx, h_td));
        h_dt = norm.forward(context, h_dt);
        h_dt = pwconv1.forward(context, h_dt);
        h_dt = ggml_gelu_erf(ctx, h_dt);
        h_dt = pwconv2.forward(context, h_dt);
        h_dt = ggml_mul(ctx, h_dt, gamma.tensor());
        return ggml_add(ctx, x_dt, h_dt);
    }
};

} // namespace indextts
