#include "providers/indextts/models/campplus.h"

#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace indextts {

ggml_tensor* CampLayer::forward(nn::Context& context, ggml_tensor* x_lc, ggml_backend_t backend) {
    ggml_context* ctx = context.native_handle();
    const int64_t L = x_lc->ne[0];
    const int64_t C = x_lc->ne[1];
    constexpr int seg_len = 100;

    ggml_tensor* y = conv1d_lcn_forward(context, loc, x_lc, backend); // [L, 32]

    // Global average pooling over length dim: x_lc [L, C] -> [1, C]
    ggml_tensor* global_mean = ggml_scale(ctx, ggml_sum_rows(ctx, x_lc), 1.0f / static_cast<float>(L));

    // Segment average pooling (ceil_mode=True, k=100, s=100):
    // Right-pad to n_seg * 100 with zeros, sum each 100-bin, and divide each bin by its true count.
    const int64_t n_seg = (L + seg_len - 1) / seg_len;
    const int64_t padded_len = n_seg * seg_len;
    ggml_tensor* x_pad = (padded_len > L)
        ? pad1d_lcn(context, x_lc, 0, static_cast<int>(padded_len - L),
                    ggml_ops_ext::ops_pad_mode::constant, 0.0f, backend)
        : x_lc;
    ggml_tensor* x_bins = ggml_reshape_3d(ctx, x_pad, seg_len, n_seg, C);
    ggml_tensor* bin_sums = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, x_bins), n_seg, C); // [n_seg, C]

    std::vector<float> inv_counts(static_cast<size_t>(n_seg), 1.0f / static_cast<float>(seg_len));
    const int64_t rem = L % seg_len;
    if (rem != 0) {
        inv_counts.back() = 1.0f / static_cast<float>(rem);
    }
    const std::string prefix = "cam_" + std::to_string(reinterpret_cast<uintptr_t>(this));
    ggml_tensor* inv_t = context.constant<float>(
        prefix + ".si", {n_seg, 1}, nn::data::copy(inv_counts));
    ggml_tensor* seg = ggml_mul(ctx, bin_sums, ggml_repeat(ctx, inv_t, bin_sums)); // [n_seg, C]

    // Expand each segment element by seg_len along length axis and slice to L:
    // [1, n_seg, C] -> repeat to [seg_len, n_seg, C] -> reshape [n_seg * seg_len, C] -> slice [L, C]
    ggml_tensor* seg_3d = ggml_reshape_3d(ctx, seg, 1, n_seg, C);
    std::vector<float> zeros_vec(static_cast<size_t>(seg_len) * n_seg * C, 0.0f);
    ggml_tensor* zeros_exp = context.constant<float>(
        prefix + ".ze", {seg_len, n_seg, C},
        nn::data::copy(zeros_vec));
    ggml_tensor* seg_exp = ggml_reshape_2d(ctx, ggml_repeat(ctx, seg_3d, zeros_exp), n_seg * seg_len, C);
    ggml_tensor* seg_sliced = ggml_cont(ctx, ggml_view_2d(ctx, seg_exp, L, C, seg_exp->nb[1], 0));

    ggml_tensor* ctx_feat = ggml_add(ctx, ggml_repeat(ctx, global_mean, seg_sliced), seg_sliced); // [L, C]
    ctx_feat = ggml_relu(ctx, conv1d_lcn_forward(context, l1, ctx_feat, backend));
    ggml_tensor* mask = ggml_sigmoid(ctx, conv1d_lcn_forward(context, l2, ctx_feat, backend)); // [L, 32]
    return ggml_mul(ctx, y, mask);
}

ggml_tensor* CampDenseLayer::forward(nn::Context& context, ggml_tensor* x_lc, ggml_backend_t backend) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* h = ggml_relu(ctx, bn1.forward(context, x_lc));
    h = conv1d_lcn_forward(context, l1, h, backend);
    h = ggml_relu(ctx, bn2.forward(context, h));
    return cam.forward(context, h, backend);
}

IndexCAMPPlusModel::IndexCAMPPlusModel() {
    h_c2.stride_width = 1;
    h_c2.stride_height = 2;
    h_c2.padding_width = 1;
    h_c2.padding_height = 1;

    tdnn.stride = 2;
    tdnn.padding = 2;
    tdnn.dilation = 1;
}

bool IndexCAMPPlusModel::load(const std::string& gguf_path, ggml_backend_t backend) {
    if (!backend) return false;
    try {
        nn::io::GGUFSource source(gguf_path);
        auto loaded = nn::io::load_into(*this, source, backend);
        if (!loaded) {
            std::cerr << "[IndexTTS CAMPPlus] load failed: " << loaded.error << std::endl;
            return false;
        }
        weights_ = loaded.state;
        this->to(backend);
        backend_ = backend;
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[IndexTTS CAMPPlus] open failed: " << e.what() << std::endl;
        return false;
    }
}

std::vector<float> IndexCAMPPlusModel::encode(
    const float* fbank_80,
    int n_frames,
    ggml_backend_t backend,
    nn::Workspace* workspace
) const {
    if (!loaded_ || !fbank_80 || n_frames <= 0) return {};
    ggml_backend_t target = backend ? backend : backend_;

    // Input [80, T] -> transpose to [T, 80] -> view [T, 80, 1, 1] for Conv2d
    nn::ComputePolicy policy = nn::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    nn::Context context(16 * 1024 * 1024, target);
    context.set_compute_policy(policy);
    ggml_context* ctx = context.native_handle();

    ggml_tensor* inp_80_t = context.constant<float>(
        "camp.fbank", {80, n_frames},
        nn::data::copy(fbank_80, static_cast<size_t>(n_frames) * 80));
    ggml_tensor* x = ggml_cont(ctx, ggml_transpose(ctx, inp_80_t)); // [T, 80]
    x = ggml_reshape_4d(ctx, x, n_frames, 80, 1, 1);

    auto* self = const_cast<IndexCAMPPlusModel*>(this);
    auto require_t = [](ggml_tensor* t, const char* name) {
        if (!t) throw std::runtime_error(std::string("CAMPPlus op returned nullptr at ") + name);
        return t;
    };
    // FCM head
    x = ggml_relu(ctx, require_t(self->h_c1.forward(context, x), "h_c1"));
    x = require_t(self->h_l1_0.forward(context, x), "h_l1_0");
    x = require_t(self->h_l1_1.forward(context, x), "h_l1_1");
    x = require_t(self->h_l2_0.forward(context, x), "h_l2_0");
    x = require_t(self->h_l2_1.forward(context, x), "h_l2_1");
    x = ggml_relu(ctx, require_t(self->h_c2.forward(context, x), "h_c2")); // [T, 10, 32, 1]

    // Flatten (C=32, F=10, T) -> [T, 320]
    const int64_t L0 = x->ne[0];
    ggml_tensor* h_lc = ggml_reshape_2d(ctx, ggml_cont(ctx, x), L0, x->ne[1] * x->ne[2]);

    // xvector backbone
    h_lc = ggml_relu(ctx, conv1d_lcn_forward(context, self->tdnn, h_lc, target));
    h_lc = self->b1.forward(context, h_lc, target);
    h_lc = self->t1.forward(context, h_lc, target);
    h_lc = self->b2.forward(context, h_lc, target);
    h_lc = self->t2.forward(context, h_lc, target);
    h_lc = self->b3.forward(context, h_lc, target);
    h_lc = self->t3.forward(context, h_lc, target);
    h_lc = ggml_relu(ctx, self->out_bn.forward(context, h_lc)); // [L_end, 512]

    // StatsPool: concat(mean, unbiased_std) along channel -> [1024]
    const int64_t L_end = h_lc->ne[0];
    const int64_t C_end = h_lc->ne[1];
    ggml_tensor* mean = ggml_scale(ctx, ggml_sum_rows(ctx, h_lc), 1.0f / static_cast<float>(L_end)); // [1, 512]
    ggml_tensor* diff = ggml_sub(ctx, h_lc, ggml_repeat(ctx, mean, h_lc));
    ggml_tensor* var = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, diff)),
                                  1.0f / static_cast<float>(std::max<int64_t>(1, L_end - 1)));
    ggml_tensor* std_v = ggml_sqrt(ctx, var);
    ggml_tensor* mean_1d = ggml_reshape_1d(ctx, mean, C_end);
    ggml_tensor* std_1d = ggml_reshape_1d(ctx, std_v, C_end);
    ggml_tensor* stats = ggml_concat(ctx, mean_1d, std_1d, 0); // [1024]

    // Final DenseLayer (folded Conv1d 1x1 + non-affine BatchNorm1d)
    ggml_tensor* emb = indextts_linear_forward(context, self->dense, ggml_reshape_2d(ctx, stats, C_end * 2, 1));
    emb = ggml_reshape_1d(ctx, emb, emb->ne[0]);

    ggml_cgraph* graph = context.build(emb, 8192);
    nn::Workspace local_ws(target);
    nn::Workspace* ws = workspace ? workspace : &local_ws;
    nn::Executor executor(target, ws, policy);
    executor.prepare(context, graph);
    context.materialize();
    executor.compute(context, graph);
    executor.synchronize();

    std::vector<float> out(static_cast<size_t>(ggml_nelements(emb)));
    ggml_backend_tensor_get(emb, out.data(), 0, out.size() * sizeof(float));
    return out;
}

} // namespace indextts
