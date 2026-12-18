#include "providers/indextts/models/campplus.h"

#include "gguf.h"
#include "io/gguf.h"
#include "io/load.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/policy.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>

namespace indextts {

tensor::Tensor CampLayer::forward(tensor::Context& context, const tensor::Tensor& x_cl) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* x_raw = x_cl.as_ggml_2d(); // GGML [L, C]
    const int64_t C = x_cl.size(0);
    const int64_t L = x_cl.size(1);
    constexpr int seg_len = 100;

    const tensor::Tensor y = loc.forward(context, x_cl); // [32, L]

    // Global average pooling over length dim: GGML [L, C] -> [1, C]
    ggml_tensor* global_mean = ggml_scale(ctx, ggml_sum_rows(ctx, x_raw), 1.0f / static_cast<float>(L));

    // Segment average pooling (ceil_mode=True, k=100, s=100):
    // Right-pad to n_seg * 100 with zeros, sum each 100-bin, and divide each bin by its true count.
    const int64_t n_seg = (L + seg_len - 1) / seg_len;
    const int64_t padded_len = n_seg * seg_len;
    const tensor::Tensor x_pad = (padded_len > L)
        ? pad1d_cl(context, x_cl, 0, static_cast<int>(padded_len - L),
                   ggml_ops_ext::ops_pad_mode::constant, 0.0f)
        : x_cl;
    ggml_tensor* x_bins = ggml_reshape_3d(ctx, x_pad.as_ggml_2d(), seg_len, n_seg, C);
    ggml_tensor* bin_sums = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, x_bins), n_seg, C); // [n_seg, C]

    std::vector<float> inv_counts(static_cast<size_t>(n_seg), 1.0f / static_cast<float>(seg_len));
    const int64_t rem = L % seg_len;
    if (rem != 0) {
        inv_counts.back() = 1.0f / static_cast<float>(rem);
    }
    const std::string prefix = "cam_" + std::to_string(reinterpret_cast<uintptr_t>(this));
    const tensor::Tensor inv_t = context.constant<float>(
        prefix + ".si", {1, n_seg}, std::span<const float>(inv_counts));
    ggml_tensor* seg = ggml_mul(ctx, bin_sums, ggml_repeat(ctx, inv_t.as_ggml_2d(), bin_sums)); // [n_seg, C]

    // Expand each segment element by seg_len along length axis and slice to L
    ggml_tensor* seg_3d = ggml_reshape_3d(ctx, seg, 1, n_seg, C);
    ggml_tensor* seg_rep = ggml_repeat_4d(ctx, seg_3d, seg_len, n_seg, C, 1);
    ggml_tensor* seg_exp = ggml_reshape_2d(ctx, seg_rep, n_seg * seg_len, C);
    ggml_tensor* seg_sliced = ggml_cont(ctx, ggml_view_2d(ctx, seg_exp, L, C, seg_exp->nb[1], 0));

    ggml_tensor* ctx_feat_raw = ggml_add(ctx, ggml_repeat(ctx, global_mean, seg_sliced), seg_sliced); // [L, C]
    tensor::Tensor ctx_feat = tensor::Tensor::from_ggml(context, ctx_feat_raw, {C, L});
    ctx_feat = l1.forward(context, ctx_feat).relu();
    const tensor::Tensor mask = l2.forward(context, ctx_feat).sigmoid(); // [32, L]
    return y * mask;
}

tensor::Tensor CampDenseLayer::forward(tensor::Context& context, const tensor::Tensor& x_cl) {
    tensor::Tensor h = bn1.forward(context, x_cl).relu();
    h = l1.forward(context, h);
    h = bn2.forward(context, h).relu();
    return cam.forward(context, h);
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
        io::GGUFSource source(gguf_path);
        const io::LoadResult loaded = io::load_into(*this, source, backend);
        if (!loaded) {
            std::cerr << "[IndexTTS CAMPPlus] load failed: " << loaded.error << std::endl;
            return false;
        }
        this->set_backend(backend);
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
    runtime::Workspace* workspace
) const {
    if (!loaded_ || !fbank_80 || n_frames <= 0) return {};
    ggml_backend_t target = backend ? backend : backend_;

    // Input [T, 80] -> transpose to [80, T] -> reshape [1, 1, 80, T] for Conv2d
    runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(target);
    policy.activation_type = GGML_TYPE_F32;
    tensor::Context context(target, policy);
    tensor::Context::BackendGuard guard = context.use_backend(target);

    const tensor::Tensor inp_t_80 = context.constant<float>(
        "camp.fbank", {n_frames, 80}, std::span<const float>(fbank_80, static_cast<size_t>(n_frames) * 80));
    tensor::Tensor x = inp_t_80.transpose(0, 1).contiguous().reshape({1, 1, 80, n_frames});

    IndexCAMPPlusModel* self = const_cast<IndexCAMPPlusModel*>(this);
    // FCM head
    x = self->h_c1.forward(context, x).relu();
    x = self->h_l1_0.forward(context, x);
    x = self->h_l1_1.forward(context, x);
    x = self->h_l2_0.forward(context, x);
    x = self->h_l2_1.forward(context, x);
    x = self->h_c2.forward(context, x).relu(); // [1, 32, 10, L0]

    // Flatten (C=32, F=10, L0) -> [320, L0]
    tensor::Tensor h_cl = x.contiguous().reshape({x.size(1) * x.size(2), x.size(3)});

    // xvector backbone
    h_cl = self->tdnn.forward(context, h_cl).relu();
    h_cl = self->b1.forward(context, h_cl);
    h_cl = self->t1.forward(context, h_cl);
    h_cl = self->b2.forward(context, h_cl);
    h_cl = self->t2.forward(context, h_cl);
    h_cl = self->b3.forward(context, h_cl);
    h_cl = self->t3.forward(context, h_cl);
    h_cl = self->out_bn.forward(context, h_cl).relu(); // [512, L_end]

    // StatsPool: concat(mean, unbiased_std) along channel -> [1, 1024]
    ggml_context* ctx = context.native_handle();
    ggml_tensor* h_raw = h_cl.as_ggml_2d();
    const int64_t C_end = h_cl.size(0);
    const int64_t L_end = h_cl.size(1);
    ggml_tensor* mean = ggml_scale(ctx, ggml_sum_rows(ctx, h_raw), 1.0f / static_cast<float>(L_end)); // [1, 512]
    ggml_tensor* diff = ggml_sub(ctx, h_raw, ggml_repeat(ctx, mean, h_raw));
    ggml_tensor* var = ggml_scale(
        ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, diff)),
        1.0f / static_cast<float>(std::max<int64_t>(1, L_end - 1)));
    ggml_tensor* std_v = ggml_sqrt(ctx, var);
    const tensor::Tensor mean_1d = tensor::Tensor::from_ggml(context, ggml_reshape_1d(ctx, mean, C_end), {C_end});
    const tensor::Tensor std_1d = tensor::Tensor::from_ggml(context, ggml_reshape_1d(ctx, std_v, C_end), {C_end});
    const tensor::Tensor stats = tensor::Tensor::cat({mean_1d, std_1d}, 0).reshape({1, C_end * 2}); // [1, 1024]

    // Final DenseLayer (folded Conv1d 1x1 + non-affine BatchNorm1d)
    tensor::Tensor emb = self->dense.forward(context, stats);
    emb = emb.reshape({emb.size(1)});

    runtime::Executor executor(target, workspace, policy);
    runtime::Graph graph = executor.build(context, emb);
    graph.run();
    return graph.read_output<float>(emb);
}

} // namespace indextts
