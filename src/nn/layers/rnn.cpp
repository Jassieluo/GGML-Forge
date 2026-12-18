#include "nn/layers/rnn.h"

#include "nn/core/context.h"
#include "ops/ops.h"

#include <stdexcept>
#include <string>

namespace nn {

namespace {

ggml_tensor* ensure_contiguous_f32(ggml_context* ctx, ggml_tensor* t) {
    if (!t) return nullptr;
    if (t->type != GGML_TYPE_F32) {
        t = ggml_cast(ctx, t, GGML_TYPE_F32);
    }
    if (!ggml_is_contiguous(t)) {
        t = ggml_cont(ctx, t);
    }
    return t;
}

std::string tensor_desc(const ggml_tensor* t) {
    if (!t) return "null";
    std::string shape = "[" + std::to_string(t->ne[0]) + "," + std::to_string(t->ne[1]);
    if (t->ne[2] > 1) {
        shape += "," + std::to_string(t->ne[2]);
    }
    return shape + "] type=" + std::to_string(static_cast<int>(t->type));
}

} // namespace

ggml_tensor* GRUCell::forward(Context& context, ggml_tensor* input, ggml_tensor* hidden) {
    if (!input || !hidden) {
        throw std::invalid_argument("nn::GRUCell::forward: input and hidden must not be null");
    }

    ggml_context* ctx = context.native_handle();
    const int64_t hidden_size = hidden->ne[0];
    const int64_t batch_size = hidden->ne[1];

    ggml_tensor* x = ggml_n_dims(input) == 1
        ? ggml_reshape_2d(ctx, input, input->ne[0], 1)
        : input;
    ggml_tensor* h = ggml_n_dims(hidden) == 1
        ? ggml_reshape_2d(ctx, hidden, hidden_size, 1)
        : hidden;

    ggml_tensor* rzn_ih = ih(context, x);
    ggml_tensor* rzn_hh = hh(context, h);

    if (rzn_ih->ne[0] != 3 * hidden_size || rzn_hh->ne[0] != 3 * hidden_size) {
        throw std::invalid_argument("nn::GRUCell::forward: gate projection size mismatch");
    }

    auto slice_gate = [&](ggml_tensor* proj, int gate_index) {
        const size_t offset = static_cast<size_t>(gate_index) *
            static_cast<size_t>(hidden_size) * proj->nb[0];
        return ggml_cont(
            ctx,
            ggml_view_2d(ctx, proj, hidden_size, batch_size, proj->nb[1], offset));
    };

    ggml_tensor* r_ih = slice_gate(rzn_ih, 0);
    ggml_tensor* z_ih = slice_gate(rzn_ih, 1);
    ggml_tensor* n_ih = slice_gate(rzn_ih, 2);

    ggml_tensor* r_hh = slice_gate(rzn_hh, 0);
    ggml_tensor* z_hh = slice_gate(rzn_hh, 1);
    ggml_tensor* n_hh = slice_gate(rzn_hh, 2);

    ggml_tensor* r = ggml_sigmoid(ctx, ggml_add(ctx, r_ih, r_hh));
    ggml_tensor* z = ggml_sigmoid(ctx, ggml_add(ctx, z_ih, z_hh));
    ggml_tensor* n = ggml_tanh(ctx, ggml_add(ctx, n_ih, ggml_mul(ctx, r, n_hh)));
    ggml_tensor* h_new = ggml_add(ctx, n, ggml_mul(ctx, z, ggml_sub(ctx, h, n)));
    return ggml_cont(ctx, h_new);
}

ggml_tensor* LSTM::forward(
    Context& context, ggml_tensor* input, ggml_tensor* h0, ggml_tensor* c0
) {
    if (!input) {
        throw std::invalid_argument("nn::LSTM::forward: input must not be null");
    }
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);
    ggml_tensor* xf = ensure_contiguous_f32(ctx, input);
    ggml_tensor* wih = ensure_contiguous_f32(ctx, w_ih.tensor());
    ggml_tensor* whh = ensure_contiguous_f32(ctx, w_hh.tensor());
    ggml_tensor* bih = ensure_contiguous_f32(ctx, b_ih.local_tensor());
    ggml_tensor* bhh = ensure_contiguous_f32(ctx, b_hh.local_tensor());
    ggml_tensor* out = ggml_ops_lstm(
        ctx, xf, wih, whh, bih, bhh,
        ensure_contiguous_f32(ctx, h0), ensure_contiguous_f32(ctx, c0),
        reverse, b);
    if (!out) {
        throw std::runtime_error(
            "nn::LSTM::forward: ggml_ops_lstm returned nullptr (x=" + tensor_desc(xf) +
            ", w_ih=" + tensor_desc(wih) + ", w_hh=" + tensor_desc(whh) + ")");
    }
    return out;
}

ggml_tensor* BiLSTM::forward(Context& context, ggml_tensor* input) {
    if (!input) {
        throw std::invalid_argument("nn::BiLSTM::forward: input must not be null");
    }
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);
    ggml_tensor* xf = ensure_contiguous_f32(ctx, input);
    ggml_tensor* wih_f = ensure_contiguous_f32(ctx, w_ih_f.tensor());
    ggml_tensor* whh_f = ensure_contiguous_f32(ctx, w_hh_f.tensor());
    ggml_tensor* bih_f = ensure_contiguous_f32(ctx, b_ih_f.local_tensor());
    ggml_tensor* bhh_f = ensure_contiguous_f32(ctx, b_hh_f.local_tensor());
    ggml_tensor* wih_r = ensure_contiguous_f32(ctx, w_ih_r.tensor());
    ggml_tensor* whh_r = ensure_contiguous_f32(ctx, w_hh_r.tensor());
    ggml_tensor* bih_r = ensure_contiguous_f32(ctx, b_ih_r.local_tensor());
    ggml_tensor* bhh_r = ensure_contiguous_f32(ctx, b_hh_r.local_tensor());

    ggml_tensor* fw = ggml_ops_lstm(ctx, xf, wih_f, whh_f, bih_f, bhh_f, nullptr, nullptr, false, b);
    ggml_tensor* bw = ggml_ops_lstm(ctx, xf, wih_r, whh_r, bih_r, bhh_r, nullptr, nullptr, true, b);
    if (!fw || !bw) {
        throw std::runtime_error(
            "nn::BiLSTM::forward: ggml_ops_lstm returned nullptr (x=" + tensor_desc(xf) +
            ", w_ih=" + tensor_desc(wih_f) + ", w_hh=" + tensor_desc(whh_f) + ")");
    }
    return ggml_concat(ctx, fw, bw, 0);
}

ggml_tensor* GRU::forward(Context& context, ggml_tensor* input, ggml_tensor* h0) {
    if (!input) {
        throw std::invalid_argument("nn::GRU::forward: input must not be null");
    }
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);
    ggml_tensor* xf = ensure_contiguous_f32(ctx, input);
    ggml_tensor* wih = ensure_contiguous_f32(ctx, w_ih.tensor());
    ggml_tensor* whh = ensure_contiguous_f32(ctx, w_hh.tensor());
    ggml_tensor* bih = ensure_contiguous_f32(ctx, b_ih.local_tensor());
    ggml_tensor* bhh = ensure_contiguous_f32(ctx, b_hh.local_tensor());
    ggml_tensor* out = ggml_ops_gru(
        ctx, xf, wih, whh, bih, bhh, ensure_contiguous_f32(ctx, h0), reverse, b);
    if (!out) {
        throw std::runtime_error(
            "nn::GRU::forward: ggml_ops_gru returned nullptr (x=" + tensor_desc(xf) +
            ", w_ih=" + tensor_desc(wih) + ", w_hh=" + tensor_desc(whh) + ")");
    }
    return out;
}

} // namespace nn
