#include "nn/layers/rnn.h"

#include "nn/core/context.h"

#include <stdexcept>

namespace nn {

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

} // namespace nn
