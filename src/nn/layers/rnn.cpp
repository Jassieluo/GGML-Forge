#include "nn/layers/rnn.h"

#include "ops/builders.h"
#include "ops/contracts/recurrent.h"

#include <stdexcept>
#include <string>
#include <vector>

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

ggml_tensor* ensure_recurrent_weight(ggml_context* ctx, ggml_tensor* t) {
    if (!t) return nullptr;
    if (ggml_ops_ext::ops_recurrent_weight_type_supported(t->type) && ggml_is_contiguous(t)) {
        return t;
    }
    return ensure_contiguous_f32(ctx, t);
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

tensor::Tensor GRUCell::forward(
    const tensor::Tensor& input, const tensor::Tensor& hidden) {
    if (!input.defined() || !hidden.defined()) {
        throw std::invalid_argument("nn::GRUCell::forward: input and hidden must not be empty");
    }
    tensor::Context& context = tensor::require_same_context(input, hidden);
    tensor::Context::BackendGuard guard = enter_backend(context);
    const bool unbatched = (hidden.ndim() == 1);
    tensor::Tensor x = (input.ndim() == 1) ? input.unsqueeze(0) : input;
    tensor::Tensor h = unbatched ? hidden.unsqueeze(0) : hidden;
    const int64_t hidden_size = h.size(-1);

    tensor::Tensor rzn_ih = ih.forward(x);
    tensor::Tensor rzn_hh = hh.forward(h);
    if (rzn_ih.size(-1) != 3 * hidden_size || rzn_hh.size(-1) != 3 * hidden_size) {
        throw std::invalid_argument("nn::GRUCell::forward: gate projection size mismatch");
    }

    std::vector<tensor::Tensor> ih_gates = rzn_ih.chunk(3, -1);
    std::vector<tensor::Tensor> hh_gates = rzn_hh.chunk(3, -1);
    tensor::Tensor r = (ih_gates[0] + hh_gates[0]).sigmoid();
    tensor::Tensor z = (ih_gates[1] + hh_gates[1]).sigmoid();
    tensor::Tensor n = (ih_gates[2] + r * hh_gates[2]).tanh();
    tensor::Tensor h_new = n + z * (h - n);
    if (unbatched) {
        h_new = h_new.squeeze(0);
    }
    h_new = h_new.contiguous();
    if (backend()) h_new = h_new.pin(backend());
    return h_new;
}

tensor::Tensor LSTM::forward(
    const tensor::Tensor& input, const tensor::Tensor& h0, const tensor::Tensor& c0) {
    if (!input.defined()) {
        throw std::invalid_argument("nn::LSTM::forward: input tensor is empty");
    }
    tensor::Context& context = tensor::require_same_context(input, h0, c0);
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);
    ggml_tensor* xf = ensure_contiguous_f32(ctx, input.as_ggml_nd());
    ggml_tensor* wih = ensure_recurrent_weight(ctx, w_ih.tensor());
    ggml_tensor* whh = ensure_recurrent_weight(ctx, w_hh.tensor());
    ggml_tensor* bih = ensure_contiguous_f32(ctx, b_ih.local_tensor());
    ggml_tensor* bhh = ensure_contiguous_f32(ctx, b_hh.local_tensor());
    ggml_tensor* h0_raw = ensure_contiguous_f32(ctx, h0.defined() ? h0.as_ggml_nd() : nullptr);
    ggml_tensor* c0_raw = ensure_contiguous_f32(ctx, c0.defined() ? c0.as_ggml_nd() : nullptr);
    ggml_tensor* out = ggml_ops_lstm(ctx, xf, wih, whh, bih, bhh, h0_raw, c0_raw, reverse, b);
    if (!out) {
        throw std::runtime_error(
            "nn::LSTM::forward: ggml_ops_lstm returned nullptr (x=" + tensor_desc(xf) +
            ", w_ih=" + tensor_desc(wih) + ", w_hh=" + tensor_desc(whh) + ")");
    }
    tensor::Shape out_shape = input.shape();
    out_shape.back() = out->ne[0];
    tensor::Tensor result = tensor::Tensor::from_ggml(context, out, std::move(out_shape));
    if (backend()) result = result.pin(backend());
    return result;
}

tensor::Tensor BiLSTM::forward(const tensor::Tensor& input) {
    if (!input.defined()) {
        throw std::invalid_argument("nn::BiLSTM::forward: input tensor is empty");
    }
    tensor::Context& context = tensor::require_context(input);
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);
    ggml_tensor* xf = ensure_contiguous_f32(ctx, input.as_ggml_nd());
    ggml_tensor* wih_f = ensure_recurrent_weight(ctx, w_ih_f.tensor());
    ggml_tensor* whh_f = ensure_recurrent_weight(ctx, w_hh_f.tensor());
    ggml_tensor* bih_f = ensure_contiguous_f32(ctx, b_ih_f.local_tensor());
    ggml_tensor* bhh_f = ensure_contiguous_f32(ctx, b_hh_f.local_tensor());
    ggml_tensor* wih_r = ensure_recurrent_weight(ctx, w_ih_r.tensor());
    ggml_tensor* whh_r = ensure_recurrent_weight(ctx, w_hh_r.tensor());
    ggml_tensor* bih_r = ensure_contiguous_f32(ctx, b_ih_r.local_tensor());
    ggml_tensor* bhh_r = ensure_contiguous_f32(ctx, b_hh_r.local_tensor());

    ggml_tensor* fw = ggml_ops_lstm(ctx, xf, wih_f, whh_f, bih_f, bhh_f, nullptr, nullptr, false, b);
    ggml_tensor* bw = ggml_ops_lstm(ctx, xf, wih_r, whh_r, bih_r, bhh_r, nullptr, nullptr, true, b);
    if (!fw || !bw) {
        throw std::runtime_error(
            "nn::BiLSTM::forward: ggml_ops_lstm returned nullptr (x=" + tensor_desc(xf) +
            ", w_ih=" + tensor_desc(wih_f) + ", w_hh=" + tensor_desc(whh_f) + ")");
    }
    ggml_tensor* out = ggml_concat(ctx, fw, bw, 0);
    tensor::Shape out_shape = input.shape();
    out_shape.back() = out->ne[0];
    tensor::Tensor result = tensor::Tensor::from_ggml(context, out, std::move(out_shape));
    if (backend()) result = result.pin(backend());
    return result;
}

tensor::Tensor GRU::forward(
    const tensor::Tensor& input, const tensor::Tensor& h0) {
    if (!input.defined()) {
        throw std::invalid_argument("nn::GRU::forward: input tensor is empty");
    }
    tensor::Context& context = tensor::require_same_context(input, h0);
    ggml_context* ctx = context.native_handle();
    ggml_backend_t b = resolve_backend(context);
    ggml_tensor* xf = ensure_contiguous_f32(ctx, input.as_ggml_nd());
    ggml_tensor* wih = ensure_recurrent_weight(ctx, w_ih.tensor());
    ggml_tensor* whh = ensure_recurrent_weight(ctx, w_hh.tensor());
    ggml_tensor* bih = ensure_contiguous_f32(ctx, b_ih.local_tensor());
    ggml_tensor* bhh = ensure_contiguous_f32(ctx, b_hh.local_tensor());
    ggml_tensor* h0_raw = ensure_contiguous_f32(ctx, h0.defined() ? h0.as_ggml_nd() : nullptr);
    ggml_tensor* out = ggml_ops_gru(ctx, xf, wih, whh, bih, bhh, h0_raw, reverse, b);
    if (!out) {
        throw std::runtime_error(
            "nn::GRU::forward: ggml_ops_gru returned nullptr (x=" + tensor_desc(xf) +
            ", w_ih=" + tensor_desc(wih) + ", w_hh=" + tensor_desc(whh) + ")");
    }
    tensor::Shape out_shape = input.shape();
    out_shape.back() = out->ne[0];
    tensor::Tensor result = tensor::Tensor::from_ggml(context, out, std::move(out_shape));
    if (backend()) result = result.pin(backend());
    return result;
}

} // namespace nn
