#include "nn/layers/embedding.h"
#include "ops/builders.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace nn {

tensor::Tensor Embedding::forward(const tensor::Tensor& input_ids) {
    if (!input_ids.defined()) {
        throw std::invalid_argument("nn::Embedding::forward: input_ids tensor is empty");
    }
    tensor::Context& context = tensor::require_context(input_ids);
    ggml_tensor* raw = (input_ids.ndim() == 0)
        ? input_ids.as_ggml_1d()
        : input_ids.flatten(0, -1).as_ggml_1d();
    ggml_tensor* out = ggml_ops_embedding(context.native_handle(), weight.tensor(), raw);
    if (!out) {
        throw std::runtime_error("nn::Embedding::forward returned nullptr");
    }
    tensor::Shape out_shape = input_ids.shape();
    out_shape.push_back(out->ne[0]);
    tensor::Tensor result = tensor::Tensor::from_ggml(context, out, std::move(out_shape));
    if (backend()) {
        result = result.pin(backend());
    }
    return result;
}

void HostEmbeddingTable::clear() noexcept {
    data_.clear();
    storage_type_ = GGML_TYPE_COUNT;
    dim_ = 0;
    vocab_ = 0;
    row_bytes_ = 0;
}

bool HostEmbeddingTable::load(
    io::Source& source, const std::string& name, std::optional<size_t>* out_index) {
    clear();
    const std::optional<size_t> idx = source.find(name);
    if (out_index) *out_index = idx;
    if (!idx.has_value()) {
        return false;
    }
    const io::TensorInfo& info = source.info(*idx);
    if (info.storage_shape.size() < 2) {
        return false;
    }
    const ggml_type st = info.storage_type;
    const ggml_type_traits* traits = ggml_get_type_traits(st);
    const size_t blk = static_cast<size_t>(ggml_blck_size(st));
    if (!traits || (st != GGML_TYPE_F32 && !traits->to_float) ||
        blk == 0 || (static_cast<size_t>(info.storage_shape[0]) % blk) != 0) {
        return false;
    }

    dim_ = info.storage_shape[0];
    vocab_ = info.storage_shape[1];
    storage_type_ = st;
    row_bytes_ = ggml_row_size(storage_type_, dim_);
    const size_t total = row_bytes_ * static_cast<size_t>(vocab_);
    data_.resize(total);

    constexpr size_t kChunk = 16 * 1024 * 1024;
    for (size_t off = 0; off < total;) {
        const size_t step = std::min(kChunk, total - off);
        if (!source.read(*idx, off, data_.data() + off, step)) {
            clear();
            return false;
        }
        off += step;
    }
    return true;
}

const uint8_t* HostEmbeddingTable::row_ptr(int64_t row) const noexcept {
    if (empty()) return nullptr;
    const int64_t clamped = std::clamp<int64_t>(row, 0, vocab_ - 1);
    return data_.data() + static_cast<size_t>(clamped) * row_bytes_;
}

void HostEmbeddingTable::read_row_f32(int64_t row, float* dst) const {
    if (!dst || empty()) return;
    const uint8_t* ptr = row_ptr(row);
    if (storage_type_ == GGML_TYPE_F32) {
        std::memcpy(dst, ptr, static_cast<size_t>(dim_) * sizeof(float));
    } else if (const ggml_type_traits* traits = ggml_get_type_traits(storage_type_);
               traits && traits->to_float) {
        traits->to_float(ptr, dst, dim_);
    }
}

void HostEmbeddingTable::add_row_f32(
    int64_t row, float* dst, std::vector<float>& scratch) const {
    if (!dst || empty()) return;
    if (storage_type_ == GGML_TYPE_F32) {
        const float* src = reinterpret_cast<const float*>(row_ptr(row));
        for (int64_t d = 0; d < dim_; ++d) dst[d] += src[d];
    } else {
        scratch.resize(static_cast<size_t>(dim_));
        read_row_f32(row, scratch.data());
        for (int64_t d = 0; d < dim_; ++d) dst[d] += scratch[static_cast<size_t>(d)];
    }
}

bool HostEmbeddingTable::lookup_f32(
    const int32_t* ids, size_t count, std::vector<float>& out) const {
    if (empty() || !ids || count == 0) return false;
    out.resize(count * static_cast<size_t>(dim_));
    for (size_t i = 0; i < count; ++i) {
        read_row_f32(ids[i], out.data() + i * static_cast<size_t>(dim_));
    }
    return true;
}

} // namespace nn
