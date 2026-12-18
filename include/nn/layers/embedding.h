#pragma once

#include "io/source.h"
#include "nn/core/module.h"
#include "tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace nn {

class Embedding : public Module {
public:
    Parameter weight = Parameter::required(std::nullopt, Parameter::Usage::embedding_weight);

    Embedding() = default;
    Embedding(int64_t num_embeddings, int64_t embedding_dim) {
        weight.set_logical_shape(tensor::Shape{embedding_dim, num_embeddings});
    }
    explicit Embedding(ggml_tensor* value) {
        if (value) weight.bind(value);
    }
    explicit Embedding(const tensor::Tensor& value) {
        if (value.defined()) weight.bind(value);
    }

    NN_MODULE(weight)

    tensor::Tensor forward(tensor::Context& context, const tensor::Tensor& input_ids);
};

// Host-resident quantized/F16/F32 embedding lookup table backed by an io::Source.
// Keeps large text/codebook embedding matrices in host RAM and dequantizes only the
// requested rows on demand.
class HostEmbeddingTable {
public:
    bool load(io::Source& source, const std::string& name, std::optional<size_t>* out_index = nullptr);
    void clear() noexcept;

    const uint8_t* row_ptr(int64_t row) const noexcept;
    void read_row_f32(int64_t row, float* dst) const;
    void add_row_f32(int64_t row, float* dst, std::vector<float>& scratch) const;
    bool lookup_f32(const int32_t* ids, size_t count, std::vector<float>& out) const;

    bool empty() const noexcept { return data_.empty() || dim_ <= 0 || vocab_ <= 0; }
    ggml_type storage_type() const noexcept { return storage_type_; }
    int64_t dim() const noexcept { return dim_; }
    int64_t vocab() const noexcept { return vocab_; }
    int64_t rows() const noexcept { return vocab_; }
    size_t row_bytes() const noexcept { return row_bytes_; }
    const std::vector<uint8_t>& raw_data() const noexcept { return data_; }

private:
    std::vector<uint8_t> data_;
    ggml_type storage_type_ = GGML_TYPE_COUNT;
    int64_t dim_ = 0;
    int64_t vocab_ = 0;
    size_t row_bytes_ = 0;
};

} // namespace nn
