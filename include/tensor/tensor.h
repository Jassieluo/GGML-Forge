#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "tensor/types.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tensor {

class Context;

class Tensor {
public:
    Tensor() = default;

    static Tensor from_ggml(Context& ctx, ggml_tensor* raw);
    static Tensor from_ggml(Context& ctx, ggml_tensor* raw, Shape pt_shape);
    static Tensor create(Context& ctx, const std::string& name, const Shape& pt_shape, ggml_type type);

    bool defined() const noexcept { return raw_ != nullptr; }
    explicit operator bool() const noexcept { return defined(); }

    ggml_tensor* raw() const noexcept { return raw_; }
    Context* ctx() const noexcept { return ctx_; }
    const Shape& shape() const noexcept { return shape_; }
    int ndim() const noexcept { return static_cast<int>(shape_.size()); }
    int64_t size(int dim) const;
    int64_t numel() const noexcept;
    ggml_type dtype() const noexcept { return raw_ != nullptr ? raw_->type : GGML_TYPE_COUNT; }
    size_t nbytes() const noexcept { return raw_ != nullptr ? ggml_nbytes(raw_) : 0; }
    bool is_contiguous() const noexcept;

    ggml_tensor* as_ggml_1d() const;
    ggml_tensor* as_ggml_2d() const;
    ggml_tensor* as_ggml_3d() const;
    ggml_tensor* as_ggml_4d() const;
    ggml_tensor* as_ggml_nd() const;

    Tensor contiguous() const;
    Tensor pin(ggml_backend_t target) const;

    Tensor reshape(Shape new_shape) const;
    Tensor view(Shape new_shape) const;
    Tensor unsqueeze(int dim) const;
    Tensor squeeze(int dim = INT_MIN) const;
    Tensor flatten(int start_dim = 0, int end_dim = -1) const;

    Tensor transpose(int dim0, int dim1) const;
    Tensor permute(const Shape& order) const;
    Tensor slice(int dim, int64_t start, int64_t end) const;
    std::vector<Tensor> chunk(int chunks, int dim = -1) const;
    static Tensor cat(const std::vector<Tensor>& tensors, int dim = 0);

    Tensor silu() const;
    Tensor gelu() const;
    Tensor relu() const;
    Tensor sigmoid() const;
    Tensor tanh() const;
    Tensor exp() const;
    Tensor sqrt() const;
    Tensor abs() const;
    Tensor cast(ggml_type target_type) const;
    Tensor softmax(int dim = -1) const;

    Tensor matmul(const Tensor& other) const;

    Tensor operator-() const;
    Tensor operator+(const Tensor& other) const;
    Tensor operator-(const Tensor& other) const;
    Tensor operator*(const Tensor& other) const;
    Tensor operator/(const Tensor& other) const;

    Tensor operator+(float scalar) const;
    Tensor operator-(float scalar) const;
    Tensor operator*(float scalar) const;
    Tensor operator/(float scalar) const;

private:
    friend class Context;

    Tensor(Context* ctx, ggml_tensor* raw, Shape shape, bool contiguous = true)
        : raw_(raw), ctx_(ctx), shape_(std::move(shape)), contiguous_(contiguous) {}

    ggml_tensor* raw_ = nullptr;
    Context* ctx_ = nullptr;
    Shape shape_;
    bool contiguous_ = true;

    Context& require_ctx(const char* op_name) const;
    int normalize_dim(int dim, bool allow_end = false) const;
    static void check_same_context(const Tensor& a, const Tensor& b, const char* op);
    Tensor unary_op(ggml_tensor* (*fn)(ggml_context*, ggml_tensor*), const char* op_name) const;
    Tensor binary_op(const Tensor& other, int op_kind) const;
};

inline Tensor operator+(float scalar, const Tensor& tensor_val) { return tensor_val + scalar; }
inline Tensor operator*(float scalar, const Tensor& tensor_val) { return tensor_val * scalar; }

} // namespace tensor
