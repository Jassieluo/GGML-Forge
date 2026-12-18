#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "tensor/types.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tensor {

class Context;

namespace detail {
struct ContextStorage;
}

class Tensor {
public:
    Tensor() = default;

    static Tensor from_ggml(Context& ctx, ggml_tensor* raw);
    static Tensor from_ggml(Context& ctx, ggml_tensor* raw, Shape pt_shape);
    static Tensor create(Context& ctx, const std::string& name, const Shape& pt_shape, ggml_type type);

    bool defined() const noexcept { return raw_ != nullptr; }
    explicit operator bool() const noexcept { return defined(); }

    ggml_tensor* raw() const noexcept { return raw_; }
    Context* ctx() const noexcept;
    const Shape& shape() const noexcept { return shape_; }
    const Shape& size() const noexcept { return shape_; }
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
    Tensor clone() const;
    Tensor pin(ggml_backend_t target) const;

    Tensor reshape(Shape new_shape) const;
    Tensor view(Shape new_shape) const;
    Tensor unsqueeze(int dim) const;
    Tensor squeeze(int dim = INT_MIN) const;
    Tensor flatten(int start_dim = 0, int end_dim = -1) const;
    Tensor unflatten(int dim, Shape sizes) const;

    Tensor transpose(int dim0, int dim1) const;
    Tensor t() const;
    Tensor mT() const;
    Tensor movedim(int source, int destination) const;
    Tensor permute(const Shape& order) const;
    Tensor expand(Shape sizes) const;
    Tensor expand_as(const Tensor& other) const;
    Tensor repeat(Shape repeats) const;
    Tensor slice(int dim, int64_t start = 0, int64_t end = INT64_MAX, int64_t step = 1) const;
    Tensor narrow(int dim, int64_t start, int64_t length) const;
    Tensor select(int dim, int64_t index) const;
    Tensor index_select(int dim, const Tensor& index) const;
    std::vector<Tensor> chunk(int chunks, int dim = 0) const;
    std::vector<Tensor> split(int64_t split_size, int dim = 0) const;
    std::vector<Tensor> split(const std::vector<int64_t>& sections, int dim = 0) const;
    std::vector<Tensor> unbind(int dim = 0) const;
    Tensor roll(int64_t shift, int dim) const;
    Tensor flip(const std::vector<int>& dims) const;
    static Tensor cat(const std::vector<Tensor>& tensors, int dim = 0);
    static Tensor stack(const std::vector<Tensor>& tensors, int dim = 0);

    Tensor silu() const;
    Tensor gelu() const;
    Tensor gelu_erf() const;
    Tensor gelu_quick() const;
    Tensor relu() const;
    Tensor leaky_relu(float negative_slope = 0.01f) const;
    Tensor elu() const;
    Tensor sigmoid() const;
    Tensor tanh() const;
    Tensor neg() const;
    Tensor exp() const;
    Tensor log() const;
    Tensor log1p() const;
    Tensor sin() const;
    Tensor cos() const;
    Tensor sqrt() const;
    Tensor rsqrt() const;
    Tensor square() const;
    Tensor pow(float exponent) const;
    Tensor abs() const;
    Tensor round() const;
    Tensor floor() const;
    Tensor ceil() const;
    Tensor sign() const;
    Tensor clamp(float min_val, float max_val) const;
    Tensor clamp_min(float min_val) const;
    Tensor clamp_max(float max_val) const;
    Tensor cast(ggml_type target_type) const;
    Tensor to(ggml_type target_type) const { return cast(target_type); }
    Tensor softmax(int dim = -1) const;
    Tensor log_softmax(int dim = -1) const;

    Tensor sum() const;
    Tensor sum(int dim, bool keepdim = false) const;
    Tensor mean() const;
    Tensor mean(int dim, bool keepdim = false) const;
    Tensor var(bool unbiased = true) const;
    Tensor var(int dim, bool unbiased = true, bool keepdim = false) const;
    Tensor std(bool unbiased = true) const;
    Tensor std(int dim, bool unbiased = true, bool keepdim = false) const;
    Tensor argmax() const;
    Tensor argmax(int dim, bool keepdim = false) const;
    Tensor cumsum(int dim = -1) const;

    Tensor matmul(const Tensor& other) const;
    Tensor bmm(const Tensor& other) const;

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

    Tensor(Context* ctx, ggml_tensor* raw, Shape shape, bool contiguous = true);

    ggml_tensor* raw_ = nullptr;
    std::weak_ptr<detail::ContextStorage> storage_;
    Shape shape_;
    bool contiguous_ = true;

    Context& require_ctx(const char* op_name) const;
    int normalize_dim(int dim, bool allow_end = false) const;
    static void check_same_context(const Tensor& a, const Tensor& b, const char* op);
    Tensor unary_op(ggml_tensor* (*fn)(ggml_context*, ggml_tensor*), const char* op_name) const;
    Tensor reduce_dim_op(
        int dim,
        bool keepdim,
        ggml_tensor* (*fn)(ggml_context*, ggml_tensor*),
        const char* op_name) const;
    Tensor binary_op(const Tensor& other, int op_kind) const;
};

inline Tensor operator+(float scalar, const Tensor& tensor_val) { return tensor_val + scalar; }
Tensor operator-(float scalar, const Tensor& tensor_val);
inline Tensor operator*(float scalar, const Tensor& tensor_val) { return tensor_val * scalar; }
Tensor operator/(float scalar, const Tensor& tensor_val);

inline Tensor cat(const std::vector<Tensor>& tensors, int dim = 0) { return Tensor::cat(tensors, dim); }
inline Tensor stack(const std::vector<Tensor>& tensors, int dim = 0) { return Tensor::stack(tensors, dim); }

} // namespace tensor
