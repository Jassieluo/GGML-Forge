#include "nn/core/parameter.h"
#include "tensor/tensor.h"

#include <stdexcept>
#include <utility>

namespace nn {

Parameter::Sensitivity Parameter::default_sensitivity(Usage usage) noexcept {
    switch (usage) {
        case Usage::embedding_weight:
        case Usage::norm_affine:
        case Usage::bias:
        case Usage::scalar:
        case Usage::relative_position:
        case Usage::lookup_table:
            return Sensitivity::high;
        default:
            return Sensitivity::normal;
    }
}

Parameter Parameter::required(
    std::optional<tensor::Shape> shape,
    Usage usage,
    std::optional<Sensitivity> sensitivity) {
    return Parameter({std::move(shape), Presence::required, usage,
                      sensitivity.value_or(default_sensitivity(usage))});
}

Parameter Parameter::optional(
    std::optional<tensor::Shape> shape,
    Usage usage,
    std::optional<Sensitivity> sensitivity) {
    return Parameter({std::move(shape), Presence::optional, usage,
                      sensitivity.value_or(default_sensitivity(usage))});
}

ggml_ops_ext::ops_storage_capability Parameter::storage_capability() const noexcept {
    return ggml_ops_ext::ops_direct_storage_capability(spec_.usage);
}

bool Parameter::supports_direct_storage(ggml_type type) const noexcept {
    return storage_capability().supports(type);
}

ggml_tensor* Parameter::tensor() const {
    if (!tensor_) throw std::logic_error("parameter is not bound");
    return tensor_;
}

void Parameter::tie(Parameter& parameter) {
    if (&parameter == this) throw std::invalid_argument("parameter cannot be tied to itself");
    if (is_bound()) throw std::logic_error("bound parameter cannot be tied");
    if (parameter.is_tied()) throw std::invalid_argument("parameter tie chains are not supported");
    if (spec_.logical_shape && parameter.spec_.logical_shape &&
        *spec_.logical_shape != *parameter.spec_.logical_shape) {
        throw std::invalid_argument("tied parameters have incompatible logical shapes");
    }
    tied_to_ = &parameter;
}

void Parameter::resolve_tie() {
    if (!tied_to_) throw std::logic_error("parameter is not tied");
    if (!tied_to_->is_bound()) throw std::logic_error("tied parameter target is not bound");
    tensor_ = tied_to_->tensor_;
    logical_shape_ = tied_to_->logical_shape_;
    layout_ = tied_to_->layout_;
    storage_owner_ = tied_to_->storage_owner_;
}

void Parameter::bind(ggml_tensor* tensor) {
    if (!tensor) throw std::invalid_argument("parameter tensor cannot be null");
    tensor::Shape shape;
    const int rank = ggml_n_dims(tensor);
    shape.reserve(static_cast<size_t>(rank));
    for (int dim = 0; dim < rank; ++dim) shape.push_back(tensor->ne[dim]);
    bind(tensor, std::move(shape));
}

void Parameter::bind(const tensor::Tensor& tensor_val) {
    if (!tensor_val.defined()) {
        throw std::invalid_argument("parameter tensor cannot be empty");
    }
    bind(tensor_val.raw());
}

void Parameter::bind(
    ggml_tensor* tensor,
    tensor::Shape logical_shape,
    tensor::Layout layout,
    std::shared_ptr<const void> owner) {
    if (!tensor) throw std::invalid_argument("parameter tensor cannot be null");
    if (is_bound()) throw std::logic_error("parameter is already bound");
    if (tied_to_) throw std::logic_error("tied parameter must be resolved from its target");
    if (spec_.logical_shape && *spec_.logical_shape != logical_shape) {
        throw std::invalid_argument("parameter logical shape does not match its specification");
    }
    tensor_ = tensor;
    logical_shape_ = std::move(logical_shape);
    layout_ = std::move(layout);
    storage_owner_ = std::move(owner);
}

void Parameter::clear() noexcept {
    tensor_ = nullptr;
    logical_shape_.clear();
    layout_ = tensor::Layout::identity();
    storage_owner_.reset();
}

} // namespace nn
