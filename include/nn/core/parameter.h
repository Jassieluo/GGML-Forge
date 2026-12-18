#pragma once

#include "ggml.h"
#include "io/model_schema.h"
#include "ops/contracts/quantization.h"
#include "tensor/types.h"

#include <memory>
#include <optional>
#include <utility>

namespace tensor {
class Tensor;
}

namespace nn {

class Parameter {
public:
    using Usage = ggml_ops_ext::ops_parameter_usage;
    using Presence = io::ParameterPresence;
    using Sensitivity = io::ParameterSensitivity;

    struct Spec {
        std::optional<tensor::Shape> logical_shape;
        Presence presence = Presence::required;
        Usage usage = Usage::generic;
        Sensitivity sensitivity = Sensitivity::normal;
    };

    Parameter() = default;
    explicit Parameter(Spec spec) : spec_(std::move(spec)) {}
    ~Parameter() = default;

    Parameter(const Parameter&) = delete;
    Parameter& operator=(const Parameter&) = delete;

    Parameter(Parameter&& other) noexcept
        : spec_(std::move(other.spec_)),
          tensor_(std::exchange(other.tensor_, nullptr)),
          logical_shape_(std::move(other.logical_shape_)),
          layout_(std::move(other.layout_)),
          tied_to_(std::exchange(other.tied_to_, nullptr)),
          storage_owner_(std::move(other.storage_owner_)) {
        other.layout_ = tensor::Layout::identity();
    }

    Parameter& operator=(Parameter&& other) noexcept {
        if (this != &other) {
            spec_ = std::move(other.spec_);
            tensor_ = std::exchange(other.tensor_, nullptr);
            logical_shape_ = std::move(other.logical_shape_);
            layout_ = std::move(other.layout_);
            other.layout_ = tensor::Layout::identity();
            tied_to_ = std::exchange(other.tied_to_, nullptr);
            storage_owner_ = std::move(other.storage_owner_);
        }
        return *this;
    }

    static Sensitivity default_sensitivity(Usage usage) noexcept;

    static Parameter required(
        std::optional<tensor::Shape> shape = std::nullopt,
        Usage usage = Usage::generic,
        std::optional<Sensitivity> sensitivity = std::nullopt);
    static Parameter optional(
        std::optional<tensor::Shape> shape = std::nullopt,
        Usage usage = Usage::generic,
        std::optional<Sensitivity> sensitivity = std::nullopt);

    bool is_bound() const noexcept { return tensor_ != nullptr; }
    bool is_required() const noexcept { return spec_.presence == Presence::required; }
    bool is_tied() const noexcept { return tied_to_ != nullptr; }
    Sensitivity sensitivity() const noexcept { return spec_.sensitivity; }
    Parameter& set_sensitivity(Sensitivity value) noexcept {
        spec_.sensitivity = value;
        return *this;
    }
    Parameter& set_logical_shape(std::optional<tensor::Shape> shape) {
        spec_.logical_shape = std::move(shape);
        return *this;
    }
    Parameter& set_presence(Presence value) noexcept {
        spec_.presence = value;
        return *this;
    }

    const Spec& spec() const noexcept { return spec_; }
    ggml_tensor* local_tensor() const noexcept { return tensor_; }
    ggml_tensor* tensor() const;
    const tensor::Shape& logical_shape() const noexcept { return logical_shape_; }
    const tensor::Layout& layout() const noexcept { return layout_; }
    ggml_type storage_type() const noexcept { return tensor_ ? tensor_->type : GGML_TYPE_COUNT; }
    ggml_ops_ext::ops_storage_capability storage_capability() const noexcept;
    bool supports_direct_storage(ggml_type type) const noexcept;

    void tie(Parameter& parameter);
    void resolve_tie();
    void bind(ggml_tensor* tensor);
    void bind(const tensor::Tensor& tensor_val);
    void bind(
        ggml_tensor* tensor,
        tensor::Shape logical_shape,
        tensor::Layout layout = tensor::Layout::identity(),
        std::shared_ptr<const void> owner = {});
    void clear() noexcept;

private:
    Spec spec_;
    ggml_tensor* tensor_ = nullptr;
    tensor::Shape logical_shape_;
    tensor::Layout layout_ = tensor::Layout::identity();
    Parameter* tied_to_ = nullptr;
    std::shared_ptr<const void> storage_owner_;
};

} // namespace nn
