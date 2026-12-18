#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "runtime/policy.h"
#include "tensor/tensor.h"
#include "tensor/types.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tensor {

class Context;

namespace detail {

struct ConstantEntry {
    ggml_tensor* tensor = nullptr;
    std::vector<uint8_t> bytes;
};

struct ContextStorage {
    Context* owner = nullptr;
    std::vector<ggml_context*> slabs;
    size_t next_slab_tensors = 2048;
    ggml_backend_t backend = nullptr;
    runtime::ComputePolicy compute_policy{};
    std::vector<ggml_tensor*> inputs;
    std::vector<ConstantEntry> constants;
    std::vector<std::pair<ggml_tensor*, ggml_backend_t>> pinned_backends;

    ~ContextStorage();

    ggml_context* active_slab() const noexcept;
    void ensure_capacity(size_t reserve_tensors = 256);
    void reset();
};

} // namespace detail

class Context {
public:
    explicit Context(
        ggml_backend_t backend = nullptr,
        runtime::ComputePolicy policy = runtime::ComputePolicy::default_policy());
    ~Context();

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&& other) noexcept;
    Context& operator=(Context&& other) noexcept;

    ggml_context* native_handle(size_t reserve_tensors = 256);
    void ensure_capacity(size_t reserve_tensors = 256);

    ggml_backend_t backend() const noexcept;
    void set_backend(ggml_backend_t backend) noexcept;

    class BackendGuard {
    public:
        BackendGuard() noexcept = default;
        BackendGuard(Context* context, ggml_backend_t target) noexcept;
        BackendGuard(const BackendGuard&) = delete;
        BackendGuard& operator=(const BackendGuard&) = delete;
        BackendGuard(BackendGuard&& other) noexcept;
        BackendGuard& operator=(BackendGuard&& other) noexcept;
        ~BackendGuard();

    private:
        void restore() noexcept;

        std::weak_ptr<detail::ContextStorage> storage_;
        ggml_backend_t prev_ = nullptr;
        bool active_ = false;
    };

    BackendGuard use_backend(ggml_backend_t target) noexcept {
        return BackendGuard(this, target);
    }

    void pin_backend(ggml_tensor* tensor_ptr, ggml_backend_t target);
    const std::vector<std::pair<ggml_tensor*, ggml_backend_t>>& pinned_backends() const noexcept;
    void clear_pinned_backends() noexcept;

    const runtime::ComputePolicy& compute_policy() const noexcept;
    void set_compute_policy(const runtime::ComputePolicy& policy) noexcept;

    Tensor wrap(ggml_tensor* raw);
    Tensor wrap(ggml_tensor* raw, Shape pt_shape);

    Tensor empty(const std::string& name, const Shape& pt_shape, ggml_type type);

    template <typename T>
    Tensor empty(const std::string& name, const Shape& pt_shape) {
        return empty(name, pt_shape, type_of<T>());
    }

    Tensor input(const std::string& name, const Shape& pt_shape, ggml_type type);

    template <typename T>
    Tensor input(const std::string& name, const Shape& pt_shape) {
        return input(name, pt_shape, type_of<T>());
    }

    template <typename T>
    Tensor constant(const std::string& name, const Shape& pt_shape, const T* data, size_t count) {
        Tensor result = empty(name, pt_shape, type_of<T>());
        const int64_t expected_elements = result.numel();
        const size_t actual_count = count == 0 ? static_cast<size_t>(expected_elements) : count;
        if (actual_count != static_cast<size_t>(expected_elements)) {
            throw std::invalid_argument("tensor::Context::constant element count mismatch");
        }
        const size_t bytes = actual_count * sizeof(T);
        if (bytes != result.nbytes()) {
            throw std::invalid_argument("tensor::Context::constant byte size mismatch");
        }
        if (bytes != 0 && data == nullptr) {
            throw std::invalid_argument("tensor::Context::constant data cannot be null");
        }
        record_constant(result.raw(), data, bytes);
        return result;
    }

    template <typename T>
    Tensor constant(const std::string& name, const Shape& pt_shape, std::span<const T> data) {
        return constant<T>(name, pt_shape, data.data(), data.size());
    }

    template <typename T>
    Tensor constant(const std::string& name, const Shape& pt_shape, const std::vector<T>& data) {
        return constant<T>(name, pt_shape, data.data(), data.size());
    }

    template <typename T>
    Tensor constant(const std::string& name, const Shape& pt_shape, data::Copied<T> data) {
        return constant<T>(name, pt_shape, data.data, data.count);
    }

    template <typename T>
    Tensor zeros(const std::string& name, const Shape& pt_shape) {
        Tensor result = empty(name, pt_shape, type_of<T>());
        record_zero_constant(result.raw());
        return result;
    }

    template <typename T>
    Tensor ones(const std::string& name, const Shape& pt_shape) {
        return full<T>(name, pt_shape, static_cast<T>(1));
    }

    template <typename T>
    Tensor arange(const std::string& name, T start, T end, T step = static_cast<T>(1)) {
        if (step == static_cast<T>(0)) {
            throw std::invalid_argument("tensor::Context::arange: step cannot be zero");
        }
        std::vector<T> values;
        if constexpr (std::is_floating_point_v<T>) {
            for (T v = start; step > static_cast<T>(0) ? (v < end) : (v > end); v += step) {
                values.push_back(v);
            }
        } else {
            for (T v = start; step > static_cast<T>(0) ? (v < end) : (v > end); v = static_cast<T>(v + step)) {
                values.push_back(v);
            }
        }
        if (values.empty()) {
            throw std::invalid_argument("tensor::Context::arange: empty range is not supported in ggml");
        }
        return constant<T>(name, {static_cast<int64_t>(values.size())}, values);
    }

    template <typename T>
    Tensor arange(const std::string& name, T end) {
        return arange<T>(name, static_cast<T>(0), end, static_cast<T>(1));
    }

    template <typename T>
    Tensor full(const std::string& name, const Shape& pt_shape, T value) {
        Tensor result = empty(name, pt_shape, type_of<T>());
        const size_t count = static_cast<size_t>(result.numel());
        std::vector<T> buffer(count, value);
        record_constant(result.raw(), buffer.data(), buffer.size() * sizeof(T));
        return result;
    }

    void reset();

    std::shared_ptr<detail::ContextStorage> storage() const noexcept { return storage_; }

    static size_t count_reachable_nodes(const std::vector<ggml_tensor*>& outputs);
    static std::pair<ggml_context*, ggml_cgraph*> build_cgraph_exact(
        const std::vector<ggml_tensor*>& outputs);

    template <typename T>
    static constexpr ggml_type type_of() {
        if constexpr (std::is_same_v<T, float>) {
            return GGML_TYPE_F32;
        } else if constexpr (std::is_same_v<T, double>) {
            return GGML_TYPE_F64;
        } else if constexpr (std::is_same_v<T, ggml_fp16_t>) {
            return GGML_TYPE_F16;
        } else if constexpr (std::is_same_v<T, int8_t>) {
            return GGML_TYPE_I8;
        } else if constexpr (std::is_same_v<T, int16_t>) {
            return GGML_TYPE_I16;
        } else if constexpr (std::is_same_v<T, int32_t>) {
            return GGML_TYPE_I32;
        } else if constexpr (std::is_same_v<T, int64_t>) {
            return GGML_TYPE_I64;
        } else {
            static_assert(!std::is_same_v<T, T>, "unsupported tensor element type");
        }
    }

private:
    std::shared_ptr<detail::ContextStorage> storage_;

    detail::ContextStorage& require_storage() const;
    ggml_tensor* create_raw_ggml_tensor(
        const std::string& name, const Shape& ggml_shape, ggml_type type);
    void record_constant(ggml_tensor* target, const void* data, size_t bytes);
    void record_zero_constant(ggml_tensor* target);

    friend class Tensor;
    friend Tensor zeros_like(const Tensor& like, Context* ctx, const std::string& name);
};

Context& require_context(const Tensor& value);

template <typename... Rest>
Context& require_same_context(const Tensor& first, const Rest&... rest) {
    Context& base = require_context(first);
    auto check_one = [&](const Tensor& other) {
        if (!other.defined()) {
            return;
        }
        Context* other_ctx = other.ctx();
        if (other_ctx == nullptr) {
            throw std::logic_error("tensor::Tensor operand has no active tensor::Context");
        }
        if (other_ctx != &base) {
            throw std::invalid_argument(
                "tensor::Tensor operands belong to different tensor::Context instances");
        }
    };
    (check_one(rest), ...);
    return base;
}

Tensor empty_like(const Tensor& like, Context* ctx = nullptr, const std::string& name = {});
Tensor zeros_like(const Tensor& like, Context* ctx = nullptr, const std::string& name = {});
Tensor ones_like(const Tensor& like, Context* ctx = nullptr, const std::string& name = {});

template <typename T>
Tensor full_like(
    const Tensor& like, T value, Context* ctx = nullptr, const std::string& name = {}
) {
    if (!like.defined()) {
        throw std::invalid_argument("tensor::full_like: reference tensor is undefined");
    }
    Context& target = ctx != nullptr ? *ctx : require_context(like);
    return target.full<T>(name, like.shape(), value);
}

} // namespace tensor
