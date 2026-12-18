#include "tensor/context.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace tensor {

namespace {

void validate_ggml_shape(const Shape& shape) {
    if (shape.size() > GGML_MAX_DIMS) {
        throw std::invalid_argument("tensor shape exceeds GGML_MAX_DIMS");
    }
    for (int64_t dimension : shape) {
        if (dimension < 0) {
            throw std::invalid_argument("tensor dimensions cannot be negative");
        }
    }
}

Shape normalize_ggml_shape(const Shape& shape) {
    validate_ggml_shape(shape);
    return shape.empty() ? Shape{1} : shape;
}

Shape pt_to_ggml_dims_4d(const Shape& pt_shape) {
    for (int64_t d : pt_shape) {
        if (d < 0) {
            throw std::invalid_argument("tensor dimensions cannot be negative");
        }
    }
    if (pt_shape.empty()) {
        return {1};
    }
    if (pt_shape.size() <= GGML_MAX_DIMS) {
        Shape g(pt_shape.size());
        for (size_t i = 0; i < pt_shape.size(); ++i) {
            g[i] = pt_shape[pt_shape.size() - 1 - i];
        }
        return g;
    }
    const size_t n = pt_shape.size();
    int64_t outer = 1;
    for (size_t i = 0; i <= n - 4; ++i) {
        outer *= pt_shape[i];
    }
    return {pt_shape[n - 1], pt_shape[n - 2], pt_shape[n - 3], outer};
}

} // namespace

namespace detail {

ContextStorage::~ContextStorage() {
    reset();
}

ggml_context* ContextStorage::active_slab() const noexcept {
    return slabs.empty() ? nullptr : slabs.back();
}

void ContextStorage::ensure_capacity(size_t reserve_tensors) {
    const size_t overhead = ggml_tensor_overhead();
    const size_t required = std::max<size_t>(reserve_tensors, 32) * overhead;
    ggml_context* cur = active_slab();
    if (cur != nullptr) {
        const size_t mem_total = ggml_get_mem_size(cur);
        const size_t mem_used = ggml_used_mem(cur);
        const size_t mem_free = mem_total > mem_used ? mem_total - mem_used : 0;
        if (mem_free >= required) {
            return;
        }
    }

    const size_t slab_tensors = std::max<size_t>(next_slab_tensors, reserve_tensors * 2);
    const size_t slab_bytes = slab_tensors * overhead;
    ggml_context* next = ggml_init({slab_bytes, nullptr, true});
    if (next == nullptr) {
        throw std::runtime_error("tensor::Context: failed to allocate ggml metadata slab");
    }
    slabs.push_back(next);
    next_slab_tensors = std::min<size_t>(slab_tensors * 2, 131072);
}

void ContextStorage::reset() {
    inputs.clear();
    constants.clear();
    pinned_backends.clear();
    for (ggml_context* slab : slabs) {
        if (slab != nullptr) {
            ggml_free(slab);
        }
    }
    slabs.clear();
    next_slab_tensors = 2048;
}

} // namespace detail

Context::Context(ggml_backend_t backend, runtime::ComputePolicy policy)
    : storage_(std::make_shared<detail::ContextStorage>()) {
    storage_->owner = this;
    storage_->backend = backend;
    storage_->compute_policy = policy;
    storage_->ensure_capacity(256);
}

Context::~Context() {
    if (storage_ && storage_->owner == this) {
        storage_->owner = nullptr;
    }
}

Context::Context(Context&& other) noexcept
    : storage_(std::move(other.storage_)) {
    if (storage_) {
        storage_->owner = this;
    }
}

Context& Context::operator=(Context&& other) noexcept {
    if (this != &other) {
        if (storage_ && storage_->owner == this) {
            storage_->owner = nullptr;
        }
        storage_ = std::move(other.storage_);
        if (storage_) {
            storage_->owner = this;
        }
    }
    return *this;
}

detail::ContextStorage& Context::require_storage() const {
    if (!storage_) {
        throw std::logic_error("cannot use a moved-from tensor::Context");
    }
    return *storage_;
}

ggml_context* Context::native_handle(size_t reserve_tensors) {
    detail::ContextStorage& st = require_storage();
    st.ensure_capacity(reserve_tensors);
    return st.active_slab();
}

void Context::ensure_capacity(size_t reserve_tensors) {
    require_storage().ensure_capacity(reserve_tensors);
}

ggml_backend_t Context::backend() const noexcept {
    return storage_ ? storage_->backend : nullptr;
}

void Context::set_backend(ggml_backend_t backend) noexcept {
    if (storage_) {
        storage_->backend = backend;
    }
}

Context::BackendGuard::BackendGuard(Context* context, ggml_backend_t target) noexcept {
    if (context != nullptr && target != nullptr) {
        storage_ = context->storage();
        prev_ = context->backend();
        context->set_backend(target);
        active_ = true;
    }
}

Context::BackendGuard::BackendGuard(BackendGuard&& other) noexcept
    : storage_(std::move(other.storage_)),
      prev_(std::exchange(other.prev_, nullptr)),
      active_(std::exchange(other.active_, false)) {}

Context::BackendGuard& Context::BackendGuard::operator=(BackendGuard&& other) noexcept {
    if (this != &other) {
        restore();
        storage_ = std::move(other.storage_);
        prev_ = std::exchange(other.prev_, nullptr);
        active_ = std::exchange(other.active_, false);
    }
    return *this;
}

Context::BackendGuard::~BackendGuard() {
    restore();
}

void Context::BackendGuard::restore() noexcept {
    if (active_) {
        std::shared_ptr<detail::ContextStorage> st = storage_.lock();
        if (st != nullptr) {
            st->backend = prev_;
        }
    }
    storage_.reset();
    active_ = false;
}

void Context::pin_backend(ggml_tensor* tensor_ptr, ggml_backend_t target) {
    if (tensor_ptr != nullptr && target != nullptr) {
        require_storage().pinned_backends.emplace_back(tensor_ptr, target);
    }
}

const std::vector<std::pair<ggml_tensor*, ggml_backend_t>>& Context::pinned_backends() const noexcept {
    static const std::vector<std::pair<ggml_tensor*, ggml_backend_t>> kEmpty;
    return storage_ ? storage_->pinned_backends : kEmpty;
}

void Context::clear_pinned_backends() noexcept {
    if (storage_) {
        storage_->pinned_backends.clear();
    }
}

const runtime::ComputePolicy& Context::compute_policy() const noexcept {
    static constexpr runtime::ComputePolicy kDefault{};
    return storage_ ? storage_->compute_policy : kDefault;
}

void Context::set_compute_policy(const runtime::ComputePolicy& policy) noexcept {
    if (storage_) {
        storage_->compute_policy = policy;
    }
}

ggml_tensor* Context::create_raw_ggml_tensor(
    const std::string& name, const Shape& ggml_shape, ggml_type type
) {
    if (name.size() >= GGML_MAX_NAME) {
        throw std::invalid_argument("tensor name exceeds GGML_MAX_NAME");
    }
    const Shape normalized = normalize_ggml_shape(ggml_shape);
    ggml_context* gctx = native_handle(64);
    ggml_tensor* raw = ggml_new_tensor(
        gctx, type, static_cast<int>(normalized.size()), normalized.data());
    if (raw == nullptr) {
        throw std::runtime_error("tensor::Context: failed to create ggml tensor");
    }
    if (!name.empty()) {
        ggml_set_name(raw, name.c_str());
    }
    return raw;
}

Tensor Context::wrap(ggml_tensor* raw) {
    return Tensor::from_ggml(*this, raw);
}

Tensor Context::wrap(ggml_tensor* raw, Shape pt_shape) {
    return Tensor::from_ggml(*this, raw, std::move(pt_shape));
}

Tensor Context::empty(const std::string& name, const Shape& pt_shape, ggml_type type) {
    const Shape ggml_dims = pt_to_ggml_dims_4d(pt_shape);
    ggml_tensor* raw = create_raw_ggml_tensor(name, ggml_dims, type);
    return Tensor(this, raw, pt_shape, true);
}

Tensor Context::input(const std::string& name, const Shape& pt_shape, ggml_type type) {
    Tensor result = empty(name, pt_shape, type);
    ggml_set_input(result.raw());
    require_storage().inputs.push_back(result.raw());
    return result;
}

void Context::record_constant(ggml_tensor* target, const void* data, size_t bytes) {
    detail::ConstantEntry entry;
    entry.tensor = target;
    entry.bytes.resize(bytes);
    if (bytes != 0 && data != nullptr) {
        std::memcpy(entry.bytes.data(), data, bytes);
    }
    require_storage().constants.push_back(std::move(entry));
}

void Context::record_zero_constant(ggml_tensor* target) {
    detail::ConstantEntry entry;
    entry.tensor = target;
    entry.bytes.assign(ggml_nbytes(target), uint8_t{0});
    require_storage().constants.push_back(std::move(entry));
}

void Context::reset() {
    detail::ContextStorage& st = require_storage();
    st.reset();
    st.ensure_capacity(256);
}

size_t Context::count_reachable_nodes(const std::vector<ggml_tensor*>& outputs) {
    std::unordered_set<const ggml_tensor*> visited;
    std::vector<const ggml_tensor*> stack;
    visited.reserve(256);
    stack.reserve(256);

    for (ggml_tensor* out : outputs) {
        if (out != nullptr && visited.insert(out).second) {
            stack.push_back(out);
        }
    }

    while (!stack.empty()) {
        const ggml_tensor* cur = stack.back();
        stack.pop_back();
        if (cur->view_src != nullptr && visited.insert(cur->view_src).second) {
            stack.push_back(cur->view_src);
        }
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const ggml_tensor* src = cur->src[i];
            if (src != nullptr && visited.insert(src).second) {
                stack.push_back(src);
            }
        }
    }
    return visited.size();
}

std::pair<ggml_context*, ggml_cgraph*> Context::build_cgraph_exact(
    const std::vector<ggml_tensor*>& outputs
) {
    if (outputs.empty()) {
        throw std::invalid_argument("tensor::Context::build_cgraph_exact: outputs cannot be empty");
    }
    for (ggml_tensor* out : outputs) {
        if (out == nullptr) {
            throw std::invalid_argument("tensor::Context::build_cgraph_exact: output tensor cannot be null");
        }
    }

    const size_t reachable = count_reachable_nodes(outputs);
    const size_t capacity = std::max<size_t>(reachable + 16, 64);
    const size_t graph_bytes = ggml_graph_overhead_custom(capacity, false) + GGML_MEM_ALIGN;

    ggml_context* graph_ctx = ggml_init({graph_bytes, nullptr, true});
    if (graph_ctx == nullptr) {
        throw std::runtime_error("tensor::Context: failed to allocate exact ggml_cgraph context");
    }

    ggml_cgraph* cgraph = ggml_new_graph_custom(graph_ctx, capacity, false);
    if (cgraph == nullptr) {
        ggml_free(graph_ctx);
        throw std::runtime_error("tensor::Context: failed to create ggml_cgraph");
    }

    for (ggml_tensor* out : outputs) {
        ggml_set_output(out);
        ggml_build_forward_expand(cgraph, out);
    }
    return {graph_ctx, cgraph};
}

Context& require_context(const Tensor& value) {
    if (!value.defined()) {
        throw std::invalid_argument("tensor::require_context: tensor is undefined");
    }
    Context* ctx = value.ctx();
    if (ctx == nullptr) {
        throw std::logic_error("tensor::require_context: tensor has no active tensor::Context");
    }
    return *ctx;
}

Tensor empty_like(const Tensor& like, Context* ctx, const std::string& name) {
    if (!like.defined()) {
        throw std::invalid_argument("tensor::empty_like: reference tensor is undefined");
    }
    Context& target = ctx != nullptr ? *ctx : require_context(like);
    return target.empty(name, like.shape(), like.dtype());
}

Tensor zeros_like(const Tensor& like, Context* ctx, const std::string& name) {
    if (!like.defined()) {
        throw std::invalid_argument("tensor::zeros_like: reference tensor is undefined");
    }
    Context& target = ctx != nullptr ? *ctx : require_context(like);
    Tensor result = target.empty(name, like.shape(), like.dtype());
    target.record_zero_constant(result.raw());
    return result;
}

Tensor ones_like(const Tensor& like, Context* ctx, const std::string& name) {
    if (!like.defined()) {
        throw std::invalid_argument("tensor::ones_like: reference tensor is undefined");
    }
    Context& target = ctx != nullptr ? *ctx : require_context(like);
    switch (like.dtype()) {
        case GGML_TYPE_F32:
            return target.full<float>(name, like.shape(), 1.0f);
        case GGML_TYPE_F16:
            return target.full<ggml_fp16_t>(name, like.shape(), ggml_fp32_to_fp16(1.0f));
        case GGML_TYPE_F64:
            return target.full<double>(name, like.shape(), 1.0);
        case GGML_TYPE_I8:
            return target.full<int8_t>(name, like.shape(), int8_t{1});
        case GGML_TYPE_I16:
            return target.full<int16_t>(name, like.shape(), int16_t{1});
        case GGML_TYPE_I32:
            return target.full<int32_t>(name, like.shape(), int32_t{1});
        case GGML_TYPE_I64:
            return target.full<int64_t>(name, like.shape(), int64_t{1});
        default:
            throw std::invalid_argument("tensor::ones_like: unsupported tensor dtype");
    }
}

} // namespace tensor
