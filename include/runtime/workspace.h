#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "runtime/policy.h"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace runtime {

// RAII graph memory workspace wrapping ggml_gallocr_t so multiple models or
// graphs targeting the same backend buffer type can share transient buffers.
class Workspace {
public:
    explicit Workspace(ggml_backend_t backend)
        : Workspace(backend ? ggml_backend_get_default_buffer_type(backend) : nullptr) {}

    explicit Workspace(ggml_backend_buffer_type_t buffer_type) {
        if (buffer_type == nullptr) {
            throw std::invalid_argument("runtime::Workspace backend/buffer_type cannot be null");
        }
        allocator_ = ggml_gallocr_new(buffer_type);
        if (allocator_ == nullptr) {
            throw std::runtime_error("failed to create graph allocator for runtime::Workspace");
        }
        buffer_type_ = buffer_type;
    }

    ~Workspace() { reset(); }

    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    Workspace(Workspace&& other) noexcept
        : buffer_type_(std::exchange(other.buffer_type_, nullptr)),
          allocator_(std::exchange(other.allocator_, nullptr)) {}

    Workspace& operator=(Workspace&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        reset();
        buffer_type_ = std::exchange(other.buffer_type_, nullptr);
        allocator_ = std::exchange(other.allocator_, nullptr);
        return *this;
    }

    bool reserve(ggml_cgraph* graph) {
        return allocator_ != nullptr && graph != nullptr && ggml_gallocr_reserve(allocator_, graph);
    }

    bool alloc(ggml_cgraph* graph) {
        return allocator_ != nullptr && graph != nullptr && ggml_gallocr_alloc_graph(allocator_, graph);
    }

    size_t buffer_size(int buffer_index = 0) const noexcept {
        return allocator_ != nullptr ? ggml_gallocr_get_buffer_size(allocator_, buffer_index) : 0;
    }

    void reset() noexcept {
        if (allocator_ != nullptr) {
            ggml_gallocr_free(allocator_);
            allocator_ = nullptr;
        }
        buffer_type_ = nullptr;
    }

    ggml_gallocr_t native_handle() const noexcept { return allocator_; }
    ggml_backend_buffer_type_t buffer_type() const noexcept { return buffer_type_; }
    explicit operator bool() const noexcept { return allocator_ != nullptr; }

private:
    ggml_backend_buffer_type_t buffer_type_ = nullptr;
    ggml_gallocr_t allocator_ = nullptr;
};

class WorkspacePool {
public:
    WorkspacePool() = default;
    WorkspacePool(const WorkspacePool&) = delete;
    WorkspacePool& operator=(const WorkspacePool&) = delete;
    WorkspacePool(WorkspacePool&&) noexcept = default;
    WorkspacePool& operator=(WorkspacePool&&) noexcept = default;

    Workspace* get(ggml_backend_t backend) {
        if (backend == nullptr) {
            return nullptr;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
        if (buft == nullptr) {
            return nullptr;
        }
        std::unordered_map<ggml_backend_buffer_type_t, std::unique_ptr<Workspace>>::iterator it =
            pools_.find(buft);
        if (it == pools_.end()) {
            std::unique_ptr<Workspace> ws = std::make_unique<Workspace>(buft);
            it = pools_.emplace(buft, std::move(ws)).first;
        }
        return it->second.get();
    }

    void clear() noexcept { pools_.clear(); }
    size_t size() const noexcept { return pools_.size(); }

private:
    std::unordered_map<ggml_backend_buffer_type_t, std::unique_ptr<Workspace>> pools_;
};

} // namespace runtime
