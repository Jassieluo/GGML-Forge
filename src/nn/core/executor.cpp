#include "nn/core/executor.h"
#include "ops/ops.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace nn {

Executor::Executor(ggml_backend_t backend, Workspace* workspace, ComputePolicy policy)
    : backend_(backend), policy_(policy) {
    if (backend_ == nullptr) {
        throw std::invalid_argument("nn::Executor backend cannot be null");
    }
    if (workspace != nullptr) {
        if (!*workspace) {
            throw std::invalid_argument("nn::Executor workspace cannot be empty");
        }
        active_workspace_ = workspace;
    } else {
        owned_workspace_ = std::make_unique<Workspace>(backend_);
        active_workspace_ = owned_workspace_.get();
    }
}

Executor::~Executor() = default;

Executor::Executor(Executor&& other) noexcept
    : backend_(std::exchange(other.backend_, nullptr)),
      owned_workspace_(std::move(other.owned_workspace_)),
      active_workspace_(std::exchange(other.active_workspace_, nullptr)),
      policy_(other.policy_),
      prepared_context_(std::exchange(other.prepared_context_, nullptr)),
      prepared_graph_(std::exchange(other.prepared_graph_, nullptr)) {}

Executor& Executor::operator=(Executor&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    backend_ = std::exchange(other.backend_, nullptr);
    owned_workspace_ = std::move(other.owned_workspace_);
    active_workspace_ = std::exchange(other.active_workspace_, nullptr);
    policy_ = other.policy_;
    prepared_context_ = std::exchange(other.prepared_context_, nullptr);
    prepared_graph_ = std::exchange(other.prepared_graph_, nullptr);
    return *this;
}

const char* Executor::name() const noexcept {
    return backend_ != nullptr ? ggml_backend_name(backend_) : "<moved-from>";
}

void Executor::prepare(Context& context, ggml_cgraph* graph) {
    if (backend_ == nullptr || active_workspace_ == nullptr) {
        throw std::logic_error("cannot use a moved-from nn::Executor");
    }
    if (graph == nullptr) {
        throw std::invalid_argument("graph cannot be null");
    }
    if (!active_workspace_->alloc(graph)) {
        throw std::runtime_error(std::string("failed to allocate graph on backend ") + name());
    }
    prepared_context_ = context.native_handle();
    prepared_graph_ = graph;
}

void Executor::check_prepared(const Context& context, const ggml_cgraph* graph) const {
    if (backend_ == nullptr || active_workspace_ == nullptr) {
        throw std::logic_error("cannot use a moved-from nn::Executor");
    }
    if (graph == nullptr) {
        throw std::invalid_argument("graph cannot be null");
    }
    if (prepared_context_ != context.native_handle() || prepared_graph_ != graph) {
        throw std::logic_error("graph must be prepared by this nn::Executor before compute");
    }
}

void Executor::check_status(ggml_status status, const char* operation) {
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed with ggml status " + std::to_string(static_cast<int>(status)));
    }
}

void Executor::compute(Context& context, ggml_cgraph* graph) {
    check_prepared(context, graph);
    context.materialize();
    check_status(ggml_ops_ext::ops_backend_graph_compute(backend_, graph), "backend graph compute");
}

void Executor::synchronize() {
    if (backend_ == nullptr) {
        throw std::logic_error("cannot use a moved-from nn::Executor");
    }
    ggml_backend_synchronize(backend_);
}

void Executor::reset() noexcept {
    prepared_context_ = nullptr;
    prepared_graph_ = nullptr;
}

size_t Executor::buffer_size() const noexcept {
    return active_workspace_ != nullptr ? active_workspace_->buffer_size(0) : 0;
}

} // namespace nn
