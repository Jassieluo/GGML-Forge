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

Executor::Executor(std::vector<ggml_backend_t> backends, ComputePolicy policy)
    : policy_(policy) {
    if (backends.empty()) {
        throw std::invalid_argument("nn::Executor backends cannot be empty");
    }
    for (ggml_backend_t b : backends) {
        if (b == nullptr) {
            throw std::invalid_argument("nn::Executor backend entry cannot be null");
        }
    }
    backend_ = backends[0];
    if (backends.size() == 1) {
        owned_workspace_ = std::make_unique<Workspace>(backend_);
        active_workspace_ = owned_workspace_.get();
        return;
    }
    backends_ = std::move(backends);
    sched_ = ggml_backend_sched_new(
        backends_.data(), nullptr, static_cast<int>(backends_.size()),
        GGML_DEFAULT_GRAPH_SIZE, false, true);
    if (!sched_) {
        throw std::runtime_error("failed to create multi-backend ggml_backend_sched");
    }
}

Executor::~Executor() {
    if (sched_) {
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
    }
}

Executor::Executor(Executor&& other) noexcept
    : backend_(std::exchange(other.backend_, nullptr)),
      backends_(std::move(other.backends_)),
      sched_(std::exchange(other.sched_, nullptr)),
      pinned_backends_(std::move(other.pinned_backends_)),
      owned_workspace_(std::move(other.owned_workspace_)),
      active_workspace_(std::exchange(other.active_workspace_, nullptr)),
      policy_(other.policy_),
      prepared_context_(std::exchange(other.prepared_context_, nullptr)),
      prepared_graph_(std::exchange(other.prepared_graph_, nullptr)) {}

Executor& Executor::operator=(Executor&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    if (sched_) {
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
    }
    backend_ = std::exchange(other.backend_, nullptr);
    backends_ = std::move(other.backends_);
    sched_ = std::exchange(other.sched_, nullptr);
    pinned_backends_ = std::move(other.pinned_backends_);
    owned_workspace_ = std::move(other.owned_workspace_);
    active_workspace_ = std::exchange(other.active_workspace_, nullptr);
    policy_ = other.policy_;
    prepared_context_ = std::exchange(other.prepared_context_, nullptr);
    prepared_graph_ = std::exchange(other.prepared_graph_, nullptr);
    return *this;
}

const char* Executor::name() const noexcept {
    if (sched_) return "sched";
    return backend_ != nullptr ? ggml_backend_name(backend_) : "<moved-from>";
}

void Executor::set_tensor_backend(ggml_tensor* tensor, ggml_backend_t backend) {
    if (!sched_ || !tensor || !backend) return;
    pinned_backends_.emplace_back(tensor, backend);
}

void Executor::prepare(Context& context, ggml_cgraph* graph) {
    if (backend_ == nullptr || (!sched_ && active_workspace_ == nullptr)) {
        throw std::logic_error("cannot use a moved-from nn::Executor");
    }
    if (graph == nullptr) {
        throw std::invalid_argument("graph cannot be null");
    }
    if (context.backend() == nullptr) {
        context.set_backend(backend_);
    }
    if (sched_) {
        ggml_backend_sched_reset(sched_);
        for (const auto& entry : pinned_backends_) {
            ggml_backend_sched_set_tensor_backend(sched_, entry.first, entry.second);
        }
        if (!ggml_backend_sched_alloc_graph(sched_, graph)) {
            throw std::runtime_error("failed to allocate graph across multi-backend scheduler");
        }
    } else {
        if (!active_workspace_->alloc(graph)) {
            throw std::runtime_error(std::string("failed to allocate graph on backend ") + name());
        }
    }
    prepared_context_ = context.native_handle();
    prepared_graph_ = graph;
}

void Executor::check_prepared(const Context& context, const ggml_cgraph* graph) const {
    if (backend_ == nullptr || (!sched_ && active_workspace_ == nullptr)) {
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
    if (sched_) {
        check_status(ggml_ops_ext::ops_backend_sched_graph_compute(sched_, graph),
                     "backend sched graph compute");
    } else {
        check_status(ggml_ops_ext::ops_backend_graph_compute(backend_, graph),
                     "backend graph compute");
    }
}

void Executor::synchronize() {
    if (backend_ == nullptr) {
        throw std::logic_error("cannot use a moved-from nn::Executor");
    }
    if (sched_) {
        for (ggml_backend_t b : backends_) {
            if (b) ggml_backend_synchronize(b);
        }
    } else {
        ggml_backend_synchronize(backend_);
    }
}

void Executor::reset() noexcept {
    prepared_context_ = nullptr;
    prepared_graph_ = nullptr;
    pinned_backends_.clear();
    if (sched_) {
        ggml_backend_sched_reset(sched_);
    }
}

size_t Executor::buffer_size() const noexcept {
    return active_workspace_ != nullptr ? active_workspace_->buffer_size(0) : 0;
}

} // namespace nn
