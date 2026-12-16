#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "nn/core/context.h"
#include "nn/core/workspace.h"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace nn {

class Executor {
public:
    explicit Executor(
        ggml_backend_t backend,
        Workspace* workspace = nullptr,
        ComputePolicy policy = ComputePolicy::default_policy());
    explicit Executor(
        std::vector<ggml_backend_t> backends,
        ComputePolicy policy = ComputePolicy::default_policy());
    ~Executor();

    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;
    Executor(Executor&& other) noexcept;
    Executor& operator=(Executor&& other) noexcept;

    ggml_backend_t backend() const noexcept { return backend_; }
    const char* name() const noexcept;
    Workspace* workspace() noexcept { return active_workspace_; }
    const Workspace* workspace() const noexcept { return active_workspace_; }
    const ComputePolicy& compute_policy() const noexcept { return policy_; }
    void set_compute_policy(const ComputePolicy& policy) noexcept { policy_ = policy; }
    bool is_multi_backend() const noexcept { return sched_ != nullptr; }
    void set_tensor_backend(ggml_tensor* tensor, ggml_backend_t backend);

    void prepare(Context& context, ggml_cgraph* graph);
    void compute(Context& context, ggml_cgraph* graph);
    void synchronize();
    void reset() noexcept;

    bool is_prepared() const noexcept { return prepared_graph_ != nullptr; }
    size_t buffer_size() const noexcept;

private:
    ggml_backend_t backend_ = nullptr;
    std::vector<ggml_backend_t> backends_;
    ggml_backend_sched_t sched_ = nullptr;
    std::vector<std::pair<ggml_tensor*, ggml_backend_t>> pinned_backends_;
    std::unique_ptr<Workspace> owned_workspace_;
    Workspace* active_workspace_ = nullptr;
    ComputePolicy policy_{};
    ggml_context* prepared_context_ = nullptr;
    ggml_cgraph* prepared_graph_ = nullptr;

    void check_prepared(const Context& context, const ggml_cgraph* graph) const;
    static void check_status(ggml_status status, const char* operation);
};

} // namespace nn
