#pragma once

#include "ggml-backend.h"
#include "runtime/graph.h"
#include "runtime/policy.h"
#include "runtime/workspace.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <memory>
#include <vector>

namespace runtime {

class Executor {
public:
    explicit Executor(
        ggml_backend_t backend,
        Workspace* workspace = nullptr,
        ComputePolicy policy = ComputePolicy::default_policy());

    explicit Executor(
        std::vector<ggml_backend_t> backends,
        ComputePolicy policy = ComputePolicy::default_policy());

    ~Executor() = default;

    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;
    Executor(Executor&& other) noexcept = default;
    Executor& operator=(Executor&& other) noexcept = default;

    ggml_backend_t backend() const noexcept { return backend_; }
    const std::vector<ggml_backend_t>& backends() const noexcept { return backends_; }
    const char* name() const noexcept;
    Workspace* workspace() noexcept { return active_workspace_; }
    const Workspace* workspace() const noexcept { return active_workspace_; }
    const ComputePolicy& compute_policy() const noexcept { return policy_; }
    void set_compute_policy(const ComputePolicy& policy) noexcept { policy_ = policy; }
    bool is_multi_backend() const noexcept { return sched_holder_ != nullptr; }

    Graph build(
        const tensor::Context& ctx,
        const tensor::Tensor& output,
        BuildOptions options = {});

    Graph build(
        const tensor::Context& ctx,
        const std::vector<tensor::Tensor>& outputs,
        BuildOptions options = {});

private:
    ggml_backend_t backend_ = nullptr;
    std::vector<ggml_backend_t> backends_;
    std::shared_ptr<Workspace> owned_workspace_;
    Workspace* active_workspace_ = nullptr;
    std::shared_ptr<detail::SchedHolder> sched_holder_;
    ComputePolicy policy_{};
};

} // namespace runtime
