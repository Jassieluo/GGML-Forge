#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ops/types.h"
#include "ops/virtual_ops.h"

#include <cstdint>
#include <memory>

namespace ggml_ops_ext {

typedef ops_status (*ops_kernel_execute_t)(const ops_execution_context& context,
                                           struct ggml_tensor* node);

typedef ops_probe_result (*ops_kernel_probe_t)(const ops_request& request);

struct ops_kernel_entry {
    int op_id; // Standard ggml_op or ggml_ops_ext::ops_virt_op_type
    const char* name;
    int priority;
    ops_kernel_execute_t execute;
    ops_kernel_probe_t probe = nullptr;
};

struct ops_backend_registration {
    const char* backend_name_prefix;
    const ops_kernel_entry* kernels;
    int n_kernels;
};

// Convenience adapter for kernels whose execution state is fully represented by
// ggml_backend_t. New kernels may register an ops_kernel_execute_t directly.
template <bool (*Kernel)(ggml_backend_t, struct ggml_tensor*)>
inline ops_status ops_backend_kernel_adapter(const ops_execution_context& context,
                                             struct ggml_tensor* node) {
    return Kernel(context.backend, node)
               ? ops_status::ok()
               : ops_status::error(ops_status_code::execution_failed, "kernel execution failed");
}

template <bool (*Kernel)(ggml_backend_t, struct ggml_tensor*)>
constexpr ops_kernel_entry make_ops_kernel(int op_id, const char* name, ops_kernel_probe_t probe,
                                           int priority = 0) {
    return {op_id, name, priority, ops_backend_kernel_adapter<Kernel>, probe};
}

// Process-wide bridge lifetime. Multiple runtimes share one immutable registry.
void acquire_ops_hook();
void release_ops_hook();

// Assigns a process-unique persistent graph UID for backend graph caching (e.g., CUDA Graphs).
uint64_t assign_graph_uid(struct ggml_cgraph* graph);

class ops_backend_lane_guard {
  public:
    explicit ops_backend_lane_guard(ggml_backend_t backend);
    ~ops_backend_lane_guard();
    ops_backend_lane_guard(const ops_backend_lane_guard&) = delete;
    ops_backend_lane_guard& operator=(const ops_backend_lane_guard&) = delete;

  private:
    ggml_backend_t backend_ = nullptr;
    void* lane_ = nullptr;
    std::shared_ptr<void> owner_;
};

// Serialize whole-graph execution only when sessions share one backend instance.
// Separate backend instances use independent lanes and remain concurrent.
enum ggml_status ops_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph* graph);

// Scheduler variant: takes every backend lane the scheduler may dispatch to
// (in a stable global order) before computing, so multi-backend graphs get the
// same serialization guarantee as ops_backend_graph_compute.
enum ggml_status ops_backend_sched_graph_compute(ggml_backend_sched_t sched,
                                                 struct ggml_cgraph* graph);

// Kernel registration and dispatch. Registration is cold-path; dispatch selects
// the highest-priority compatible kernel for the concrete backend device.
bool register_ops_backend(const ops_backend_registration& registration);
ops_probe_result probe_ops_kernel(ggml_backend_dev_t device, int op_id,
                                  struct ggml_tensor* const* srcs, int n_srcs, const void* params,
                                  size_t params_size);
ops_probe_result probe_ops_kernel(const ops_request& request);
ops_status execute_ops_kernel(ggml_backend_t backend, struct ggml_tensor* node);

} // namespace ggml_ops_ext

bool ggml_ops_backend_supports_op(ggml_backend_t backend, int op_id,
                                  struct ggml_tensor* const* srcs = nullptr, int n_srcs = 0,
                                  const void* params = nullptr, size_t params_size = 0);
