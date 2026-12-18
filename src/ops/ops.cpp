#include "ops/ops.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include <algorithm>
#include <array>
#include <deque>
#include <vector>
#include <string>
#include <mutex>
#include <memory>
#include <unordered_map>
#include <atomic>
#include <cstring>
#include <iostream>

namespace ggml_ops_ext {

struct registered_backend {
    std::string name_prefix;
    std::vector<ops_kernel_entry> kernels;
};

static constexpr int kNumVirtOps =
    static_cast<int>(GGML_OP_OPS_VIRT_COUNT) - static_cast<int>(GGML_OP_OPS_VIRT_BASE);

// Immutable, atomically published view of the registry. Registration only
// happens while backend libraries load, so rebuilding a snapshot per
// registration is cheap. Dispatch reads the snapshot without a lock and finds
// candidate kernels by virtual op id instead of scanning the whole table.
struct registry_snapshot {
    struct backend_view {
        std::string name_prefix;
        const std::vector<ops_kernel_entry>* kernels = nullptr;
        std::array<std::vector<const ops_kernel_entry*>, kNumVirtOps> by_op;
    };
    std::vector<backend_view> backends;
};

static std::deque<registered_backend> g_registered_backends;
static std::mutex g_registry_mutex;
static std::vector<std::unique_ptr<registry_snapshot>> g_registry_snapshots;
static std::atomic<const registry_snapshot*> g_registry_snapshot{nullptr};
static std::mutex g_hook_mutex;
static size_t g_hook_users = 0;
static std::mutex g_backend_lanes_mutex;
static std::unordered_map<ggml_backend_t, std::weak_ptr<std::recursive_mutex>> g_backend_lanes;
static thread_local bool tl_ops_vtable_failed = false;
// Backends whose execution lane is already held by this thread (graph compute
// wrappers take the lane once per graph; vtable adapters must not relock it).
static thread_local std::vector<ggml_backend_t> tl_lane_held;

static bool lane_held_by_this_thread(ggml_backend_t backend);

#include "ggml-ops-ext-bridge.h"

static std::shared_ptr<std::recursive_mutex> backend_lane(ggml_backend_t backend) {
    std::lock_guard<std::mutex> lock(g_backend_lanes_mutex);
    if (g_backend_lanes.size() > 64) {
        for (auto it = g_backend_lanes.begin(); it != g_backend_lanes.end();) {
            if (it->second.expired()) it = g_backend_lanes.erase(it);
            else ++it;
        }
    }
    auto& weak = g_backend_lanes[backend];
    auto lane = weak.lock();
    if (!lane) {
        lane = std::make_shared<std::recursive_mutex>();
        weak = lane;
    }
    return lane;
}

static std::unique_ptr<registry_snapshot> build_registry_snapshot() {
    auto snapshot = std::make_unique<registry_snapshot>();
    snapshot->backends.reserve(g_registered_backends.size());
    for (const auto& registered : g_registered_backends) {
        registry_snapshot::backend_view view;
        view.name_prefix = registered.name_prefix;
        view.kernels = &registered.kernels;
        for (const auto& kernel : registered.kernels) {
            const int index = kernel.op_id - static_cast<int>(GGML_OP_OPS_VIRT_BASE);
            if (index >= 0 && index < kNumVirtOps) {
                view.by_op[index].push_back(&kernel);
            }
        }
        for (auto& candidates : view.by_op) {
            std::stable_sort(candidates.begin(), candidates.end(),
                             [](const ops_kernel_entry* a, const ops_kernel_entry* b) {
                                 return a->priority > b->priority;
                             });
        }
        snapshot->backends.push_back(std::move(view));
    }
    return snapshot;
}

static const registry_snapshot::backend_view* find_ops_backend(
    const registry_snapshot* snapshot,
    const char* backend_name
) {
    if (!snapshot || !backend_name) return nullptr;
    for (const auto& view : snapshot->backends) {
        const size_t prefix_len = view.name_prefix.size();
        if (std::strncmp(backend_name, view.name_prefix.c_str(), prefix_len) == 0) {
            return &view;
        }
    }
    return nullptr;
}

static const ops_kernel_entry* select_kernel(
    const registry_snapshot::backend_view* ops_backend,
    const ops_request& request,
    ops_probe_result* selected_probe = nullptr
) {
    if (!ops_backend) return nullptr;
    const ops_kernel_entry* selected = nullptr;
    ops_probe_result best_probe;
    const int index = request.op_id - static_cast<int>(GGML_OP_OPS_VIRT_BASE);
    if (index >= 0 && index < kNumVirtOps) {
        for (const ops_kernel_entry* kernel : ops_backend->by_op[index]) {
            if (!kernel->execute) continue;
            const ops_probe_result probe = kernel->probe
                ? kernel->probe(request)
                : ops_probe_result(true);
            if (!probe.supported) continue;
            if (!selected || kernel->priority > selected->priority) {
                selected = kernel;
                best_probe = probe;
            }
        }
    } else if (ops_backend->kernels) {
        // Compatibility: kernels may also be registered for standard ggml op ids.
        for (const auto& kernel : *ops_backend->kernels) {
            if (kernel.op_id != request.op_id || !kernel.execute) continue;
            const ops_probe_result probe = kernel.probe
                ? kernel.probe(request)
                : ops_probe_result(true);
            if (!probe.supported) continue;
            if (!selected || kernel.priority > selected->priority) {
                selected = &kernel;
                best_probe = probe;
            }
        }
    }
    if (selected_probe) *selected_probe = best_probe;
    return selected;
}

static int ops_ext_hook_impl(ggml_backend_t backend, struct ggml_tensor* node) {
    if (!node || (int)node->op < GGML_OP_OPS_VIRT_BASE) {
        return GGML_OPS_EXT_NOT_HANDLED;
    }

    const ops_status status = execute_ops_kernel(backend, node);
    if (status.code == ops_status_code::not_handled) return GGML_OPS_EXT_NOT_HANDLED;
    return status ? GGML_OPS_EXT_SUCCESS : GGML_OPS_EXT_FAILED;
}

static bool ops_ext_supports_impl(
    ggml_backend_dev_t device,
    const struct ggml_tensor* node
) {
    if (!device || !node || (int)node->op < GGML_OP_OPS_VIRT_BASE) return false;
    return probe_ops_kernel({
        device, (int)node->op, const_cast<ggml_tensor* const*>(node->src), GGML_MAX_SRC,
        node->op_params, sizeof(node->op_params), const_cast<ggml_tensor*>(node)
    }).supported;
}

bool register_ops_backend(const ops_backend_registration& registration) {
    if (!registration.backend_name_prefix || !registration.kernels || registration.n_kernels <= 0) return false;
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    for (const auto& registered : g_registered_backends) {
        if (registered.name_prefix == registration.backend_name_prefix) {
            return false;
        }
    }
    registered_backend backend;
    backend.name_prefix = registration.backend_name_prefix;
    backend.kernels.assign(registration.kernels, registration.kernels + registration.n_kernels);
    g_registered_backends.push_back(std::move(backend));
    g_registry_snapshots.push_back(build_registry_snapshot());
    g_registry_snapshot.store(g_registry_snapshots.back().get(), std::memory_order_release);
    return true;
}

ops_probe_result probe_ops_kernel(
    ggml_backend_dev_t device,
    int op_id,
    struct ggml_tensor* const* srcs,
    int n_srcs,
    const void* params,
    size_t params_size
) {
    return probe_ops_kernel({ device, op_id, srcs, n_srcs, params, params_size, nullptr });
}

ops_probe_result probe_ops_kernel(const ops_request& request) {
    if (!request.device) return { false, 0, "device is null" };
    const registry_snapshot* snapshot = g_registry_snapshot.load(std::memory_order_acquire);
    const registry_snapshot::backend_view* backend =
        find_ops_backend(snapshot, ggml_backend_dev_name(request.device));
    ops_probe_result probe;
    if (!select_kernel(backend, request, &probe)) {
        return { false, 0, "no compatible kernel" };
    }
    return probe;
}

static ops_status execute_ops_kernel_impl(ggml_backend_t backend, struct ggml_tensor* node,
                                          bool take_lane) {
    if (!backend || !node) {
        return ops_status::error(ops_status_code::invalid_request, "backend or node is null");
    }
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    const ops_request request = {
        device, (int)node->op, node->src, GGML_MAX_SRC,
        node->op_params, sizeof(node->op_params), node
    };
    ops_kernel_entry selected_kernel{};
    {
        const registry_snapshot* snapshot = g_registry_snapshot.load(std::memory_order_acquire);
        const registry_snapshot::backend_view* registered =
            find_ops_backend(snapshot, ggml_backend_name(backend));
        const ops_kernel_entry* kernel = select_kernel(registered, request);
        if (!kernel) {
            return ops_status::error(ops_status_code::not_handled, "no compatible kernel");
        }
        selected_kernel = *kernel;
    }
    const ops_execution_context context = { backend, device, nullptr, nullptr, 0 };
    // Backend kernels may throw (e.g. sycl::exception at submit); letting that
    // unwind through the extern "C" graph-compute boundary aborts the process.
    try {
        if (take_lane && !lane_held_by_this_thread(backend)) {
            ops_backend_lane_guard lane(backend);
            return selected_kernel.execute(context, node);
        }
        return selected_kernel.execute(context, node);
    } catch (const std::exception& e) {
        std::cerr << "[ggml-ops-ext] kernel '" << selected_kernel.name << "' threw: " << e.what() << std::endl;
        return ops_status::error(ops_status_code::execution_failed, "kernel threw an exception");
    } catch (...) {
        std::cerr << "[ggml-ops-ext] kernel '" << selected_kernel.name << "' threw an unknown exception" << std::endl;
        return ops_status::error(ops_status_code::execution_failed, "kernel threw an exception");
    }
}

ops_status execute_ops_kernel(ggml_backend_t backend, struct ggml_tensor* node) {
    return execute_ops_kernel_impl(backend, node, true);
}

static bool lane_held_by_this_thread(ggml_backend_t backend) {
    for (ggml_backend_t held : tl_lane_held) {
        if (held == backend) return true;
    }
    return false;
}

ops_backend_lane_guard::ops_backend_lane_guard(ggml_backend_t backend) {
    if (!backend) return;
    auto lane = backend_lane(backend);
    backend_ = backend;
    lane_ = lane.get();
    owner_ = std::move(lane);
    static_cast<std::recursive_mutex*>(lane_)->lock();
    tl_lane_held.push_back(backend);
}

ops_backend_lane_guard::~ops_backend_lane_guard() {
    if (lane_) {
        for (auto it = tl_lane_held.begin(); it != tl_lane_held.end(); ++it) {
            if (*it == backend_) {
                tl_lane_held.erase(it);
                break;
            }
        }
        static_cast<std::recursive_mutex*>(lane_)->unlock();
    }
}

static bool graph_has_virtual_ops(struct ggml_cgraph* graph) {
    if (!graph) return false;
    const int n_nodes = ggml_graph_n_nodes(graph);
    struct ggml_tensor** nodes = ggml_graph_nodes(graph);
    if (!nodes) return false;
    for (int i = 0; i < n_nodes; ++i) {
        if (ops_is_virt_op(nodes[i])) {
            return true;
        }
    }
    return false;
}

struct ops_hook_guard {
    bool active = false;
    explicit ops_hook_guard(struct ggml_cgraph* graph) {
        if (graph_has_virtual_ops(graph)) {
            acquire_ops_hook();
            active = true;
        }
    }
    ~ops_hook_guard() {
        if (active) {
            release_ops_hook();
        }
    }
};

enum ggml_status ops_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph* graph) {
    if (!backend || !graph) return GGML_STATUS_FAILED;
    ops_hook_guard hook_guard(graph);
    ops_backend_lane_guard lane(backend);
    tl_ops_vtable_failed = false;
    const enum ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (tl_ops_vtable_failed) {
        tl_ops_vtable_failed = false;
        return GGML_STATUS_FAILED;
    }
    return status;
}

enum ggml_status ops_backend_sched_graph_compute(ggml_backend_sched_t sched,
                                                 struct ggml_cgraph* graph) {
    if (!sched || !graph) return GGML_STATUS_FAILED;
    ops_hook_guard hook_guard(graph);
    std::vector<ggml_backend_t> backends;
    const int count = ggml_backend_sched_get_n_backends(sched);
    for (int i = 0; i < count; ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (backend) backends.push_back(backend);
    }
    // Lock in a stable global order so two schedulers sharing backends cannot
    // deadlock against each other.
    std::sort(backends.begin(), backends.end());
    backends.erase(std::unique(backends.begin(), backends.end()), backends.end());
    std::vector<std::shared_ptr<std::recursive_mutex>> lanes;
    lanes.reserve(backends.size());
    for (ggml_backend_t backend : backends) {
        lanes.push_back(backend_lane(backend));
        lanes.back()->lock();
    }
    const size_t lane_mark = tl_lane_held.size();
    for (ggml_backend_t backend : backends) tl_lane_held.push_back(backend);
    tl_ops_vtable_failed = false;
    const enum ggml_status status = ggml_backend_sched_graph_compute(sched, graph);
    tl_lane_held.resize(lane_mark);
    for (auto it = lanes.rbegin(); it != lanes.rend(); ++it) (*it)->unlock();
    if (tl_ops_vtable_failed) {
        tl_ops_vtable_failed = false;
        return GGML_STATUS_FAILED;
    }
    return status;
}

// The vtable signature cannot propagate a status directly, so flag the thread
// failure state in addition to logging so graph compute fails cleanly.
static void ops_vtable_report_failure(struct ggml_tensor* node, const ops_status& status) {
    tl_ops_vtable_failed = true;
    std::cerr << "[ggml-ops-ext] kernel failed for op " << (int)node->op
              << " (node '" << node->name << "'): "
              << (status.message ? status.message : "unknown error")
              << " — output left zero/uninitialized" << std::endl;
}

// CPU inline dispatch runs on a compute-pool thread inside a graph pass that
// the caller already serialized via ops_backend_graph_compute; taking the
// recursive lane mutex here would deadlock whenever that pool thread is not
// the caller thread (non-OpenMP threadpool builds).
static void ops_vtable_cpu_adapter(ggml_backend_t backend, struct ggml_tensor* node) {
    const ops_status status = execute_ops_kernel_impl(backend, node, /*take_lane=*/false);
    if (!status) ops_vtable_report_failure(node, status);
}

static void ops_vtable_backend_adapter(ggml_backend_t backend, struct ggml_tensor* node) {
    const ops_status status = execute_ops_kernel(backend, node);
    if (!status) ops_vtable_report_failure(node, status);
}

void acquire_ops_hook() {
    std::lock_guard<std::mutex> lock(g_hook_mutex);
    if (g_hook_users++ == 0) {
        for (int op = GGML_OP_OPS_VIRT_BASE; op < GGML_OP_OPS_VIRT_COUNT; ++op) {
            g_ggml_cpu_op_vtable[op] = ops_vtable_cpu_adapter;
            g_ggml_cuda_op_vtable[op] = ops_vtable_backend_adapter;
            g_ggml_sycl_op_vtable[op] = ops_vtable_backend_adapter;
        }
        ggml_ops_ext_bridge_set_hooks(ops_ext_hook_impl, ops_ext_supports_impl);
    }
}

void release_ops_hook() {
    std::lock_guard<std::mutex> lock(g_hook_mutex);
    if (g_hook_users == 0) return;
    if (--g_hook_users == 0) {
        for (int op = GGML_OP_OPS_VIRT_BASE; op < GGML_OP_OPS_VIRT_COUNT; ++op) {
            g_ggml_cpu_op_vtable[op] = nullptr;
            g_ggml_cuda_op_vtable[op] = nullptr;
            g_ggml_sycl_op_vtable[op] = nullptr;
        }
        ggml_ops_ext_bridge_set_hooks(nullptr, nullptr);
    }
}

uint64_t assign_graph_uid(struct ggml_cgraph* graph) {
    static std::atomic<uint64_t> g_next_graph_uid{10000};
    if (!graph) return 0;
    const uint64_t uid = g_next_graph_uid.fetch_add(1, std::memory_order_relaxed);
    graph->uid = uid;
    return uid;
}

struct ggml_tensor* ops_new_virtual_node(
    struct ggml_context* ctx,
    ops_virt_op_type op,
    ggml_type type,
    int n_dims,
    const int64_t* ne,
    int n_srcs,
    struct ggml_tensor** srcs
) {
    if (type < 0 || type >= GGML_TYPE_COUNT) {
        std::cerr << "[ops_new_virtual_node ERROR] Invalid type=" << type 
                  << " for op=" << op << ", n_dims=" << n_dims 
                  << ", n_srcs=" << n_srcs << std::endl;
        if (n_srcs > 0 && srcs && srcs[0]) {
            std::cerr << "  srcs[0] name=" << srcs[0]->name 
                      << ", type=" << srcs[0]->type << std::endl;
        }
    }
    struct ggml_tensor* result = ggml_new_tensor(ctx, type, n_dims, ne);
    result->op = (enum ggml_op)op;
    GGML_ASSERT(n_srcs <= GGML_MAX_SRC);
    for (int i = 0; i < n_srcs; ++i) {
        result->src[i] = srcs[i];
    }
    return result;
}

} // namespace ggml_ops_ext

// Global namespace custom operator wrapper functions
bool ggml_ops_backend_supports_op(
    ggml_backend_t backend,
    int op_id,
    struct ggml_tensor* const* srcs,
    int n_srcs,
    const void* params,
    size_t params_size
) {
    if (!backend) return false;
    return ggml_ops_ext::probe_ops_kernel(
        ggml_backend_get_device(backend), op_id, srcs, n_srcs, params, params_size).supported;
}
