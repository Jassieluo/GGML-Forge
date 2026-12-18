#include "runtime/runtime_internal.h"

#include "ops/cpu.h"
#include "ops/kernel.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>

#ifdef _WIN32
#define GGML_RUNTIME_OPS_EXT_IMPORT extern "C" __declspec(dllimport)
#else
#define GGML_RUNTIME_OPS_EXT_IMPORT extern "C"
#endif

GGML_RUNTIME_OPS_EXT_IMPORT void ggml_ops_ext_cpu_init();
#ifdef GGML_USE_CUDA
GGML_RUNTIME_OPS_EXT_IMPORT void ggml_ops_ext_cuda_init();
#endif
#ifdef GGML_USE_SYCL
GGML_RUNTIME_OPS_EXT_IMPORT void ggml_ops_ext_sycl_init();
#endif

struct ggml_runtime {
    std::mutex policy_mutex;
    runtime::RuntimeConfig config;
};

namespace {

std::atomic<int> g_log_level{0};
thread_local std::string tl_last_error;

std::string ascii_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

struct ProcessOpsHookKeeper {
    ProcessOpsHookKeeper() { ggml_ops_ext::acquire_ops_hook(); }
    ~ProcessOpsHookKeeper() { ggml_ops_ext::release_ops_hook(); }
};

} // namespace

namespace runtime {

void initialize_ops() {
    static std::once_flag init_flag;
    std::call_once(init_flag, [] {
        ggml_backend_load_all();
        ggml_ops_ext_cpu_init();
#ifdef GGML_USE_CUDA
        ggml_ops_ext_cuda_init();
#endif
#ifdef GGML_USE_SYCL
        ggml_ops_ext_sycl_init();
#endif
        static ProcessOpsHookKeeper hook_keeper;
    });
}

void set_last_error(const std::string& message) {
    tl_last_error = message;
}

void clear_last_error() {
    tl_last_error.clear();
}

ggml_backend_dev_t find_device(const std::string& requested) {
    initialize_ops();
    const std::string name = requested.empty() ? "auto" : requested;
    const std::string lower = ascii_lower(name);
    const size_t n_devs = ggml_backend_dev_count();

    if (lower == "cpu") {
        return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    if (lower == "auto") {
        for (size_t i = 0; i < n_devs; ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                return d;
            }
        }
        for (size_t i = 0; i < n_devs; ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                return d;
            }
        }
        return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }

    if (ggml_backend_dev_t exact = ggml_backend_dev_by_name(name.c_str())) {
        return exact;
    }

    // Case-insensitive exact match
    for (size_t i = 0; i < n_devs; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (!d) continue;
        const char* dname = ggml_backend_dev_name(d);
        if (dname && ascii_lower(dname) == lower) {
            return d;
        }
    }

    // Case-insensitive substring fallback
    for (size_t i = 0; i < n_devs; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (!d) continue;
        const char* dname = ggml_backend_dev_name(d);
        if (!dname) continue;
        const std::string dlower = ascii_lower(dname);
        if (dlower.find(lower) != std::string::npos || lower.find(dlower) != std::string::npos) {
            return d;
        }
    }
    return nullptr;
}

void set_cpu_threads(ggml_backend_t backend, uint32_t n_threads) {
    if (!backend) return;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        return;
    }
    const int threads = static_cast<int>(std::max<uint32_t>(1, n_threads));
    auto* reg = ggml_backend_dev_backend_reg(dev);
    auto* set_threads = reinterpret_cast<void (*)(ggml_backend_t, int)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_n_threads"));
    if (set_threads) {
        set_threads(backend, threads);
    }
    ggml_ops_ext_cpu_set_n_threads(backend, threads);
}

ggml_backend_t create_backend(const std::string& requested, uint32_t n_threads) {
    initialize_ops();
    ggml_backend_dev_t dev = find_device(requested);
    if (!dev) {
        set_last_error("Device is unavailable: " + (requested.empty() ? std::string("auto") : requested));
        return nullptr;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        set_last_error("Failed to initialize backend for device: " + std::string(ggml_backend_dev_name(dev)));
        return nullptr;
    }
    set_cpu_threads(backend, n_threads);
    return backend;
}

bool snapshot_runtime(ggml_runtime_ptr rt, RuntimeConfig& out) {
    if (!rt) {
        set_last_error("runtime handle is null");
        return false;
    }
    std::lock_guard<std::mutex> lock(rt->policy_mutex);
    out = rt->config;
    return true;
}

} // namespace runtime

struct ggml_runtime_params ggml_runtime_default_params(void) {
    const unsigned hardware_threads = std::thread::hardware_concurrency();
    return {
        /* .device          = */ "auto",
        /* .n_threads       = */ hardware_threads > 0 ? hardware_threads : 4u,
        /* .max_concurrency = */ 2u,
    };
}

ggml_runtime_ptr ggml_runtime_create(struct ggml_runtime_params params) {
    runtime::clear_last_error();
    runtime::initialize_ops();

    const std::string requested = (params.device && params.device[0]) ? params.device : "auto";
    ggml_backend_dev_t selected = runtime::find_device(requested);
    if (!selected) {
        const std::string err = "Device is unavailable: " + requested;
        runtime::set_last_error(err);
        std::cerr << "[GGML Runtime] Error: " << err << std::endl;
        return nullptr;
    }

    auto rt = std::make_unique<ggml_runtime>();
    rt->config.device_name = ggml_backend_dev_name(selected);
    rt->config.n_threads = std::max<uint32_t>(1, params.n_threads);
    rt->config.max_concurrency = std::max<uint32_t>(1, params.max_concurrency);
    return rt.release();
}

void ggml_runtime_free(ggml_runtime_ptr rt) {
    delete rt;
}

const char* ggml_runtime_get_device(ggml_runtime_ptr rt) {
    return rt ? rt->config.device_name.c_str() : nullptr;
}

uint32_t ggml_runtime_get_thread_count(ggml_runtime_ptr rt) {
    return rt ? rt->config.n_threads : 0;
}

uint32_t ggml_runtime_get_max_concurrency(ggml_runtime_ptr rt) {
    return rt ? rt->config.max_concurrency : 0;
}

bool ggml_runtime_set_component_policy(
    ggml_runtime_ptr rt,
    const char* component,
    const char* device,
    enum ggml_runtime_component_residency residency
) {
    if (!rt || !component || component[0] == '\0') {
        runtime::set_last_error("Invalid runtime or component name");
        return false;
    }
    if (residency != GGML_RUNTIME_RESIDENCY_RESIDENT &&
        residency != GGML_RUNTIME_RESIDENCY_ON_DEMAND) {
        runtime::set_last_error("Invalid component residency policy");
        return false;
    }

    std::string device_name;
    if (device && device[0] != '\0') {
        ggml_backend_dev_t dev = runtime::find_device(device);
        if (!dev) {
            const std::string err = std::string("Component device is unavailable: ") + device;
            runtime::set_last_error(err);
            std::cerr << "[GGML Runtime] Error: " << err << std::endl;
            return false;
        }
        device_name = ggml_backend_dev_name(dev);
    }

    runtime::ComponentPolicy policy;
    policy.device = std::move(device_name);
    policy.residency = (residency == GGML_RUNTIME_RESIDENCY_ON_DEMAND)
        ? runtime::ComponentResidency::on_demand
        : runtime::ComponentResidency::resident;

    std::lock_guard<std::mutex> lock(rt->policy_mutex);
    rt->config.components[component] = std::move(policy);
    return true;
}

const char* ggml_runtime_get_last_error(void) {
    return tl_last_error.c_str();
}

void ggml_runtime_clear_last_error(void) {
    tl_last_error.clear();
}

void ggml_runtime_set_log_level(int level) {
    g_log_level.store(level, std::memory_order_relaxed);
}

int ggml_runtime_get_log_level(void) {
    return g_log_level.load(std::memory_order_relaxed);
}
