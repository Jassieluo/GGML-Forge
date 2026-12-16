#pragma once

#include "runtime/runtime.h"
#include "ggml-backend.h"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace runtime {

enum class ComponentResidency {
    resident,
    on_demand,
};

struct ComponentPolicy {
    std::string device;
    ComponentResidency residency = ComponentResidency::resident;
};

struct RuntimeConfig {
    std::string device_name = "cpu";
    uint32_t n_threads = 1;
    uint32_t max_concurrency = 1;
    std::unordered_map<std::string, ComponentPolicy> components;

    std::string resolve_device(const std::string& component) const {
        const auto it = components.find(component);
        if (it != components.end() && !it->second.device.empty()) {
            return it->second.device;
        }
        return device_name.empty() ? "auto" : device_name;
    }

    ComponentResidency residency(const std::string& component) const {
        const auto it = components.find(component);
        if (it != components.end()) {
            return it->second.residency;
        }
        return ComponentResidency::resident;
    }
};

// Process-wide backend & ggml_ops_ext initialization (safe to call repeatedly).
GGML_RUNTIME_API void initialize_ops();

GGML_RUNTIME_API void set_last_error(const std::string& message);
GGML_RUNTIME_API void clear_last_error();

GGML_RUNTIME_API ggml_backend_dev_t find_device(const std::string& requested);
GGML_RUNTIME_API ggml_backend_t create_backend(const std::string& requested, uint32_t n_threads);
GGML_RUNTIME_API void set_cpu_threads(ggml_backend_t backend, uint32_t n_threads);

GGML_RUNTIME_API bool snapshot_runtime(ggml_runtime_ptr rt, RuntimeConfig& out);

} // namespace runtime
