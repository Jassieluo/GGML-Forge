#pragma once

#include "ggml-backend.h"
#include "ggml.h"
#include "ops/kernel.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#define GGML_TEST_OPS_IMPORT extern "C" __declspec(dllimport)
#else
#define GGML_TEST_OPS_IMPORT extern "C"
#endif

GGML_TEST_OPS_IMPORT void ggml_ops_ext_cpu_init();
#if defined(FORGE_TEST_USE_CUDA) || defined(GGML_USE_CUDA)
GGML_TEST_OPS_IMPORT void ggml_ops_ext_cuda_init();
#endif
#if defined(FORGE_TEST_USE_SYCL) || defined(GGML_USE_SYCL)
GGML_TEST_OPS_IMPORT void ggml_ops_ext_sycl_init();
#endif

namespace testing {

inline void init_ops_backends() {
    static const bool initialized = []() {
        ggml_ops_ext_cpu_init();
#if defined(FORGE_TEST_USE_CUDA) || defined(GGML_USE_CUDA)
        ggml_ops_ext_cuda_init();
#endif
#if defined(FORGE_TEST_USE_SYCL) || defined(GGML_USE_SYCL)
        ggml_ops_ext_sycl_init();
#endif
        ggml_backend_load_all();
        return true;
    }();
    (void)initialized;
}

class OpsHookGuard {
public:
    OpsHookGuard() { ggml_ops_ext::acquire_ops_hook(); }
    ~OpsHookGuard() { ggml_ops_ext::release_ops_hook(); }
    OpsHookGuard(const OpsHookGuard&) = delete;
    OpsHookGuard& operator=(const OpsHookGuard&) = delete;
};

struct BackendHandle {
    ggml_backend_t backend = nullptr;
    std::string name;

    BackendHandle() = default;
    BackendHandle(ggml_backend_t b, std::string n = {}) : backend(b), name(std::move(n)) {}
    ~BackendHandle() { reset(); }

    BackendHandle(const BackendHandle&) = delete;
    BackendHandle& operator=(const BackendHandle&) = delete;
    BackendHandle(BackendHandle&& other) noexcept
        : backend(other.backend), name(std::move(other.name)) {
        other.backend = nullptr;
    }
    BackendHandle& operator=(BackendHandle&& other) noexcept {
        if (this != &other) {
            reset();
            backend = other.backend;
            name = std::move(other.name);
            other.backend = nullptr;
        }
        return *this;
    }

    void reset() noexcept {
        if (backend) {
            ggml_backend_free(backend);
            backend = nullptr;
        }
    }

    operator ggml_backend_t() const noexcept { return backend; }
};

inline BackendHandle init_backend_by_name(const char* name) {
    if (!name) return {};
    ggml_backend_t b = ggml_backend_init_by_name(name, nullptr);
    return b ? BackendHandle(b, name) : BackendHandle{};
}

inline BackendHandle init_first_gpu_backend() {
    if (auto cuda = init_backend_by_name("CUDA0"); cuda.backend != nullptr) {
        return cuda;
    }
    return init_backend_by_name("SYCL0");
}

inline std::vector<BackendHandle> create_test_backends(
    const std::string& prefix_filter = "", bool skip_blas = true
) {
    std::vector<BackendHandle> result;
    for (size_t index = 0; index < ggml_backend_dev_count(); ++index) {
        ggml_backend_dev_t device = ggml_backend_dev_get(index);
        if (!device) continue;
        const char* raw_name = ggml_backend_dev_name(device);
        const std::string name = raw_name ? raw_name : "";
        if (skip_blas && name.rfind("BLAS", 0) == 0) continue;
        if (!prefix_filter.empty() && name.rfind(prefix_filter, 0) != 0) continue;
        ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
        if (backend) {
            result.emplace_back(backend, name);
        }
    }
    return result;
}

inline float round_to_f16(float value) {
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(value));
}

inline void round_vec_to_f16(std::vector<float>& values) {
    std::transform(values.begin(), values.end(), values.begin(), round_to_f16);
}

inline void set_tensor_f32(ggml_tensor* tensor, const std::vector<float>& values) {
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(float));
        return;
    }
    std::vector<ggml_fp16_t> converted(values.size());
    std::transform(values.begin(), values.end(), converted.begin(), ggml_fp32_to_fp16);
    ggml_backend_tensor_set(tensor, converted.data(), 0, converted.size() * sizeof(ggml_fp16_t));
}

inline std::vector<float> get_tensor_f32(const ggml_tensor* tensor) {
    std::vector<float> result(static_cast<size_t>(ggml_nelements(tensor)));
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, result.data(), 0, result.size() * sizeof(float));
        return result;
    }
    std::vector<ggml_fp16_t> converted(result.size());
    ggml_backend_tensor_get(tensor, converted.data(), 0, converted.size() * sizeof(ggml_fp16_t));
    std::transform(converted.begin(), converted.end(), result.begin(), ggml_fp16_to_fp32);
    return result;
}

} // namespace testing
