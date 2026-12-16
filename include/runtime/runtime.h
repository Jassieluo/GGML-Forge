#pragma once

#include <stddef.h>
#include <stdint.h>
#ifndef __cplusplus
#include <stdbool.h>
#endif

#ifdef _WIN32
#  if defined(GGML_RUNTIME_BUILD_SHARED)
#    define GGML_RUNTIME_API __declspec(dllexport)
#  elif defined(GGML_RUNTIME_USE_SHARED)
#    define GGML_RUNTIME_API __declspec(dllimport)
#  else
#    define GGML_RUNTIME_API
#  endif
#else
#  define GGML_RUNTIME_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ggml_runtime* ggml_runtime_ptr;

enum ggml_runtime_component_residency {
    GGML_RUNTIME_RESIDENCY_RESIDENT = 0,
    GGML_RUNTIME_RESIDENCY_ON_DEMAND = 1,
};

struct ggml_runtime_params {
    const char* device;        // "auto", "cpu", or an exact GGML backend device name such as "CUDA0"
    uint32_t n_threads;        // CPU worker count per execution lane.
    uint32_t max_concurrency;  // Maximum number of provider execution lanes.
};

GGML_RUNTIME_API struct ggml_runtime_params ggml_runtime_default_params(void);
GGML_RUNTIME_API ggml_runtime_ptr ggml_runtime_create(struct ggml_runtime_params params);
GGML_RUNTIME_API void ggml_runtime_free(ggml_runtime_ptr rt);
GGML_RUNTIME_API const char* ggml_runtime_get_device(ggml_runtime_ptr rt);
GGML_RUNTIME_API uint32_t ggml_runtime_get_thread_count(ggml_runtime_ptr rt);
GGML_RUNTIME_API uint32_t ggml_runtime_get_max_concurrency(ggml_runtime_ptr rt);

// Sets a machine-specific policy for models loaded after this call. A null or
// empty device inherits the runtime default device.
GGML_RUNTIME_API bool ggml_runtime_set_component_policy(
    ggml_runtime_ptr rt,
    const char* component,
    const char* device,
    enum ggml_runtime_component_residency residency
);

GGML_RUNTIME_API const char* ggml_runtime_get_last_error(void);
GGML_RUNTIME_API void ggml_runtime_clear_last_error(void);
GGML_RUNTIME_API void ggml_runtime_set_log_level(int level); // 0 = Info, 1 = Warning, 2 = Error, 3 = Debug
GGML_RUNTIME_API int ggml_runtime_get_log_level(void);

#ifdef __cplusplus
}
#endif
