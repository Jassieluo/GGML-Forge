#pragma once

#include "ggml.h"
#include "ggml-backend.h"

namespace runtime {

struct ComputePolicy {
    ggml_type activation_type = GGML_TYPE_F32;
    bool cast_f16_weights_on_cpu = true;
    bool cast_f16_inputs_on_cpu = true;
    ggml_prec accumulation_precision = GGML_PREC_F32;

    static constexpr ComputePolicy default_policy() noexcept { return {}; }

    static constexpr ComputePolicy fast_cpu() noexcept {
        ComputePolicy policy;
        policy.cast_f16_weights_on_cpu = false;
        return policy;
    }

    static constexpr ComputePolicy gpu_f16() noexcept {
        ComputePolicy policy;
        policy.activation_type = GGML_TYPE_F16;
        return policy;
    }

    static inline ComputePolicy for_backend(
        ggml_backend_t backend, bool prefer_f16_on_gpu = true
    ) noexcept {
        if (prefer_f16_on_gpu && backend != nullptr) {
            ggml_backend_dev_t device = ggml_backend_get_device(backend);
            if (device != nullptr &&
                ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                return gpu_f16();
            }
        }
        return default_policy();
    }
};

} // namespace runtime
