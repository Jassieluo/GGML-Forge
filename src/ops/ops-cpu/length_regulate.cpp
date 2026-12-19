#include "ops/cpu.h"
#include "ops/ops.h"
#include "ops_cpu_common.h"

#include <cstring>

namespace ggml_ops_ext::cpu {

bool ops_cpu_op_length_regulate(ggml_backend_t backend, ggml_tensor* node) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* durations = node->src[1];
    ops_length_regulate_params params;
    std::memcpy(&params, node->op_params, sizeof(params));

    const int64_t channels = x->ne[0];
    const int64_t frames = x->ne[1];
    const int64_t batch = x->ne[2];
    const bool dur_batched = durations->ne[1] > 1;
    const int64_t total = params.total;
    const float* in = static_cast<const float*>(x->data);
    const int32_t* dur = static_cast<const int32_t*>(durations->data);
    float* out = static_cast<float*>(node->data);
    const size_t frame_bytes = static_cast<size_t>(channels) * sizeof(float);
    const int threads = backend_thread_count(backend);

#pragma omp parallel for num_threads(threads) schedule(static) if (batch > 1)
    for (int64_t b = 0; b < batch; ++b) {
        const float* in_b = in + b * frames * channels;
        const int32_t* dur_b = dur + (dur_batched ? b * frames : 0);
        float* out_b = out + b * total * channels;
        int64_t pos = 0;
        for (int64_t t = 0; t < frames && pos < total; ++t) {
            const int32_t count = dur_b[t];
            for (int32_t k = 0; k < count && pos < total; ++k) {
                std::memcpy(out_b + pos * channels, in_b + t * channels, frame_bytes);
                ++pos;
            }
        }
        if (pos < total) {
            std::memset(out_b + pos * channels,
                        0, static_cast<size_t>(total - pos) * frame_bytes);
        }
    }
    return true;
}

} // namespace ggml_ops_ext::cpu
