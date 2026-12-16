#pragma once

#include "providers/tts_provider.h"
#include "ggml-backend.h"
#include "runtime/runtime_internal.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace tts::common {

inline uint64_t fnv1a_hash(const float* audio, size_t n, const std::string& extra) {
    uint64_t h = 14695981039346656037ULL;
    if (audio && n > 0) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(audio);
        for (size_t i = 0; i < n * sizeof(float); ++i) {
            h ^= bytes[i];
            h *= 1099511628211ULL;
        }
    }
    for (unsigned char c : extra) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

class BackendPool {
public:
    BackendPool() = default;
    ~BackendPool() { clear(); }

    BackendPool(const BackendPool&) = delete;
    BackendPool& operator=(const BackendPool&) = delete;

    ggml_backend_t get(const std::string& device, int n_threads) {
        if (auto it = by_dev_.find(device); it != by_dev_.end()) {
            return it->second;
        }
        ggml_backend_t b = ::runtime::create_backend(device, n_threads);
        if (b) {
            by_dev_[device] = b;
            owned_.push_back(b);
        }
        return b;
    }

    ggml_backend_t get_for(const ::runtime::RuntimeConfig& rt, const std::string& component) {
        return get(rt.resolve_device(component), rt.n_threads);
    }

    void clear() noexcept {
        for (auto it = owned_.rbegin(); it != owned_.rend(); ++it) {
            if (*it) ggml_backend_free(*it);
        }
        owned_.clear();
        by_dev_.clear();
    }

private:
    std::unordered_map<std::string, ggml_backend_t> by_dev_;
    std::vector<ggml_backend_t> owned_;
};

inline float get_float_param(
    const SynthesisRequest& request, const char* key, float default_value
) {
    const auto it = request.float_params.find(key);
    return it != request.float_params.end() ? it->second : default_value;
}

inline std::string get_string_param(
    const SynthesisRequest& request, const char* key
) {
    const auto it = request.string_params.find(key);
    return it != request.string_params.end() ? it->second : std::string{};
}

} // namespace tts::common
