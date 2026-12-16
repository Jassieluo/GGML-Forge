#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace tts::common {

inline void apply_repetition_penalty(
    float* logits,
    int vocab,
    const std::vector<int32_t>& history,
    float penalty,
    bool deduplicate = true
) {
    if (!logits || vocab <= 0 || history.empty() || penalty <= 0.0f || penalty == 1.0f) {
        return;
    }
    if (deduplicate) {
        std::vector<uint8_t> seen(static_cast<size_t>(vocab), 0);
        for (int32_t tok : history) {
            if (tok >= 0 && tok < vocab && !seen[static_cast<size_t>(tok)]) {
                seen[static_cast<size_t>(tok)] = 1;
                float& s = logits[tok];
                if (std::isfinite(s)) {
                    s = (s < 0.0f) ? (s * penalty) : (s / penalty);
                }
            }
        }
    } else {
        for (int32_t tok : history) {
            if (tok >= 0 && tok < vocab) {
                float& s = logits[tok];
                s = (s < 0.0f) ? (s * penalty) : (s / penalty);
            }
        }
    }
}

inline int32_t argmax_finite(const float* logits, int vocab) {
    if (!logits || vocab <= 0) return 0;
    int32_t best_idx = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab; ++i) {
        if (std::isfinite(logits[i]) && logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }
    return best_idx;
}

inline int32_t sample_categorical(
    const double* weights, int count, double sum_w, std::mt19937_64& rng
) {
    if (!weights || count <= 0) return 0;
    if (sum_w <= 0.0) return 0;
    std::uniform_real_distribution<double> u01(0.0, sum_w);
    double r = u01(rng);
    for (int i = 0; i < count; ++i) {
        r -= weights[i];
        if (r <= 0.0) return i;
    }
    return count - 1;
}

} // namespace tts::common
