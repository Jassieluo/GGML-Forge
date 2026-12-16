#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace gpt_sovits {
// Matches AR/models/utils.py: repetition penalty, top-p on untempered full
// logits (remove the first threshold-crossing token), temperature, then top-k.
inline void apply_t2s_repetition_penalty(
    std::vector<float>& logits,
    const std::vector<int32_t>& history,
    float repetition_penalty
) {
    if (repetition_penalty == 1.0f) return;
    std::vector<bool> seen(logits.size(), false);
    for (int32_t id : history) {
        if (id >= 0 && static_cast<size_t>(id) < logits.size() && !seen[id]) {
            seen[id] = true;
            logits[id] = logits[id] < 0 ? logits[id] * repetition_penalty : logits[id] / repetition_penalty;
        }
    }
}

inline std::vector<double> t2s_sampling_probabilities(
    std::vector<float> logits, const std::vector<int32_t>& history,
    float temperature, int top_k, float top_p, float repetition_penalty) {
    if (logits.empty() || !std::isfinite(temperature) || temperature <= 0 ||
        !std::isfinite(repetition_penalty) || repetition_penalty <= 0 ||
        !std::all_of(logits.begin(), logits.end(), [](float v){ return std::isfinite(v); }))
        throw std::invalid_argument("invalid T2S sampling parameters/logits");
    apply_t2s_repetition_penalty(logits, history, repetition_penalty);
    std::vector<size_t> indices(logits.size()); std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b){ return logits[a] > logits[b]; });
    size_t keep = indices.size();
    if (top_p > 0 && top_p < 1) {
        const double maximum = logits[indices.front()]; double sum = 0, cumulative = 0;
        for (float value : logits) sum += std::exp(value - maximum);
        keep = 0;
        for (size_t id : indices) {
            cumulative += std::exp(logits[id] - maximum) / sum;
            if (keep && cumulative > top_p) break;
            ++keep;
        }
    }
    if (top_k > 0 && static_cast<size_t>(top_k) < keep) {
        const float threshold = logits[indices[top_k - 1]];
        size_t tied = static_cast<size_t>(top_k);
        while (tied < keep && logits[indices[tied]] == threshold) ++tied;
        keep = tied;
    }
    std::vector<double> probabilities(logits.size(), 0);
    const double maximum = logits[indices.front()]; double sum = 0;
    for (size_t i = 0; i < keep; ++i) { const size_t id = indices[i]; probabilities[id] = std::exp((logits[id] - maximum) / temperature); sum += probabilities[id]; }
    for (double& value : probabilities) value /= sum;
    return probabilities;
}
} // namespace gpt_sovits
