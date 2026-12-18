#include "nn/diffusion/flow_matching.h"

#include <cmath>
#include <stdexcept>

namespace nn::diffusion {

std::vector<float> sinusoidal_timestep_embedding(
    float t, int dim, float max_period, float scale
) {
    if (dim <= 0) {
        throw std::invalid_argument("nn::diffusion::sinusoidal_timestep_embedding: dim must be positive");
    }
    const int half = dim / 2;
    std::vector<float> emb(static_cast<size_t>(dim), 0.0f);
    if (half > 0) {
        const double log_period = std::log(static_cast<double>(max_period));
        const double denom = (half > 1) ? static_cast<double>(half - 1) : 1.0;
        const double scaled_t = static_cast<double>(t) * static_cast<double>(scale);
        for (int i = 0; i < half; ++i) {
            const double freq = std::exp(-log_period * static_cast<double>(i) / denom);
            const double angle = scaled_t * freq;
            emb[static_cast<size_t>(i)] = static_cast<float>(std::cos(angle));
            emb[static_cast<size_t>(half + i)] = static_cast<float>(std::sin(angle));
        }
    }
    return emb;
}

std::vector<float> make_linear_schedule(
    int steps, float t_start, float t_end, float sway_coef
) {
    if (steps <= 0) {
        throw std::invalid_argument("nn::diffusion::make_linear_schedule: steps must be positive");
    }
    std::vector<float> sched(static_cast<size_t>(steps) + 1);
    for (int i = 0; i <= steps; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(steps);
        double t = t_start + (t_end - t_start) * u;
        if (sway_coef != 0.0f) {
            // Applies standard F5 sway warp on normalized [0, 1] then maps into [t_start, t_end].
            const double w = u + static_cast<double>(sway_coef) * (std::cos(3.14159265358979323846 * 0.5 * u) - 1.0 + u);
            t = t_start + (t_end - t_start) * w;
        }
        sched[static_cast<size_t>(i)] = static_cast<float>(t);
    }
    return sched;
}

void apply_cfg(
    const float* cond, const float* uncond, float* out, size_t count, float cfg_scale
) {
    if (!cond || !uncond || !out) return;
    for (size_t i = 0; i < count; ++i) {
        out[i] = uncond[i] + cfg_scale * (cond[i] - uncond[i]);
    }
}

void euler_step(float* x, const float* velocity, size_t count, float dt) {
    if (!x || !velocity) return;
    for (size_t i = 0; i < count; ++i) {
        x[i] += dt * velocity[i];
    }
}

void midpoint_integrate(
    float* x, size_t count, const std::vector<float>& schedule, const VelocityFn& velocity_fn
) {
    if (!x || schedule.size() < 2 || !velocity_fn) return;
    std::vector<float> v1(count);
    std::vector<float> x_mid(count);
    std::vector<float> v_mid(count);
    for (size_t step = 0; step + 1 < schedule.size(); ++step) {
        const float t0 = schedule[step];
        const float t1 = schedule[step + 1];
        const float dt = t1 - t0;
        velocity_fn(x, t0, v1.data());
        for (size_t i = 0; i < count; ++i) {
            x_mid[i] = x[i] + 0.5f * dt * v1[i];
        }
        velocity_fn(x_mid.data(), t0 + 0.5f * dt, v_mid.data());
        for (size_t i = 0; i < count; ++i) {
            x[i] += dt * v_mid[i];
        }
    }
}

void heun_integrate(
    float* x, size_t count, const std::vector<float>& schedule, const VelocityFn& velocity_fn
) {
    if (!x || schedule.size() < 2 || !velocity_fn) return;
    std::vector<float> v1(count);
    std::vector<float> v2(count);
    std::vector<float> x_pred(count);
    for (size_t step = 0; step + 1 < schedule.size(); ++step) {
        const float t0 = schedule[step];
        const float t1 = schedule[step + 1];
        const float dt = t1 - t0;
        velocity_fn(x, t0, v1.data());
        if (step + 2 == schedule.size()) {
            euler_step(x, v1.data(), count, dt);
            break;
        }
        for (size_t i = 0; i < count; ++i) {
            x_pred[i] = x[i] + dt * v1[i];
        }
        velocity_fn(x_pred.data(), t1, v2.data());
        for (size_t i = 0; i < count; ++i) {
            x[i] += 0.5f * dt * (v1[i] + v2[i]);
        }
    }
}

} // namespace nn::diffusion
