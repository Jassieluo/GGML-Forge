#pragma once

#include <cstddef>
#include <functional>
#include <vector>

namespace nn::diffusion {

// Diffusers / Flow-Matching sinusoidal timestep embedding:
// [cos(w * t * scale), sin(w * t * scale)] with log-spaced frequencies.
std::vector<float> sinusoidal_timestep_embedding(
    float t, int dim, float max_period = 10000.0f, float scale = 1000.0f);

// Linear or F5-TTS sway-sampled timestep schedule from t_start -> t_end with `steps + 1` points.
std::vector<float> make_linear_schedule(
    int steps, float t_start = 0.0f, float t_end = 1.0f, float sway_coef = 0.0f);

// Classifier-free guidance blend: out = uncond + cfg_scale * (cond - uncond).
void apply_cfg(
    const float* cond, const float* uncond, float* out, size_t count, float cfg_scale);

// Single ODE Euler step: x_{k+1} = x_k + dt * v(x_k, t_k).
void euler_step(float* x, const float* velocity, size_t count, float dt);

using VelocityFn = std::function<void(const float* x_in, float t, float* v_out)>;

// Second-order explicit midpoint ODE integrator over `schedule` (length steps + 1).
void midpoint_integrate(
    float* x, size_t count, const std::vector<float>& schedule, const VelocityFn& velocity_fn);

// Second-order Heun trapezoidal ODE integrator over `schedule` (length steps + 1).
void heun_integrate(
    float* x, size_t count, const std::vector<float>& schedule, const VelocityFn& velocity_fn);

} // namespace nn::diffusion
