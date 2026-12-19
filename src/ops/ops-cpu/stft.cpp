#include "ops/cpu.h"
#include "ops/ops.h"
#include "ops_cpu_common.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#endif
#include <vector>

namespace ggml_ops_ext::cpu {
namespace {

struct FftPlan {
    int size = 0;
    float sign = -1.0f;
    std::vector<int> bitrev;
    std::vector<float> tw_re;
    std::vector<float> tw_im;

    FftPlan(int n, bool inverse)
        : size(n),
          sign(inverse ? 1.0f : -1.0f),
          bitrev(static_cast<size_t>(n), 0),
          tw_re(static_cast<size_t>(n), 0.0f),
          tw_im(static_cast<size_t>(n), 0.0f) {
        for (int i = 1, j = 0; i < n; ++i) {
            int bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j |= bit;
            bitrev[static_cast<size_t>(i)] = j;
        }
        constexpr double kPi = 3.14159265358979323846;
        for (int half = 1; half < n; half <<= 1) {
            const double base_angle = static_cast<double>(sign) * kPi / static_cast<double>(half);
            for (int k = 0; k < half; ++k) {
                const double angle = base_angle * static_cast<double>(k);
                tw_re[static_cast<size_t>(half + k)] = static_cast<float>(std::cos(angle));
                tw_im[static_cast<size_t>(half + k)] = static_cast<float>(std::sin(angle));
            }
        }
    }
};

// In-place iterative radix-2 complex FFT using precomputed bit-reversal and
// twiddle tables (size is a power of two; enforced by the contract).
void fft_radix2(float* re, float* im, const FftPlan& plan) {
    const int size = plan.size;
    for (int i = 1; i < size; ++i) {
        const int j = plan.bitrev[static_cast<size_t>(i)];
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    // Stage len = 2 (half = 1): twiddle = (1, 0)
    for (int start = 0; start < size; start += 2) {
        const float tr = re[start + 1];
        const float ti = im[start + 1];
        re[start + 1] = re[start] - tr;
        im[start + 1] = im[start] - ti;
        re[start] += tr;
        im[start] += ti;
    }
    // Stage len = 4 (half = 2): twiddles = (1, 0), (0, sign)
    if (size >= 4) {
        const float sign = plan.sign;
        for (int start = 0; start < size; start += 4) {
            const float r2 = re[start + 2];
            const float i2 = im[start + 2];
            re[start + 2] = re[start] - r2;
            im[start + 2] = im[start] - i2;
            re[start] += r2;
            im[start] += i2;

            const float tr1 = -im[start + 3] * sign;
            const float ti1 = re[start + 3] * sign;
            re[start + 3] = re[start + 1] - tr1;
            im[start + 3] = im[start + 1] - ti1;
            re[start + 1] += tr1;
            im[start + 1] += ti1;
        }
    }
    for (int len = 8; len <= size; len <<= 1) {
        const int half = len >> 1;
        const float* tw_re = plan.tw_re.data() + half;
        const float* tw_im = plan.tw_im.data() + half;
        for (int start = 0; start < size; start += len) {
            int k = 0;
#if defined(__AVX2__) || defined(_M_AVX2)
            for (; k + 8 <= half; k += 8) {
                const __m256 ra = _mm256_loadu_ps(re + start + k);
                const __m256 ia = _mm256_loadu_ps(im + start + k);
                const __m256 rb = _mm256_loadu_ps(re + start + half + k);
                const __m256 ib = _mm256_loadu_ps(im + start + half + k);
                const __m256 wr = _mm256_loadu_ps(tw_re + k);
                const __m256 wi = _mm256_loadu_ps(tw_im + k);
                const __m256 tr = _mm256_fmsub_ps(rb, wr, _mm256_mul_ps(ib, wi));
                const __m256 ti = _mm256_fmadd_ps(rb, wi, _mm256_mul_ps(ib, wr));
                _mm256_storeu_ps(re + start + k, _mm256_add_ps(ra, tr));
                _mm256_storeu_ps(im + start + k, _mm256_add_ps(ia, ti));
                _mm256_storeu_ps(re + start + half + k, _mm256_sub_ps(ra, tr));
                _mm256_storeu_ps(im + start + half + k, _mm256_sub_ps(ia, ti));
            }
#endif
            for (; k < half; ++k) {
                const int a = start + k;
                const int b = a + half;
                const float wr = tw_re[k];
                const float wi = tw_im[k];
                const float tr = re[b] * wr - im[b] * wi;
                const float ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
    }
}

} // namespace

bool ops_cpu_op_stft(ggml_backend_t backend, ggml_tensor* node) {
    const ggml_tensor* signal = node->src[0];
    const ggml_tensor* window = node->src[1];
    ops_stft_params params;
    std::memcpy(&params, node->op_params, sizeof(params));

    const int n_fft = params.n_fft;
    const int hop = params.hop;
    const int64_t bins = n_fft / 2 + 1;
    const int64_t samples = signal->ne[0];
    const int64_t batch = signal->ne[1];
    const int64_t frames = (samples - n_fft) / hop + 1;
    const int64_t total_frames = batch * frames;
    const float* x = static_cast<const float*>(signal->data);
    const float* w = static_cast<const float*>(window->data);
    float* out = static_cast<float*>(node->data);
    const int threads = backend_thread_count(backend);
    const FftPlan plan(n_fft, false);

#pragma omp parallel num_threads(threads)
    {
        std::vector<float> re(static_cast<size_t>(n_fft));
        std::vector<float> im(static_cast<size_t>(n_fft));
#pragma omp for schedule(static)
        for (int64_t bf = 0; bf < total_frames; ++bf) {
            const int64_t b = bf / frames;
            const int64_t f = bf % frames;
            const float* frame = x + b * samples + f * hop;
            int i = 0;
#if defined(__AVX2__) || defined(_M_AVX2)
            for (; i + 8 <= n_fft; i += 8) {
                _mm256_storeu_ps(re.data() + i,
                                 _mm256_mul_ps(_mm256_loadu_ps(frame + i),
                                               _mm256_loadu_ps(w + i)));
                _mm256_storeu_ps(im.data() + i, _mm256_setzero_ps());
            }
#endif
            for (; i < n_fft; ++i) {
                re[static_cast<size_t>(i)] = frame[i] * w[i];
                im[static_cast<size_t>(i)] = 0.0f;
            }
            fft_radix2(re.data(), im.data(), plan);
            float* out_re = out + ((b * 2 + 0) * frames + f) * bins;
            float* out_im = out + ((b * 2 + 1) * frames + f) * bins;
            std::memcpy(out_re, re.data(), static_cast<size_t>(bins) * sizeof(float));
            std::memcpy(out_im, im.data(), static_cast<size_t>(bins) * sizeof(float));
        }
    }
    return true;
}

bool ops_cpu_op_fft(ggml_backend_t backend, ggml_tensor* node) {
    const ggml_tensor* x = node->src[0];
    ops_fft_params params;
    std::memcpy(&params, node->op_params, sizeof(params));

    const int n = static_cast<int>(x->ne[0]);
    const int64_t rows = x->ne[1];
    const int64_t batch = x->ne[3];
    const int64_t total_rows = batch * rows;
    const float* in = static_cast<const float*>(x->data);
    float* out = static_cast<float*>(node->data);
    const int threads = backend_thread_count(backend);
    const bool inverse = params.inverse != 0;
    const float scale = inverse ? 1.0f / static_cast<float>(n) : 1.0f;
    const FftPlan plan(n, inverse);

#pragma omp parallel num_threads(threads)
    {
        std::vector<float> re(static_cast<size_t>(n));
        std::vector<float> im(static_cast<size_t>(n));
#pragma omp for schedule(static)
        for (int64_t br = 0; br < total_rows; ++br) {
            const int64_t b = br / rows;
            const int64_t r = br % rows;
            const float* in_re = in + ((b * 2 + 0) * rows + r) * n;
            const float* in_im = in + ((b * 2 + 1) * rows + r) * n;
            std::memcpy(re.data(), in_re, static_cast<size_t>(n) * sizeof(float));
            std::memcpy(im.data(), in_im, static_cast<size_t>(n) * sizeof(float));
            fft_radix2(re.data(), im.data(), plan);
            float* out_re = out + ((b * 2 + 0) * rows + r) * n;
            float* out_im = out + ((b * 2 + 1) * rows + r) * n;
            if (inverse) {
                int i = 0;
#if defined(__AVX2__) || defined(_M_AVX2)
                const __m256 vscale = _mm256_set1_ps(scale);
                for (; i + 8 <= n; i += 8) {
                    _mm256_storeu_ps(out_re + i, _mm256_mul_ps(_mm256_loadu_ps(re.data() + i), vscale));
                    _mm256_storeu_ps(out_im + i, _mm256_mul_ps(_mm256_loadu_ps(im.data() + i), vscale));
                }
#endif
                for (; i < n; ++i) {
                    out_re[i] = re[static_cast<size_t>(i)] * scale;
                    out_im[i] = im[static_cast<size_t>(i)] * scale;
                }
            } else {
                std::memcpy(out_re, re.data(), static_cast<size_t>(n) * sizeof(float));
                std::memcpy(out_im, im.data(), static_cast<size_t>(n) * sizeof(float));
            }
        }
    }
    return true;
}

bool ops_cpu_op_istft(ggml_backend_t backend, ggml_tensor* node) {
    const ggml_tensor* spectrum = node->src[0];
    const ggml_tensor* window = node->src[1];
    ops_stft_params params;
    std::memcpy(&params, node->op_params, sizeof(params));

    const int n_fft = params.n_fft;
    const int hop = params.hop;
    const int64_t bins = n_fft / 2 + 1;
    const int64_t frames = spectrum->ne[1];
    const int64_t batch = spectrum->ne[3];
    const int64_t total_frames = batch * frames;
    const int64_t samples = (frames - 1) * hop + n_fft;
    const float* spec = static_cast<const float*>(spectrum->data);
    const float* w = static_cast<const float*>(window->data);
    float* out = static_cast<float*>(node->data);
    const int threads = backend_thread_count(backend);
    const FftPlan plan(n_fft, true);
    const float inv_size = 1.0f / static_cast<float>(n_fft);

    // Pass 1: parallelize per-frame IFFT + windowing across all (batch, frames).
    std::vector<float> frame_time(static_cast<size_t>(total_frames * n_fft));
#pragma omp parallel num_threads(threads)
    {
        std::vector<float> re(static_cast<size_t>(n_fft));
        std::vector<float> im(static_cast<size_t>(n_fft));
#pragma omp for schedule(static)
        for (int64_t bf = 0; bf < total_frames; ++bf) {
            const int64_t b = bf / frames;
            const int64_t f = bf % frames;
            const float* row_re = spec + ((b * 2 + 0) * frames + f) * bins;
            const float* row_im = spec + ((b * 2 + 1) * frames + f) * bins;
            std::memcpy(re.data(), row_re, static_cast<size_t>(bins) * sizeof(float));
            std::memcpy(im.data(), row_im, static_cast<size_t>(bins) * sizeof(float));
            for (int64_t k = bins; k < n_fft; ++k) {
                re[static_cast<size_t>(k)] = row_re[n_fft - k];
                im[static_cast<size_t>(k)] = -row_im[n_fft - k];
            }
            fft_radix2(re.data(), im.data(), plan);
            float* dst_frame = frame_time.data() + bf * n_fft;
            int i = 0;
#if defined(__AVX2__) || defined(_M_AVX2)
            const __m256 vscale = _mm256_set1_ps(inv_size);
            for (; i + 8 <= n_fft; i += 8) {
                const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(re.data() + i), vscale);
                _mm256_storeu_ps(dst_frame + i, _mm256_mul_ps(v, _mm256_loadu_ps(w + i)));
            }
#endif
            for (; i < n_fft; ++i) {
                dst_frame[i] = re[static_cast<size_t>(i)] * inv_size * w[i];
            }
        }
    }

    // Pass 2: precompute inverse NOLA envelope once, then gather overlap-add in parallel
    // across all output samples (race-free even when batch == 1).
    std::vector<float> inv_env(static_cast<size_t>(samples));
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t t = 0; t < samples; ++t) {
        const int64_t f_min = (t >= n_fft) ? ((t - n_fft + hop) / hop) : 0;
        const int64_t f_max = std::min<int64_t>(frames - 1, t / hop);
        float env = 0.0f;
        for (int64_t f = f_min; f <= f_max; ++f) {
            const float wi = w[t - f * hop];
            env += wi * wi;
        }
        inv_env[static_cast<size_t>(t)] = env > 1e-10f ? (1.0f / env) : 0.0f;
    }

    const int64_t total_samples = batch * samples;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t bt = 0; bt < total_samples; ++bt) {
        const int64_t b = bt / samples;
        const int64_t t = bt % samples;
        const int64_t f_min = (t >= n_fft) ? ((t - n_fft + hop) / hop) : 0;
        const int64_t f_max = std::min<int64_t>(frames - 1, t / hop);
        const float* ft_batch = frame_time.data() + b * frames * n_fft;
        float acc = 0.0f;
        for (int64_t f = f_min; f <= f_max; ++f) {
            acc += ft_batch[f * n_fft + (t - f * hop)];
        }
        out[bt] = acc * inv_env[static_cast<size_t>(t)];
    }
    return true;
}

} // namespace ggml_ops_ext::cpu
