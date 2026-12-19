#include "ops/cpu.h"
#include "ops/ops.h"
#include "ops_cpu_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ggml_ops_ext::cpu {
namespace {

constexpr int64_t kFilterSize = 12;
constexpr int64_t kPadding = 5;
constexpr int64_t kTileSize = 128;
constexpr int64_t kLocalSamples = 2 * kTileSize + kFilterSize - 2;

float load_float(const ggml_tensor *tensor, int64_t byte_offset) {
  const char *address = static_cast<const char *>(tensor->data) + byte_offset;
  return tensor->type == GGML_TYPE_F32
             ? *reinterpret_cast<const float *>(address)
             : ops_cpu_f16_to_f32(
                   *reinterpret_cast<const ggml_fp16_t *>(address));
}

template <typename T>
void execute(const ggml_tensor *x, const ggml_tensor *up,
             const ggml_tensor *down, const ggml_tensor *alpha,
             const ggml_tensor *beta, ggml_tensor *output, int threads) {
  const int64_t length = x->ne[0];
  const int64_t channels = x->ne[1];
  const int64_t batch2 = x->ne[2];
  const int64_t batch = batch2 * x->ne[3];
  const int64_t tiles = (length + kTileSize - 1) / kTileSize;
  const int64_t rows = batch * channels;

#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t row = 0; row < rows; ++row) {
    const int64_t channel = row % channels;
    const int64_t batch_index = row / channels;
    const int64_t i2 = batch_index % batch2;
    const int64_t i3 = batch_index / batch2;
    const float a = load_float(alpha, channel * alpha->nb[0]);
    const float b = load_float(beta, channel * beta->nb[0]);
    std::array<float, kFilterSize> up_values{};
    std::array<float, kFilterSize> down_values{};
    for (int64_t kernel = 0; kernel < kFilterSize; ++kernel) {
      up_values[kernel] =
          load_float(up, channel * up->nb[2] + kernel * up->nb[0]);
      down_values[kernel] =
          load_float(down, channel * down->nb[2] + kernel * down->nb[0]);
    }

    // The 12-tap upsample filter only uses every other tap for each output
    // parity: even output u = 2m uses up[11], up[9], ..., up[1] on
    // x[m-3..m+2]; odd u = 2m+1 uses up[10], ..., up[0] on x[m-2..m+3].
    // Evaluate the two six-tap dot products over a clamped input row once
    // instead of the per-sample branchy kernel loop.
    const int64_t xbase = i3 * x->nb[3] + i2 * x->nb[2] + channel * x->nb[1];
    std::vector<float> xpad(static_cast<size_t>(length + 6));
    for (int64_t i = 0; i < length + 6; ++i) {
      const int64_t index = std::clamp<int64_t>(i - 3, 0, length - 1);
      xpad[static_cast<size_t>(i)] = load_float(x, xbase + index * x->nb[0]);
    }
    float even_weights[6];
    float odd_weights[6];
    for (int j = 0; j < 6; ++j) {
      even_weights[j] = up_values[11 - 2 * j];
      odd_weights[j] = up_values[10 - 2 * j];
    }
    std::vector<float> upsampled(static_cast<size_t>(2 * length));
    const bool identity = std::fabs(b) < 1e-9f;
    for (int64_t m = 0; m < length; ++m) {
      float even = 0.0f;
      float odd = 0.0f;
      for (int j = 0; j < 6; ++j) {
        even += even_weights[j] * xpad[static_cast<size_t>(m + j)];
        odd += odd_weights[j] * xpad[static_cast<size_t>(m + 1 + j)];
      }
      even *= 2.0f;
      odd *= 2.0f;
      if (identity) {
        upsampled[static_cast<size_t>(2 * m)] = even;
        upsampled[static_cast<size_t>(2 * m + 1)] = odd;
      } else {
        const float even_sine = std::sin(even * a);
        const float odd_sine = std::sin(odd * a);
        upsampled[static_cast<size_t>(2 * m)] =
            even + even_sine * even_sine / (b + 1e-9f);
        upsampled[static_cast<size_t>(2 * m + 1)] =
            odd + odd_sine * odd_sine / (b + 1e-9f);
      }
    }

    for (int64_t tile = 0; tile < tiles; ++tile) {
      std::array<float, kLocalSamples> activated{};
      const int64_t output_start = tile * kTileSize;
      const int64_t upsample_start = 2 * output_start - kPadding;
      for (int64_t local = 0; local < kLocalSamples; ++local) {
        const int64_t upsample_index = upsample_start + local;
        const int64_t clamped_upsample =
            upsample_index < 0
                ? 0
                : (upsample_index >= 2 * length ? 2 * length - 1
                                                : upsample_index);
        activated[static_cast<size_t>(local)] = upsampled[clamped_upsample];
      }

      const int64_t tile_outputs =
          std::min<int64_t>(kTileSize, length - output_start);
      for (int64_t lane = 0; lane < tile_outputs; ++lane) {
        float value = 0.0f;
        for (int64_t kernel = 0; kernel < kFilterSize; ++kernel) {
          value += activated[2 * lane + kernel] * down_values[kernel];
        }
        const int64_t output_offset = i3 * output->nb[3] + i2 * output->nb[2] +
                                      channel * output->nb[1] +
                                      (output_start + lane) * output->nb[0];
        write_val(reinterpret_cast<T *>(static_cast<char *>(output->data) +
                                        output_offset),
                  value);
      }
    }
  }
}

} // namespace

bool ops_cpu_op_alias_free_activation(ggml_backend_t backend,
                                      ggml_tensor *node) {
  if (!node) {
    return false;
  }
  ops_request request{ggml_backend_get_device(backend),
                      GGML_OP_OPS_VIRT_ALIAS_FREE_ACTIVATION,
                      node->src,
                      5,
                      nullptr,
                      0,
                      node};
  if (!ops_validate_alias_free_activation(request)) {
    return false;
  }
  const int threads = backend_thread_count(backend);
  if (node->type == GGML_TYPE_F32) {
    execute<float>(node->src[0], node->src[1], node->src[2], node->src[3],
                   node->src[4], node, threads);
    return true;
  }
  if (node->type == GGML_TYPE_F16) {
    execute<ggml_fp16_t>(node->src[0], node->src[1], node->src[2], node->src[3],
                         node->src[4], node, threads);
    return true;
  }
  return false;
}

} // namespace ggml_ops_ext::cpu
