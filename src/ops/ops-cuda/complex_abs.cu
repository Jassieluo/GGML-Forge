#include "ops_cuda_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ggml_ops_ext {
namespace cuda {

__global__ void complex_abs_kernel(
    const float* in,
    float* out,
    int64_t n,
    int64_t rows,
    int64_t total,
    bool squared
) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t i = idx % n;
        const int64_t tmp = idx / n;
        const int64_t r = tmp % rows;
        const int64_t b = tmp / rows;
        const float re = in[((b * 2 + 0) * rows + r) * n + i];
        const float im = in[((b * 2 + 1) * rows + r) * n + i];
        const float power = re * re + im * im;
        out[idx] = squared ? power : sqrtf(power);
    }
}

bool ggml_cuda_op_complex_abs_entry(ggml_backend_t backend, struct ggml_tensor* node) {
    const ggml_tensor* x = node->src[0];
    ops_complex_abs_params params;
    std::memcpy(&params, node->op_params, sizeof(params));

    const int64_t n = x->ne[0];
    const int64_t rows = x->ne[1];
    const int64_t batch = x->ne[3];
    const int64_t total = n * rows * batch;
    if (total <= 0) {
        return true;
    }

    int device = ggml_ops_ext_bridge_cuda_get_device(backend);
    cudaStream_t stream = ggml_ops_ext_bridge_cuda_get_stream(backend);
    CUDA_CHECK(cudaSetDevice(device));

    constexpr int threads = 256;
    const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 4096));
    complex_abs_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const float*>(x->data),
        static_cast<float*>(node->data),
        n,
        rows,
        total,
        params.squared != 0);
    return cudaGetLastError() == cudaSuccess;
}

} // namespace cuda
} // namespace ggml_ops_ext
