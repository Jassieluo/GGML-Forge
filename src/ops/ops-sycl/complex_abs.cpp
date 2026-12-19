#include "common.hpp"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "ops/ops.h"
#include "ops_sycl.h"

#include <cstring>

namespace ggml_ops_ext {
namespace sycl {

class ComplexAbsSYCLKernel;

bool ggml_sycl_op_complex_abs_entry(ggml_backend_t backend, struct ggml_tensor* node) {
    ::sycl::queue* queue =
        static_cast<::sycl::queue*>(ggml_ops_ext_bridge_sycl_get_queue(backend));
    if (!queue) {
        return false;
    }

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

    const float* in = static_cast<const float*>(x->data);
    float* out = static_cast<float*>(node->data);
    const bool squared = params.squared != 0;

    try {
        queue->submit([&](::sycl::handler& handler) {
            handler.parallel_for<ComplexAbsSYCLKernel>(
                ::sycl::range<1>(static_cast<size_t>(total)), [=](::sycl::id<1> id) {
                    const int64_t idx = static_cast<int64_t>(id[0]);
                    const int64_t i = idx % n;
                    const int64_t tmp = idx / n;
                    const int64_t r = tmp % rows;
                    const int64_t b = tmp / rows;
                    const float re = in[((b * 2 + 0) * rows + r) * n + i];
                    const float im = in[((b * 2 + 1) * rows + r) * n + i];
                    const float power = re * re + im * im;
                    out[idx] = squared ? power : ::sycl::sqrt(power);
                });
        });
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

} // namespace sycl
} // namespace ggml_ops_ext
