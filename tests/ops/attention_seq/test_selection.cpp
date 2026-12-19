#include "harness/backend_fixture.h"
#include "ops/ops.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

bool expected_compare(float a, float b, ggml_ops_ext::ops_compare_mode mode) {
    switch (mode) {
    case ggml_ops_ext::ops_compare_mode::equal: return a == b;
    case ggml_ops_ext::ops_compare_mode::not_equal: return a != b;
    case ggml_ops_ext::ops_compare_mode::less: return a < b;
    case ggml_ops_ext::ops_compare_mode::less_equal: return a <= b;
    case ggml_ops_ext::ops_compare_mode::greater: return a > b;
    case ggml_ops_ext::ops_compare_mode::greater_equal: return a >= b;
    }
    return false;
}

bool run_case(ggml_backend_t backend, const std::string& name,
              ggml_ops_ext::ops_compare_mode mode, ggml_type type = GGML_TYPE_F32) {
    const std::vector<float> lhs = {-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const std::vector<float> rhs = {-2, 0, 0, 0, 3, 2, 5, 5, 7, 6, 9, 9};
    std::vector<ggml_bf16_t> lhs_bf16;
    std::vector<ggml_bf16_t> rhs_bf16;
    if (type == GGML_TYPE_BF16) {
        lhs_bf16.resize(lhs.size());
        rhs_bf16.resize(rhs.size());
        for (size_t i = 0; i < lhs.size(); ++i) {
            lhs_bf16[i] = ggml_fp32_to_bf16(lhs[i]);
            rhs_bf16[i] = ggml_fp32_to_bf16(rhs[i]);
        }
    }
    ggml_context* context = ggml_init({1024 * 1024, nullptr, true});
    ggml_tensor* a = ggml_new_tensor_2d(context, type, 4, 3);
    ggml_tensor* b = ggml_new_tensor_2d(context, type, 4, 3);
    ggml_tensor* mask = ggml_ops_compare(context, a, b, mode, backend);
    ggml_tensor* inverse = ggml_ops_logical(context, mask, nullptr,
        ggml_ops_ext::ops_logical_mode::logical_not, backend);
    ggml_tensor* chosen = ggml_ops_where(context, inverse, a, b, backend);
    if (!mask || !inverse || !chosen) { ggml_free(context); return false; }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (type == GGML_TYPE_BF16) {
        ggml_backend_tensor_set(a, lhs_bf16.data(), 0, lhs_bf16.size() * sizeof(ggml_bf16_t));
        ggml_backend_tensor_set(b, rhs_bf16.data(), 0, rhs_bf16.size() * sizeof(ggml_bf16_t));
    } else {
        ggml_backend_tensor_set(a, lhs.data(), 0, lhs.size() * sizeof(float));
        ggml_backend_tensor_set(b, rhs.data(), 0, rhs.size() * sizeof(float));
    }
    ggml_cgraph* graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, chosen);
    const ggml_status status = ggml_ops_ext::ops_backend_graph_compute(backend, graph);
    std::vector<float> actual(lhs.size());
    if (status == GGML_STATUS_SUCCESS) {
        if (type == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> actual_bf16(lhs.size());
            ggml_backend_tensor_get(chosen, actual_bf16.data(), 0, actual_bf16.size() * sizeof(ggml_bf16_t));
            for (size_t i = 0; i < actual.size(); ++i) actual[i] = ggml_bf16_to_fp32(actual_bf16[i]);
        } else {
            ggml_backend_tensor_get(chosen, actual.data(), 0, actual.size() * sizeof(float));
        }
    }
    bool passed = status == GGML_STATUS_SUCCESS;
    for (size_t i = 0; i < actual.size(); ++i) {
        const bool comparison = expected_compare(lhs[i], rhs[i], mode);
        const float expected = comparison ? rhs[i] : lhs[i];
        passed &= std::abs(actual[i] - expected) < 1e-6f;
    }
    std::cout << name << " selection " << (type == GGML_TYPE_BF16 ? "bf16 " : "f32 ")
              << "mode=" << static_cast<int>(mode)
              << (passed ? " PASSED\n" : " FAILED\n");
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    return passed;
}

int main() {
    testing::init_ops_backends();
    testing::OpsHookGuard hook_guard;
    bool passed = true;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        const std::string name = device ? ggml_backend_dev_name(device) : "";
        if (name.rfind("CPU", 0) && name.rfind("CUDA", 0) && name.rfind("SYCL", 0)) continue;
        ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
        if (!backend) continue;
        for (int mode = 0; mode <= static_cast<int>(ggml_ops_ext::ops_compare_mode::greater_equal); ++mode) {
            passed &= run_case(backend, name, static_cast<ggml_ops_ext::ops_compare_mode>(mode));
            passed &= run_case(backend, name, static_cast<ggml_ops_ext::ops_compare_mode>(mode), GGML_TYPE_BF16);
        }
        ggml_backend_free(backend);
    }
    return passed ? 0 : 1;
}
