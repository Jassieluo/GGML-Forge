#include "nn/nn.h"
#include "ops/ops.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include "ggml-backend.h"
#include "harness/backend_fixture.h"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_equal(const std::vector<float>& actual, const std::vector<float>& expected) {
    require(actual.size() == expected.size(), "vector size mismatch");
    for (size_t i = 0; i < actual.size(); ++i) {
        if (std::fabs(actual[i] - expected[i]) > 1e-6f) {
            throw std::runtime_error("vector value mismatch");
        }
    }
}

} // namespace

int main() {
    static_assert(!std::is_copy_constructible_v<tensor::Context>);
    static_assert(std::is_move_constructible_v<tensor::Context>);

    testing::init_ops_backends();
    ggml_ops_ext::acquire_ops_hook();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    require(backend != nullptr, "failed to create CPU backend");

    try {
        // 1. Symbolic constants, zeros, fill, input + Graph execution + persistent rebinding
        {
            tensor::Context ctx(backend);
            std::vector<float> input_data{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
            std::array<int32_t, 3> ids{7, 8, 9};

            tensor::Tensor x = ctx.input<float>("input", {3, 2});
            tensor::Tensor c = ctx.constant<int32_t>("ids", {3}, tensor::data::copy(ids));
            tensor::Tensor zeros = ctx.zeros<float>("zeros", {3, 2});
            tensor::Tensor filled = ctx.full<float>("filled", {3, 2}, 2.5f);

            ggml_tensor* sum_raw = ggml_add(ctx.native_handle(), x.raw(), zeros.raw());
            tensor::Tensor sum = ctx.wrap(sum_raw);
            tensor::Tensor combined = sum + filled;

            runtime::Executor exec(backend);
            runtime::Graph graph = exec.build(ctx, {combined, c}, {.persistent = true});
            graph.set_input(x, input_data);
            graph.run();

            const std::vector<float> actual = graph.read_output<float>(combined);
            require_equal(actual, {3.5f, 4.5f, 5.5f, 6.5f, 7.5f, 8.5f});

            const std::vector<int32_t> actual_ids = graph.read_output<int32_t>(c);
            require(actual_ids == std::vector<int32_t>{7, 8, 9}, "constant copy mismatch");

            std::vector<float> rebound{6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f};
            graph.set_input(x, rebound);
            graph.run();
            require_equal(graph.read_output<float>(combined),
                          {8.5f, 7.5f, 6.5f, 5.5f, 4.5f, 3.5f});

            bool rejected_bad_count = false;
            try {
                graph.set_input(x, rebound.data(), rebound.size() - 1);
            } catch (const std::invalid_argument&) {
                rejected_bad_count = true;
            }
            require(rejected_bad_count, "mismatched input size was not rejected");

            ctx.reset();
            tensor::Tensor after_reset = ctx.input<float>("after_reset", {2});
            require(after_reset.defined() && after_reset.numel() == 2,
                    "context reset did not allow a fresh graph declaration");
        }

        // 2. One-shot constant add execution
        {
            tensor::Context execution_context(backend);
            std::vector<float> lhs_data{1.0f, 2.0f, 3.0f, 4.0f};
            std::vector<float> rhs_data{4.0f, 3.0f, 2.0f, 1.0f};
            tensor::Tensor lhs = execution_context.input<float>("lhs", {4});
            tensor::Tensor rhs = execution_context.input<float>("rhs", {4});
            tensor::Tensor output = lhs + rhs;

            runtime::Executor executor(backend);
            runtime::Graph graph = executor.build(execution_context, output);
            graph.set_input(lhs, lhs_data);
            graph.set_input(rhs, rhs_data);
            require(graph.is_valid() && graph.node_count() > 0, "graph did not build execution graph");
            graph.run();
            require_equal(graph.read_output<float>(output), {5.0f, 5.0f, 5.0f, 5.0f});
        }

        // 3. Depthwise nn::Conv2d with PyTorch [B, C, H, W] Tensor
        {
            tensor::Context conv_context(backend);
            std::vector<float> conv_input_data{1.0f, 2.0f, 3.0f, 4.0f};
            std::vector<float> conv_weight_data{2.0f, 3.0f};
            tensor::Tensor conv_input = conv_context.constant<float>(
                "conv.input", {1, 2, 1, 2}, conv_input_data);
            tensor::Tensor conv_weight = conv_context.constant<float>(
                "conv.weight", {2, 1, 1, 1}, conv_weight_data);

            nn::Conv2d depthwise;
            depthwise.groups = 2;
            depthwise.weight.bind(conv_weight);
            tensor::Tensor conv_output = depthwise(conv_context, conv_input);
            require(conv_output.defined(), "nn::Conv2d rejected depthwise weights");
            require((conv_output.shape() == tensor::Shape{1, 2, 1, 2}), "nn::Conv2d output shape mismatch");

            runtime::Executor conv_executor(backend);
            runtime::Graph conv_graph = conv_executor.build(conv_context, conv_output);
            conv_graph.run();
            require_equal(conv_graph.read_output<float>(conv_output), {2.0f, 4.0f, 9.0f, 12.0f});
        }
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << std::endl;
        ggml_backend_free(backend);
        ggml_ops_ext::release_ops_hook();
        return 1;
    } catch (...) {
        std::cerr << "FAILED: unknown exception" << std::endl;
        ggml_backend_free(backend);
        ggml_ops_ext::release_ops_hook();
        return 1;
    }

    ggml_backend_free(backend);
    ggml_ops_ext::release_ops_hook();
    std::cout << "tensor::Context + nn::Conv2d tests passed\n";
    return 0;
}
