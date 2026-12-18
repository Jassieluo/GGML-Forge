#include "nn/nn.h"
#include "ops/ops.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include "harness/backend_fixture.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

bool check_error(const std::string& label, const std::vector<float>& actual,
                 const std::vector<float>& expected, float tolerance) {
    float maximum = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        maximum = std::max(maximum, std::abs(actual[i] - expected[i]));
    }
    const bool passed = maximum <= tolerance;
    std::cout << label << " error=" << maximum << (passed ? " PASSED\n" : " FAILED\n");
    return passed;
}

std::vector<float> random_values(size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> values(count);
    for (float& value : values) value = dist(rng);
    return values;
}

std::vector<float> host_linear(const std::vector<float>& x, const std::vector<float>& w,
                               const std::vector<float>& b, int64_t tokens, int64_t in_dim,
                               int64_t out_dim) {
    std::vector<float> out(static_cast<size_t>(tokens * out_dim));
    for (int64_t t = 0; t < tokens; ++t) {
        for (int64_t o = 0; o < out_dim; ++o) {
            float value = b[static_cast<size_t>(o)];
            for (int64_t i = 0; i < in_dim; ++i) {
                value += w[static_cast<size_t>(o * in_dim + i)] * x[static_cast<size_t>(t * in_dim + i)];
            }
            out[static_cast<size_t>(t * out_dim + o)] = value;
        }
    }
    return out;
}

std::vector<float> host_attention(
    const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
    int64_t head_dim, int64_t len, int64_t heads, float scale) {
    std::vector<float> output(static_cast<size_t>(head_dim * len * heads));
    for (int64_t head = 0; head < heads; ++head) {
        for (int64_t qi = 0; qi < len; ++qi) {
            const float* q_row = q.data() + (head * len + qi) * head_dim;
            std::vector<float> scores(static_cast<size_t>(len));
            float max_score = -1e30f;
            for (int64_t ki = 0; ki < len; ++ki) {
                const float* k_row = k.data() + (head * len + ki) * head_dim;
                float dot = 0.0f;
                for (int64_t d = 0; d < head_dim; ++d) dot += q_row[d] * k_row[d];
                scores[static_cast<size_t>(ki)] = dot * scale;
                max_score = std::max(max_score, scores[static_cast<size_t>(ki)]);
            }
            float total = 0.0f;
            for (float& score : scores) {
                score = std::exp(score - max_score);
                total += score;
            }
            float* out_row = output.data() + (head * len + qi) * head_dim;
            for (int64_t d = 0; d < head_dim; ++d) {
                float value = 0.0f;
                for (int64_t ki = 0; ki < len; ++ki) {
                    const float* v_row = v.data() + (head * len + ki) * head_dim;
                    value += (scores[static_cast<size_t>(ki)] / total) * v_row[d];
                }
                out_row[d] = value;
            }
        }
    }
    return output;
}

bool run_mha(ggml_backend_t backend) {
    constexpr int heads = 2;
    constexpr int head_dim = 16;
    constexpr int64_t hidden = heads * head_dim;
    constexpr int64_t tokens = 6;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const std::vector<float> x_data = random_values(static_cast<size_t>(hidden * tokens), 7);
    const std::vector<float> wq = random_values(static_cast<size_t>(hidden * hidden), 17);
    const std::vector<float> wk = random_values(static_cast<size_t>(hidden * hidden), 27);
    const std::vector<float> wv = random_values(static_cast<size_t>(hidden * hidden), 37);
    const std::vector<float> wo = random_values(static_cast<size_t>(hidden * hidden), 47);
    const std::vector<float> bq = random_values(static_cast<size_t>(hidden), 57);
    const std::vector<float> bk = random_values(static_cast<size_t>(hidden), 67);
    const std::vector<float> bv = random_values(static_cast<size_t>(hidden), 77);
    const std::vector<float> bo = random_values(static_cast<size_t>(hidden), 87);

    tensor::Context context(backend);
    runtime::Executor executor(backend);

    nn::MultiHeadAttention mha(heads, head_dim);
    mha.q_proj.weight.bind(context.constant<float>("wq", {hidden, hidden}, wq));
    mha.q_proj.bias.bind(context.constant<float>("bq", {hidden}, bq));
    mha.k_proj.weight.bind(context.constant<float>("wk", {hidden, hidden}, wk));
    mha.k_proj.bias.bind(context.constant<float>("bk", {hidden}, bk));
    mha.v_proj.weight.bind(context.constant<float>("wv", {hidden, hidden}, wv));
    mha.v_proj.bias.bind(context.constant<float>("bv", {hidden}, bv));
    mha.out_proj.weight.bind(context.constant<float>("wo", {hidden, hidden}, wo));
    mha.out_proj.bias.bind(context.constant<float>("bo", {hidden}, bo));

    tensor::Tensor x = context.input<float>("x", {tokens, hidden});
    tensor::Tensor out = mha(context, x);
    runtime::Graph graph = executor.build(context, out);
    graph.set_input(x, x_data);
    graph.run();

    const std::vector<float> actual = graph.read_output<float>(out);

    const std::vector<float> q_proj = host_linear(x_data, wq, bq, tokens, hidden, hidden);
    const std::vector<float> k_proj = host_linear(x_data, wk, bk, tokens, hidden, hidden);
    const std::vector<float> v_proj = host_linear(x_data, wv, bv, tokens, hidden, hidden);
    auto split = [&](const std::vector<float>& proj) {
        std::vector<float> value(proj.size());
        for (int64_t head = 0; head < heads; ++head) {
            for (int64_t t = 0; t < tokens; ++t) {
                for (int64_t d = 0; d < head_dim; ++d) {
                    value[static_cast<size_t>((head * tokens + t) * head_dim + d)] =
                        proj[static_cast<size_t>(t * hidden + head * head_dim + d)];
                }
            }
        }
        return value;
    };
    const std::vector<float> attn = host_attention(
        split(q_proj), split(k_proj), split(v_proj), head_dim, tokens, heads, scale);
    std::vector<float> merged(static_cast<size_t>(hidden * tokens));
    for (int64_t head = 0; head < heads; ++head) {
        for (int64_t t = 0; t < tokens; ++t) {
            for (int64_t d = 0; d < head_dim; ++d) {
                merged[static_cast<size_t>(t * hidden + head * head_dim + d)] =
                    attn[static_cast<size_t>((head * tokens + t) * head_dim + d)];
            }
        }
    }
    const std::vector<float> expected = host_linear(merged, wo, bo, tokens, hidden, hidden);

    return check_error("MultiHeadAttention.forward", actual, expected, 1e-4f);
}

} // namespace

int main() {
    testing::init_ops_backends();
    testing::OpsHookGuard hook_guard;
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) {
        std::cerr << "failed to initialize CPU backend\n";
        return 1;
    }
    const bool passed = run_mha(backend);
    ggml_backend_free(backend);
    return passed ? 0 : 1;
}
