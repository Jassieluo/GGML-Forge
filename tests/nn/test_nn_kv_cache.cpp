#include "nn/nn.h"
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

std::vector<float> cache_roundtrip(const std::vector<float>& values, ggml_type type) {
    std::vector<float> result(values.size());
    if (type == GGML_TYPE_F32) {
        return values;
    }
    if (type == GGML_TYPE_F16) {
        for (size_t i = 0; i < values.size(); ++i) {
            result[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(values[i]));
        }
        return result;
    }
    constexpr size_t block = 32;
    for (size_t start = 0; start < values.size(); start += block) {
        const size_t count = std::min(block, values.size() - start);
        if (type == GGML_TYPE_Q8_0) {
            float amax = 0.0f;
            for (size_t i = 0; i < count; ++i) amax = std::max(amax, std::abs(values[start + i]));
            const float d = amax / 127.0f;
            const float d_stored = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
            for (size_t i = 0; i < count; ++i) {
                const int q = d == 0.0f ? 0 : static_cast<int>(std::lrint(values[start + i] / d));
                result[start + i] = static_cast<float>(q) * d_stored;
            }
        } else {
            float amax = 0.0f;
            float smax = 0.0f;
            for (size_t i = 0; i < count; ++i) {
                const float value = values[start + i];
                if (std::abs(value) > amax) {
                    amax = std::abs(value);
                    smax = value;
                }
            }
            const float d = smax / -8.0f;
            const float d_stored = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
            for (size_t i = 0; i < count; ++i) {
                const float scaled = d == 0.0f ? 0.0f : values[start + i] / d;
                const int q = std::max(0, std::min(15, static_cast<int>(scaled + 8.5f)));
                result[start + i] = static_cast<float>(q - 8) * d_stored;
            }
        }
    }
    return result;
}

std::vector<float> reference_attention(
    const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
    int64_t head_dim, int64_t q_len, int64_t kv_len, int64_t heads, float scale) {
    std::vector<float> output(static_cast<size_t>(head_dim * q_len * heads));
    for (int64_t head = 0; head < heads; ++head) {
        for (int64_t qi = 0; qi < q_len; ++qi) {
            const float* q_row = q.data() + (head * q_len + qi) * head_dim;
            std::vector<float> scores(static_cast<size_t>(kv_len));
            float max_score = -1e30f;
            for (int64_t ki = 0; ki < kv_len; ++ki) {
                const float* k_row = k.data() + (head * kv_len + ki) * head_dim;
                float dot = 0.0f;
                for (int64_t d = 0; d < head_dim; ++d) dot += q_row[d] * k_row[d];
                scores[ki] = dot * scale;
                max_score = std::max(max_score, scores[ki]);
            }
            float total = 0.0f;
            for (float& score : scores) {
                score = std::exp(score - max_score);
                total += score;
            }
            float* out_row = output.data() + (head * q_len + qi) * head_dim;
            for (int64_t d = 0; d < head_dim; ++d) {
                float value = 0.0f;
                for (int64_t ki = 0; ki < kv_len; ++ki) {
                    const float* v_row = v.data() + (head * kv_len + ki) * head_dim;
                    value += (scores[ki] / total) * v_row[d];
                }
                out_row[d] = value;
            }
        }
    }
    return output;
}

bool run_kv_cache(ggml_backend_t backend, ggml_type cache_type, const char* type_name,
                  float tolerance) {
    constexpr int head_dim = 32;
    constexpr int heads = 2;
    constexpr int layers = 1;
    constexpr int max_len = 16;
    constexpr int prefill_len = 5;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const std::string label = std::string("KVCache[") + type_name + "]";

    nn::KVCache cache;
    if (!cache.allocate(backend, head_dim, max_len, heads, layers, {cache_type, cache_type})) {
        std::cout << label << " allocate FAILED\n";
        return false;
    }

    const std::vector<float> q_data = random_values(static_cast<size_t>(head_dim * prefill_len * heads), 11);
    const std::vector<float> k_data = random_values(static_cast<size_t>(head_dim * prefill_len * heads), 22);
    const std::vector<float> v_data = random_values(static_cast<size_t>(head_dim * prefill_len * heads), 33);

    bool passed = true;
    {
        tensor::Context context(backend);
        runtime::Executor executor(backend);
        tensor::Tensor q = context.input<float>("q", {heads, prefill_len, head_dim});
        tensor::Tensor new_k = context.input<float>("k", {heads, prefill_len, head_dim});
        tensor::Tensor new_v = context.input<float>("v", {heads, prefill_len, head_dim});
        tensor::Tensor out = cache.prefill_attention(0, q, new_k, new_v, scale);
        runtime::Graph graph = executor.build(context, out);
        graph.set_input(q, q_data);
        graph.set_input(new_k, k_data);
        graph.set_input(new_v, v_data);
        graph.run();

        const std::vector<float> actual = graph.read_output<float>(out);
        const std::vector<float> expected = reference_attention(
            q_data, cache_roundtrip(k_data, cache_type), cache_roundtrip(v_data, cache_type),
            head_dim, prefill_len, prefill_len, heads, scale);
        passed &= check_error(label + " prefill", actual, expected, tolerance);
    }

    {
        const std::vector<float> q1 = random_values(static_cast<size_t>(head_dim * heads), 44);
        const std::vector<float> k1 = random_values(static_cast<size_t>(head_dim * heads), 55);
        const std::vector<float> v1 = random_values(static_cast<size_t>(head_dim * heads), 66);
        const int32_t position_value = prefill_len;
        const int32_t valid_value = prefill_len + 1;

        tensor::Context context(backend);
        runtime::Executor executor(backend);
        tensor::Tensor q = context.input<float>("q1", {heads, 1, head_dim});
        tensor::Tensor new_k = context.input<float>("k1", {heads, 1, head_dim});
        tensor::Tensor new_v = context.input<float>("v1", {heads, 1, head_dim});
        tensor::Tensor position = context.input<int32_t>("position", {1});
        tensor::Tensor valid_length = context.input<int32_t>("valid_length", {1});
        tensor::Tensor out = cache.decode_attention(
            0, q, new_k, new_v, position, valid_length, scale);
        runtime::Graph graph = executor.build(context, out);
        graph.set_input(q, q1);
        graph.set_input(new_k, k1);
        graph.set_input(new_v, v1);
        graph.set_input(position, &position_value, 1);
        graph.set_input(valid_length, &valid_value, 1);
        graph.run();

        const std::vector<float> actual = graph.read_output<float>(out);
        const std::vector<float> k_stored = cache_roundtrip(k_data, cache_type);
        const std::vector<float> v_stored = cache_roundtrip(v_data, cache_type);
        const std::vector<float> k1_stored = cache_roundtrip(k1, cache_type);
        const std::vector<float> v1_stored = cache_roundtrip(v1, cache_type);
        const int64_t kv_len = valid_value;
        std::vector<float> k_all(static_cast<size_t>(head_dim * kv_len * heads));
        std::vector<float> v_all(k_all.size());
        for (int64_t head = 0; head < heads; ++head) {
            for (int64_t token = 0; token < prefill_len; ++token) {
                for (int64_t d = 0; d < head_dim; ++d) {
                    k_all[(head * kv_len + token) * head_dim + d] =
                        k_stored[(head * prefill_len + token) * head_dim + d];
                    v_all[(head * kv_len + token) * head_dim + d] =
                        v_stored[(head * prefill_len + token) * head_dim + d];
                }
            }
            for (int64_t d = 0; d < head_dim; ++d) {
                k_all[(head * kv_len + prefill_len) * head_dim + d] = k1_stored[head * head_dim + d];
                v_all[(head * kv_len + prefill_len) * head_dim + d] = v1_stored[head * head_dim + d];
            }
        }
        const std::vector<float> expected = reference_attention(
            q1, k_all, v_all, head_dim, 1, kv_len, heads, scale);
        passed &= check_error(label + " decode", actual, expected, tolerance);
    }
    return passed;
}

bool run_layer_norm_residual(ggml_backend_t backend, bool with_affine) {
    constexpr int64_t width = 24;
    constexpr int64_t rows = 4;
    constexpr float eps = 1e-5f;
    const std::vector<float> x_data = random_values(static_cast<size_t>(width * rows), 77);
    const std::vector<float> res_data = random_values(static_cast<size_t>(width * rows), 88);
    const std::vector<float> gamma_data = random_values(static_cast<size_t>(width), 99);
    const std::vector<float> beta_data = random_values(static_cast<size_t>(width), 111);

    tensor::Context context(backend);
    runtime::Executor executor(backend);
    tensor::Tensor x = context.input<float>("x", {rows, width});
    tensor::Tensor residual = context.input<float>("residual", {rows, width});
    tensor::Tensor gamma = with_affine ? context.constant<float>("gamma", {width}, gamma_data) : tensor::Tensor{};
    tensor::Tensor beta = with_affine ? context.constant<float>("beta", {width}, beta_data) : tensor::Tensor{};

    nn::LayerNorm norm(gamma.raw(), beta.raw(), eps);
    tensor::Tensor out = norm.forward_residual(x, residual);
    runtime::Graph graph = executor.build(context, out);
    graph.set_input(x, x_data);
    graph.set_input(residual, res_data);
    graph.run();

    const std::vector<float> actual = graph.read_output<float>(out);

    std::vector<float> expected(x_data.size());
    for (int64_t row = 0; row < rows; ++row) {
        float mean = 0.0f;
        std::vector<float> summed(static_cast<size_t>(width));
        for (int64_t i = 0; i < width; ++i) {
            summed[static_cast<size_t>(i)] = x_data[static_cast<size_t>(row * width + i)] +
                                             res_data[static_cast<size_t>(row * width + i)];
            mean += summed[static_cast<size_t>(i)];
        }
        mean /= static_cast<float>(width);
        float variance = 0.0f;
        for (int64_t i = 0; i < width; ++i) {
            variance += (summed[static_cast<size_t>(i)] - mean) * (summed[static_cast<size_t>(i)] - mean);
        }
        variance /= static_cast<float>(width);
        const float inv_std = 1.0f / std::sqrt(variance + eps);
        for (int64_t i = 0; i < width; ++i) {
            float value = (summed[static_cast<size_t>(i)] - mean) * inv_std;
            if (with_affine) value = value * gamma_data[static_cast<size_t>(i)] + beta_data[static_cast<size_t>(i)];
            expected[static_cast<size_t>(row * width + i)] = value;
        }
    }
    return check_error(std::string("LayerNorm.forward_residual") +
                           (with_affine ? " affine" : " plain"),
                       actual, expected, 3e-5f);
}

bool run_kv_cache_multibatch(ggml_backend_t backend, ggml_type type, const std::string& label,
                             float tolerance) {
    constexpr int batch = 3;
    constexpr int heads = 2;
    constexpr int head_dim = 32;
    constexpr int prefill_len = 5;
    constexpr int max_len = 12;
    constexpr int dim = heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const std::vector<float> q0 = random_values(static_cast<size_t>(batch * heads * prefill_len * head_dim), 301);
    const std::vector<float> k0 = random_values(static_cast<size_t>(batch * heads * prefill_len * head_dim), 302);
    const std::vector<float> v0 = random_values(static_cast<size_t>(batch * heads * prefill_len * head_dim), 303);
    const std::vector<float> q1 = random_values(static_cast<size_t>(batch * heads * head_dim), 304);
    const std::vector<float> k1 = random_values(static_cast<size_t>(batch * heads * head_dim), 305);
    const std::vector<float> v1 = random_values(static_cast<size_t>(batch * heads * head_dim), 306);

    nn::KVCache cache;
    if (!cache.allocate(backend, head_dim, max_len, heads, 1, {type, type}, batch)) {
        std::cerr << label << " multibatch allocate FAILED\n";
        return false;
    }

    bool passed = true;
    const std::vector<float> k0_stored = cache_roundtrip(k0, type);
    const std::vector<float> v0_stored = cache_roundtrip(v0, type);
    const std::vector<float> k1_stored = cache_roundtrip(k1, type);
    const std::vector<float> v1_stored = cache_roundtrip(v1, type);

    // Batched 4D prefill
    {
        tensor::Context context(backend);
        runtime::Executor executor(backend);
        tensor::Tensor qt = context.input<float>("q", {batch, heads, prefill_len, head_dim});
        tensor::Tensor kt = context.input<float>("k", {batch, heads, prefill_len, head_dim});
        tensor::Tensor vt = context.input<float>("v", {batch, heads, prefill_len, head_dim});
        tensor::Tensor out = cache.prefill_attention(0, qt, kt, vt, scale);
        runtime::Graph graph = executor.build(context, out);
        graph.set_input(qt, q0);
        graph.set_input(kt, k0);
        graph.set_input(vt, v0);
        graph.run();
        const std::vector<float> actual = graph.read_output<float>(out);
        const size_t per_batch = static_cast<size_t>(heads * prefill_len * head_dim);
        std::vector<float> expected(actual.size());
        for (int b = 0; b < batch; ++b) {
            std::vector<float> qb(q0.begin() + b * per_batch, q0.begin() + (b + 1) * per_batch);
            std::vector<float> kb(k0_stored.begin() + b * per_batch, k0_stored.begin() + (b + 1) * per_batch);
            std::vector<float> vb(v0_stored.begin() + b * per_batch, v0_stored.begin() + (b + 1) * per_batch);
            const std::vector<float> eb = reference_attention(qb, kb, vb, head_dim, prefill_len, prefill_len, heads, scale);
            std::copy(eb.begin(), eb.end(), expected.begin() + b * per_batch);
        }
        passed &= check_error(label + " multibatch prefill", actual, expected, tolerance);
    }

    // Batched 4D decode with shared write pos and distinct per-batch valid_length
    {
        const std::vector<int32_t> write_pos = {prefill_len, prefill_len, prefill_len};
        const std::vector<int32_t> valid_lens = {3, 5, prefill_len + 1};
        tensor::Context context(backend);
        runtime::Executor executor(backend);
        tensor::Tensor qt = context.input<float>("q", {batch, heads, 1, head_dim});
        tensor::Tensor kt = context.input<float>("k", {batch, heads, 1, head_dim});
        tensor::Tensor vt = context.input<float>("v", {batch, heads, 1, head_dim});
        tensor::Tensor pos = context.input<int32_t>("pos", {batch});
        tensor::Tensor vl = context.input<int32_t>("vl", {batch});
        tensor::Tensor out = cache.decode_attention(0, qt, kt, vt, pos, vl, scale);
        runtime::Graph graph = executor.build(context, out);
        graph.set_input(qt, q1);
        graph.set_input(kt, k1);
        graph.set_input(vt, v1);
        graph.set_input(pos, write_pos);
        graph.set_input(vl, valid_lens);
        graph.run();
        const std::vector<float> actual = graph.read_output<float>(out);
        const size_t per_batch_pre = static_cast<size_t>(heads * prefill_len * head_dim);
        const size_t per_batch_dec = static_cast<size_t>(heads * head_dim);
        std::vector<float> expected(actual.size());
        for (int b = 0; b < batch; ++b) {
            const int kv_len = valid_lens[static_cast<size_t>(b)];
            std::vector<float> qb(q1.begin() + b * per_batch_dec, q1.begin() + (b + 1) * per_batch_dec);
            std::vector<float> kb(static_cast<size_t>(heads * kv_len * head_dim), 0.0f);
            std::vector<float> vb(static_cast<size_t>(heads * kv_len * head_dim), 0.0f);
            for (int h = 0; h < heads; ++h) {
                for (int t = 0; t < kv_len; ++t) {
                    for (int d = 0; d < head_dim; ++d) {
                        const size_t dst = static_cast<size_t>((h * kv_len + t) * head_dim + d);
                        if (t < prefill_len) {
                            const size_t src = static_cast<size_t>(b * per_batch_pre + (h * prefill_len + t) * head_dim + d);
                            kb[dst] = k0_stored[src];
                            vb[dst] = v0_stored[src];
                        } else {
                            const size_t src = static_cast<size_t>(b * per_batch_dec + h * head_dim + d);
                            kb[dst] = k1_stored[src];
                            vb[dst] = v1_stored[src];
                        }
                    }
                }
            }
            const std::vector<float> eb = reference_attention(qb, kb, vb, head_dim, 1, kv_len, heads, scale);
            std::copy(eb.begin(), eb.end(), expected.begin() + b * per_batch_dec);
        }
        passed &= check_error(label + " multibatch decode", actual, expected, tolerance);
    }

    // Smoke-check KVHeadAttention 3D [B, T, C] prefill + decode shape contract
    {
        nn::KVCache attn_cache;
        passed &= attn_cache.allocate(backend, head_dim, max_len, heads, 1, {type, type}, batch);
        nn::KVHeadAttention attn;
        attn.n_heads = heads;
        attn.head_dim = head_dim;
        attn.layer_idx = 0;
        tensor::Context wctx(backend);
        std::vector<float> eye(static_cast<size_t>(dim * dim), 0.0f);
        for (int i = 0; i < dim; ++i) eye[static_cast<size_t>(i * dim + i)] = 1.0f;
        tensor::Tensor w = wctx.constant<float>("eye", {dim, dim}, eye);
        attn.q_proj.weight.bind(w);
        attn.k_proj.weight.bind(w);
        attn.v_proj.weight.bind(w);
        attn.out_proj.weight.bind(w);
        const std::vector<float> x_pre = random_values(static_cast<size_t>(batch * prefill_len * dim), 310);
        const std::vector<float> x_dec = random_values(static_cast<size_t>(batch * 1 * dim), 311);
        tensor::Context ctx1(backend);
        runtime::Executor exec1(backend);
        tensor::Tensor xp = ctx1.input<float>("xp", {batch, prefill_len, dim});
        tensor::Tensor yp = attn.prefill(xp, attn_cache);
        runtime::Graph gp = exec1.build(ctx1, yp);
        gp.set_input(xp, x_pre);
        gp.run();
        const std::vector<float> out_p = gp.read_output<float>(yp);
        passed &= (out_p.size() == x_pre.size());
        tensor::Context ctx2(backend);
        runtime::Executor exec2(backend);
        tensor::Tensor xd = ctx2.input<float>("xd", {batch, 1, dim});
        tensor::Tensor pos = ctx2.input<int32_t>("pos", {batch});
        tensor::Tensor vl = ctx2.input<int32_t>("vl", {batch});
        tensor::Tensor yd = attn.decode(xd, attn_cache, pos, vl);
        runtime::Graph gd = exec2.build(ctx2, yd);
        gd.set_input(xd, x_dec);
        gd.set_input(pos, std::vector<int32_t>{prefill_len, prefill_len, prefill_len});
        gd.set_input(vl, std::vector<int32_t>{3, 5, prefill_len + 1});
        gd.run();
        const std::vector<float> out_d = gd.read_output<float>(yd);
        passed &= (out_d.size() == x_dec.size());
    }
    return passed;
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

    bool passed = true;
    passed &= run_kv_cache(backend, GGML_TYPE_F32, "F32", 2e-4f);
    passed &= run_kv_cache(backend, GGML_TYPE_F16, "F16", 2e-3f);
    passed &= run_kv_cache(backend, GGML_TYPE_Q8_0, "Q8_0", 2e-3f);
    passed &= run_kv_cache(backend, GGML_TYPE_Q4_0, "Q4_0", 2e-3f);
    passed &= run_kv_cache_multibatch(backend, GGML_TYPE_F32, "F32", 2e-4f);
    passed &= run_kv_cache_multibatch(backend, GGML_TYPE_F16, "F16", 2e-3f);
    passed &= run_kv_cache_multibatch(backend, GGML_TYPE_Q8_0, "Q8_0", 2e-3f);
    passed &= run_kv_cache_multibatch(backend, GGML_TYPE_Q4_0, "Q4_0", 2e-3f);
    passed &= run_layer_norm_residual(backend, true);
    passed &= run_layer_norm_residual(backend, false);

    ggml_backend_free(backend);
    std::cout << (passed ? "all nn kv-cache tests passed\n" : "nn kv-cache tests FAILED\n");
    return passed ? 0 : 1;
}
