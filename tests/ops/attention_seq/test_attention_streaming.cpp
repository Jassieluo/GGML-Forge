#include "harness/backend_fixture.h"
#include "ops/ops.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

std::vector<float> reference_attention(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& bias,
    int head_dim,
    int q_len,
    int kv_len,
    int q_heads,
    int kv_heads,
    float scale,
    int batch = 1) {
    std::vector<float> output(static_cast<size_t>(head_dim * q_len * q_heads * batch));
    std::vector<float> scores(static_cast<size_t>(kv_len));
    const int group_size = q_heads / kv_heads;
    for (int b = 0; b < batch; ++b) {
        for (int head = 0; head < q_heads; ++head) {
            const int kv_head = head / group_size;
            for (int query = 0; query < q_len; ++query) {
                float maximum = -INFINITY;
                for (int key = 0; key < kv_len; ++key) {
                    float score = bias[key + kv_len * (query + q_len * (head + q_heads * b))];
                    for (int dim = 0; dim < head_dim; ++dim) {
                        score += scale *
                                 q[dim + head_dim * (query + q_len * (head + q_heads * b))] *
                                 k[dim + head_dim * (key + kv_len * (kv_head + kv_heads * b))];
                    }
                    scores[key] = score;
                    maximum = std::max(maximum, score);
                }
                float sum = 0.0f;
                for (float& score : scores) {
                    score = std::exp(score - maximum);
                    sum += score;
                }
                for (int dim = 0; dim < head_dim; ++dim) {
                    float value = 0.0f;
                    for (int key = 0; key < kv_len; ++key) {
                        value += scores[key] / sum *
                                 v[dim + head_dim * (key + kv_len * (kv_head + kv_heads * b))];
                    }
                    output[dim + head_dim * (query + q_len * (head + q_heads * b))] = value;
                }
            }
        }
    }
    return output;
}

std::vector<uint8_t> quantize_rows(ggml_type type, const std::vector<float>& values, int rows, int row_size) {
    std::vector<uint8_t> result(ggml_row_size(type, row_size) * rows);
    const size_t written = ggml_quantize_chunk(
        type, values.data(), result.data(), 0, rows, row_size, nullptr);
    require(written == result.size(), "failed to quantize attention cache");
    return result;
}

std::vector<float> dequantize_rows(ggml_type type, const std::vector<uint8_t>& values, int rows, int row_size) {
    std::vector<float> result(static_cast<size_t>(rows * row_size));
    if (type == GGML_TYPE_F32) {
        std::memcpy(result.data(), values.data(), result.size() * sizeof(float));
        return result;
    }
    if (type == GGML_TYPE_F16) {
        const auto* source = reinterpret_cast<const ggml_fp16_t*>(values.data());
        for (size_t i = 0; i < result.size(); ++i) result[i] = ggml_fp16_to_fp32(source[i]);
        return result;
    }
    const ggml_type_traits* traits = ggml_get_type_traits(type);
    const size_t row_bytes = ggml_row_size(type, row_size);
    for (int row = 0; row < rows; ++row) {
        traits->to_float(values.data() + row * row_bytes, result.data() + row * row_size, row_size);
    }
    return result;
}

std::vector<float> cache_reference(ggml_type type, const std::vector<float>& values, int rows, int row_size) {
    if (type == GGML_TYPE_F32) return values;
    if (type == GGML_TYPE_F16) {
        std::vector<float> result(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            result[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(values[i]));
        }
        return result;
    }
    return dequantize_rows(type, quantize_rows(type, values, rows, row_size), rows, row_size);
}

void run_backend(
    ggml_backend_dev_t device,
    ggml_type key_type,
    ggml_type value_type,
    int q_len = 3,
    int kv_len = 7,
    int q_heads = 4,
    int kv_heads = 2,
    int head_dim = 32,
    bool use_bias = true,
    int batch = 1,
    bool with_attn_w = false,
    ggml_type q_type = GGML_TYPE_F32) {
    const char* device_name = ggml_backend_dev_name(device);
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    require(backend != nullptr, "failed to initialize backend");

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> q(head_dim * q_len * q_heads * batch);
    std::vector<float> k(head_dim * kv_len * kv_heads * batch);
    std::vector<float> v(head_dim * kv_len * kv_heads * batch);
    std::vector<float> bias(kv_len * q_len * q_heads * batch, 0.0f);
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(static_cast<float>(i) * 0.013f);
    for (size_t i = 0; i < k.size(); ++i) k[i] = std::cos(static_cast<float>(i) * 0.017f);
    for (size_t i = 0; i < v.size(); ++i) v[i] = std::sin(static_cast<float>(i) * 0.019f + 0.3f);
    for (int b = 0; b < batch; ++b) {
        for (int head = 0; head < q_heads; ++head) {
            for (int query = 0; query < q_len; ++query) {
                if (use_bias) {
                    bias[(kv_len - 1) + kv_len * (query + q_len * (head + q_heads * b))] = -INFINITY;
                }
            }
        }
    }
    const int q_rows = q_len * q_heads * batch;
    const int rows = kv_len * kv_heads * batch;
    const std::vector<float> reference_q = cache_reference(q_type, q, q_rows, head_dim);
    const std::vector<float> reference_k = cache_reference(key_type, k, rows, head_dim);
    const std::vector<float> reference_v = cache_reference(value_type, v, rows, head_dim);
    const std::vector<float> expected = reference_attention(
        reference_q, reference_k, reference_v, bias, head_dim, q_len, kv_len, q_heads, kv_heads, scale, batch);

    ggml_context* context = ggml_init({16 * 1024 * 1024, nullptr, true});
    require(context != nullptr, "failed to create graph context");
    ggml_tensor* q_input = q_type != GGML_TYPE_F32
        ? ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, q_len, q_heads, batch)
        : nullptr;
    ggml_tensor* q_tensor = ggml_new_tensor_4d(context, q_type, head_dim, q_len, q_heads, batch);
    ggml_tensor* k_input = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, kv_len, kv_heads, batch);
    ggml_tensor* v_input = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, kv_len, kv_heads, batch);
    ggml_tensor* k_tensor = ggml_new_tensor_4d(context, key_type, head_dim, kv_len, kv_heads, batch);
    ggml_tensor* v_tensor = ggml_new_tensor_4d(context, value_type, head_dim, kv_len, kv_heads, batch);
    ggml_tensor* bias_tensor = use_bias
        ? ggml_new_tensor_4d(context, GGML_TYPE_F32, kv_len, q_len, q_heads, batch)
        : nullptr;
    ggml_tensor* attn_w_tensor = with_attn_w
        ? ggml_new_tensor_4d(context, q_type, kv_len, q_len, q_heads, batch)
        : nullptr;
    ggml_tensor* output = ggml_ops_attention(
        context, q_tensor, k_tensor, v_tensor, bias_tensor, attn_w_tensor, scale, -1, backend);
    require(output != nullptr, "failed to build streaming attention node");

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    require(buffer != nullptr, "failed to allocate graph tensors");
    if (q_input) {
        ggml_backend_tensor_set(q_input, q.data(), 0, q.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(q_tensor, q.data(), 0, q.size() * sizeof(float));
    }
    ggml_backend_tensor_set(k_input, k.data(), 0, k.size() * sizeof(float));
    ggml_backend_tensor_set(v_input, v.data(), 0, v.size() * sizeof(float));
    if (bias_tensor) {
        ggml_backend_tensor_set(bias_tensor, bias.data(), 0, bias.size() * sizeof(float));
    }

    ggml_cgraph* graph = ggml_new_graph(context);
    if (q_input) {
        ggml_build_forward_expand(graph, ggml_cpy(context, q_input, q_tensor));
    }
    ggml_build_forward_expand(graph, ggml_cpy(context, k_input, k_tensor));
    ggml_build_forward_expand(graph, ggml_cpy(context, v_input, v_tensor));
    ggml_build_forward_expand(graph, output);
    require(ggml_ops_ext::ops_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "streaming attention execution failed");

    std::vector<float> actual(expected.size());
    if (output->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    } else {
        std::vector<ggml_fp16_t> actual_f16(expected.size());
        ggml_backend_tensor_get(output, actual_f16.data(), 0, actual_f16.size() * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(actual_f16.data(), actual.data(), static_cast<int64_t>(actual.size()));
    }
    float maximum_error = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        maximum_error = std::max(maximum_error, std::abs(actual[i] - expected[i]));
    }
    const bool fa_or_quant_path =
        q_type == GGML_TYPE_F16 || ggml_is_quantized(key_type) || ggml_is_quantized(value_type) ||
        head_dim == 64 || !use_bias;
    const float tolerance = fa_or_quant_path ? 2e-3f : 2e-4f;
    require(maximum_error < tolerance,
            std::string(device_name ? device_name : "unknown") + " Q=" + ggml_type_name(q_type) +
            " K=" + ggml_type_name(key_type) + " V=" + ggml_type_name(value_type) +
            " B=" + std::to_string(batch) + " D=" + std::to_string(head_dim) +
            " streaming attention error: " + std::to_string(maximum_error));

    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    ggml_backend_free(backend);
    std::cout << (device_name ? device_name : "unknown") << " Q=" << ggml_type_name(q_type)
              << " K=" << ggml_type_name(key_type) << " V=" << ggml_type_name(value_type)
              << " B=" << batch << " D=" << head_dim << (with_attn_w ? " +attn_w" : "")
              << " streaming attention passed\n";
}

void run_valid_length_prefill(ggml_backend_dev_t device) {
    const char* device_name = ggml_backend_dev_name(device);
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    require(backend != nullptr, "failed to initialize valid_length prefill backend");
    constexpr int head_dim = 32;
    constexpr int q_len = 12;
    constexpr int kv_len = 24;
    constexpr int active_kv = 17;
    constexpr int q_heads = 4;
    constexpr int kv_heads = 2;
    constexpr int batch = 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    ggml_context* context = ggml_init({8 * 1024 * 1024, nullptr, true});
    ggml_tensor* q = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, q_len, q_heads, batch);
    ggml_tensor* k = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, kv_len, kv_heads, batch);
    ggml_tensor* v = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, kv_len, kv_heads, batch);
    ggml_tensor* valid_length = ggml_new_tensor_1d(context, GGML_TYPE_I32, 1);
    ggml_tensor* output = ggml_ops_attention(
        context, q, k, v, nullptr, nullptr, scale, -1, backend, valid_length, nullptr);
    require(output != nullptr, "failed to build valid_length F32 prefill attention node");

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    require(buffer != nullptr, "failed to allocate valid_length prefill graph");

    std::vector<float> q_data(head_dim * q_len * q_heads * batch);
    std::vector<float> k_data(head_dim * kv_len * kv_heads * batch);
    std::vector<float> v_data(head_dim * kv_len * kv_heads * batch);
    for (size_t i = 0; i < q_data.size(); ++i) q_data[i] = std::sin(static_cast<float>(i) * 0.023f);
    for (size_t i = 0; i < k_data.size(); ++i) k_data[i] = std::cos(static_cast<float>(i) * 0.019f);
    for (size_t i = 0; i < v_data.size(); ++i) v_data[i] = std::sin(static_cast<float>(i) * 0.017f + 0.1f);
    const int32_t length = active_kv;
    ggml_backend_tensor_set(q, q_data.data(), 0, q_data.size() * sizeof(float));
    ggml_backend_tensor_set(k, k_data.data(), 0, k_data.size() * sizeof(float));
    ggml_backend_tensor_set(v, v_data.data(), 0, v_data.size() * sizeof(float));
    ggml_backend_tensor_set(valid_length, &length, 0, sizeof(length));

    ggml_cgraph* graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, output);
    require(ggml_ops_ext::ops_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "valid_length F32 prefill attention execution failed");

    std::vector<float> bias(kv_len * q_len * q_heads * batch, 0.0f);
    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < q_heads; ++h) {
            for (int iq = 0; iq < q_len; ++iq) {
                for (int ik = active_kv; ik < kv_len; ++ik) {
                    bias[ik + kv_len * (iq + q_len * (h + q_heads * b))] = -INFINITY;
                }
            }
        }
    }
    const std::vector<float> expected = reference_attention(
        q_data, k_data, v_data, bias, head_dim, q_len, kv_len, q_heads, kv_heads, scale, batch);
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    float maximum_error = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        maximum_error = std::max(maximum_error, std::abs(actual[i] - expected[i]));
    }
    require(maximum_error < 2e-4f,
            std::string(device_name ? device_name : "unknown") +
            " valid_length F32 prefill attention error: " + std::to_string(maximum_error));

    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    ggml_backend_free(backend);
    std::cout << (device_name ? device_name : "unknown")
              << " valid_length F32 prefill (q_len=12, B=2) passed\n";
}

void run_kv_cache_backend(ggml_backend_dev_t device, ggml_type key_type, ggml_type value_type) {
    const char* device_name = ggml_backend_dev_name(device);
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    require(backend != nullptr, "failed to initialize KV cache backend");
    constexpr int head_dim = 32;
    constexpr int capacity = 8;
    constexpr int heads = 2;
    constexpr int steps = 3;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    ggml_context* context = ggml_init({4 * 1024 * 1024, nullptr, true});
    require(context != nullptr, "failed to create KV cache context");
    ggml_tensor* q = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, 1, heads, 1);
    ggml_tensor* new_k = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, 1, heads, 1);
    ggml_tensor* new_v = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, 1, heads, 1);
    ggml_tensor* cache_k = ggml_new_tensor_4d(context, key_type, head_dim, capacity, heads, 1);
    ggml_tensor* cache_v = ggml_new_tensor_4d(context, value_type, head_dim, capacity, heads, 1);
    ggml_tensor* position = ggml_new_tensor_1d(context, GGML_TYPE_I32, 1);
    ggml_tensor* valid_length = ggml_new_tensor_1d(context, GGML_TYPE_I32, 1);
    ggml_tensor* update = ggml_ops_kv_cache_update(
        context, cache_k, cache_v, new_k, new_v, position, backend);
    require(update != nullptr, "failed to build KV cache update node");
    ggml_tensor* output = ggml_ops_attention(
        context, q, cache_k, cache_v, nullptr, nullptr, scale, -1, backend,
        valid_length, update);
    require(output != nullptr, "failed to build runtime-length attention node");
    ggml_cgraph* graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    require(buffer != nullptr, "failed to allocate KV cache graph");

    std::vector<float> q_data(head_dim * heads);
    std::vector<float> k_data(head_dim * heads);
    std::vector<float> v_data(head_dim * heads);
    for (int step = 0; step < steps; ++step) {
        for (size_t i = 0; i < q_data.size(); ++i) {
            q_data[i] = std::sin(0.07f * static_cast<float>(i + step * 13));
            k_data[i] = std::cos(0.05f * static_cast<float>(i + step * 17));
            v_data[i] = std::sin(0.03f * static_cast<float>(i + step * 19) + 0.2f);
        }
        const int32_t pos = step;
        const int32_t length = step + 1;
        ggml_backend_tensor_set(q, q_data.data(), 0, q_data.size() * sizeof(float));
        ggml_backend_tensor_set(new_k, k_data.data(), 0, k_data.size() * sizeof(float));
        ggml_backend_tensor_set(new_v, v_data.data(), 0, v_data.size() * sizeof(float));
        ggml_backend_tensor_set(position, &pos, 0, sizeof(pos));
        ggml_backend_tensor_set(valid_length, &length, 0, sizeof(length));
        require(ggml_ops_ext::ops_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
                "KV cache graph execution failed");
    }

    const int cache_rows = capacity * heads;
    std::vector<uint8_t> raw_k(ggml_row_size(key_type, head_dim) * cache_rows);
    std::vector<uint8_t> raw_v(ggml_row_size(value_type, head_dim) * cache_rows);
    ggml_backend_tensor_get(cache_k, raw_k.data(), 0, raw_k.size());
    ggml_backend_tensor_get(cache_v, raw_v.data(), 0, raw_v.size());
    const std::vector<float> full_k = dequantize_rows(key_type, raw_k, cache_rows, head_dim);
    const std::vector<float> full_v = dequantize_rows(value_type, raw_v, cache_rows, head_dim);
    std::vector<float> active_k(head_dim * steps * heads);
    std::vector<float> active_v(head_dim * steps * heads);
    for (int head = 0; head < heads; ++head) {
        for (int token = 0; token < steps; ++token) {
            const size_t source = static_cast<size_t>((head * capacity + token) * head_dim);
            const size_t target = static_cast<size_t>((head * steps + token) * head_dim);
            std::copy_n(full_k.begin() + source, head_dim, active_k.begin() + target);
            std::copy_n(full_v.begin() + source, head_dim, active_v.begin() + target);
        }
    }
    const std::vector<float> expected = reference_attention(
        q_data, active_k, active_v, std::vector<float>(steps * heads, 0.0f),
        head_dim, 1, steps, heads, heads, scale);
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    float maximum_error = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        maximum_error = std::max(maximum_error, std::abs(actual[i] - expected[i]));
    }
    require(maximum_error < 3e-4f,
            std::string(device_name ? device_name : "unknown") + " KV cache K=" +
            ggml_type_name(key_type) + " V=" + ggml_type_name(value_type) +
            " error: " + std::to_string(maximum_error));

    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    ggml_backend_free(backend);
    std::cout << (device_name ? device_name : "unknown") << " KV cache K="
              << ggml_type_name(key_type) << " V=" << ggml_type_name(value_type) << " passed\n";
}

void run_external_prefill_update(ggml_backend_dev_t device, ggml_type cache_type) {
    const char* device_name = ggml_backend_dev_name(device);
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    constexpr int head_dim = 32, length = 65, capacity = 128, heads = 4;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    ggml_context* cache_context = ggml_init({1024 * 1024, nullptr, true});
    ggml_tensor* cache_k_base = ggml_new_tensor_4d(
        cache_context, cache_type, head_dim, capacity, heads, 1);
    ggml_tensor* cache_v_base = ggml_new_tensor_4d(
        cache_context, cache_type, head_dim, capacity, heads, 1);
    ggml_backend_buffer_t cache_buffer = ggml_backend_alloc_ctx_tensors(cache_context, backend);

    ggml_context* context = ggml_init({8 * 1024 * 1024, nullptr, true});
    ggml_tensor* q = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, length, heads, 1);
    ggml_tensor* new_k = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, length, heads, 1);
    ggml_tensor* new_v = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, length, heads, 1);
    ggml_tensor* position = ggml_new_tensor_1d(context, GGML_TYPE_I32, 1);
    ggml_tensor* full_k = ggml_view_3d(context, cache_k_base, head_dim, capacity, heads,
                                       cache_k_base->nb[1], cache_k_base->nb[2], 0);
    ggml_tensor* full_v = ggml_view_3d(context, cache_v_base, head_dim, capacity, heads,
                                       cache_v_base->nb[1], cache_v_base->nb[2], 0);
    ggml_tensor* active_k = ggml_view_3d(context, cache_k_base, head_dim, length, heads,
                                         cache_k_base->nb[1], cache_k_base->nb[2], 0);
    ggml_tensor* active_v = ggml_view_3d(context, cache_v_base, head_dim, length, heads,
                                         cache_v_base->nb[1], cache_v_base->nb[2], 0);
    ggml_tensor* update = ggml_ops_kv_cache_update(
        context, full_k, full_v, new_k, new_v, position, backend);
    ggml_tensor* output = ggml_ops_attention(
        context, q, active_k, active_v, nullptr, nullptr, scale, -1, backend, nullptr, update);
    ggml_cgraph* graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t graph_buffer = ggml_backend_alloc_ctx_tensors(context, backend);

    std::vector<float> q_data(head_dim * length * heads);
    std::vector<float> k_data(q_data.size()), v_data(q_data.size());
    for (size_t i = 0; i < q_data.size(); ++i) {
        q_data[i] = std::sin(static_cast<float>(i) * 0.013f);
        k_data[i] = std::cos(static_cast<float>(i) * 0.017f);
        v_data[i] = std::sin(static_cast<float>(i) * 0.019f + 0.3f);
    }
    const int32_t start = 0;
    ggml_backend_tensor_set(q, q_data.data(), 0, q_data.size() * sizeof(float));
    ggml_backend_tensor_set(new_k, k_data.data(), 0, k_data.size() * sizeof(float));
    ggml_backend_tensor_set(new_v, v_data.data(), 0, v_data.size() * sizeof(float));
    ggml_backend_tensor_set(position, &start, 0, sizeof(start));
    ggml_ops_ext::ops_backend_graph_compute(backend, graph);

    const auto stored_k = cache_reference(cache_type, k_data, length * heads, head_dim);
    const auto stored_v = cache_reference(cache_type, v_data, length * heads, head_dim);
    std::vector<uint8_t> raw_cache(ggml_nbytes(cache_k_base));
    ggml_backend_tensor_get(cache_k_base, raw_cache.data(), 0, raw_cache.size());
    const auto full_cache = dequantize_rows(cache_type, raw_cache, capacity * heads, head_dim);
    float cache_error = 0.0f;
    for (int head = 0; head < heads; ++head) {
        for (int token = 0; token < length; ++token) {
            for (int dim = 0; dim < head_dim; ++dim) {
                const size_t actual_index = static_cast<size_t>((head * capacity + token) * head_dim + dim);
                const size_t expected_index = static_cast<size_t>((head * length + token) * head_dim + dim);
                cache_error = std::max(cache_error,
                    std::abs(full_cache[actual_index] - stored_k[expected_index]));
            }
        }
    }
    const auto expected = reference_attention(
        q_data, stored_k, stored_v, std::vector<float>(length * length * heads, 0.0f),
        head_dim, length, length, heads, heads, scale);
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    float maximum_error = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i)
        maximum_error = std::max(maximum_error, std::abs(actual[i] - expected[i]));
    std::cout << device_name << " external prefill cache=" << ggml_type_name(cache_type)
              << " attention_error=" << maximum_error
              << " cache_error=" << cache_error << '\n';
    require(maximum_error < 3e-4f && cache_error < 3e-4f,
            std::string(device_name) + " external prefill cache update failed");

    ggml_backend_buffer_free(graph_buffer);
    ggml_free(context);
    ggml_backend_buffer_free(cache_buffer);
    ggml_free(cache_context);
    ggml_backend_free(backend);
}

void run_multibatch_broadcast_and_valid_length(ggml_backend_dev_t device,
                                               ggml_type kv_type) {
    const char* device_name = ggml_backend_dev_name(device);
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    require(backend != nullptr, "failed to initialize multi-batch attention backend");
    constexpr int head_dim = 32;
    constexpr int q_len = 2;
    constexpr int kv_len = 16;
    constexpr int q_heads = 4;
    constexpr int kv_heads = 2;
    constexpr int batch = 3;
    const std::vector<int32_t> valid_lengths = {4, 7, 11};
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> q_data(static_cast<size_t>(head_dim * q_len * q_heads * batch));
    std::vector<float> k_data(static_cast<size_t>(head_dim * kv_len * kv_heads * batch));
    std::vector<float> v_data(static_cast<size_t>(head_dim * kv_len * kv_heads * batch));
    for (size_t i = 0; i < q_data.size(); ++i) q_data[i] = 0.7f * std::sin(static_cast<float>(i) * 0.031f);
    for (size_t i = 0; i < k_data.size(); ++i) k_data[i] = 0.7f * std::cos(static_cast<float>(i) * 0.029f);
    for (size_t i = 0; i < v_data.size(); ++i) v_data[i] = 0.7f * std::sin(static_cast<float>(i) * 0.019f + 0.2f);

    const std::vector<float> ref_k = cache_reference(kv_type, k_data, kv_len * kv_heads * batch, head_dim);
    const std::vector<float> ref_v = cache_reference(kv_type, v_data, kv_len * kv_heads * batch, head_dim);

    // 1) Shared bias [kv_len, q_len, 1, 1] + per-batch valid_length [batch]
    // 2) Per-head shared-batch bias [kv_len, q_len, q_heads, 1] + per-batch valid_length [batch]
    for (int bias_mode = 0; bias_mode < 2; ++bias_mode) {
        const int bias_heads = bias_mode == 0 ? 1 : q_heads;
        std::vector<float> bias_small(static_cast<size_t>(kv_len * q_len * bias_heads));
        for (size_t i = 0; i < bias_small.size(); ++i) {
            bias_small[i] = 0.1f * std::sin(static_cast<float>(i) * 0.17f);
        }
        std::vector<float> bias_full(static_cast<size_t>(kv_len * q_len * q_heads * batch));
        for (int b = 0; b < batch; ++b) {
            for (int h = 0; h < q_heads; ++h) {
                const int bh = bias_heads == 1 ? 0 : h;
                for (int iq = 0; iq < q_len; ++iq) {
                    for (int ik = 0; ik < kv_len; ++ik) {
                        const float bval = bias_small[static_cast<size_t>((bh * q_len + iq) * kv_len + ik)];
                        bias_full[static_cast<size_t>(((b * q_heads + h) * q_len + iq) * kv_len + ik)] =
                            ik < valid_lengths[b] ? bval : -std::numeric_limits<float>::infinity();
                    }
                }
            }
        }
        const std::vector<float> expected = reference_attention(
            q_data, ref_k, ref_v, bias_full, head_dim, q_len, kv_len, q_heads, kv_heads, scale, batch);

        ggml_context* context = ggml_init({8 * 1024 * 1024, nullptr, true});
        ggml_tensor* q = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, q_len, q_heads, batch);
        ggml_tensor* k_in = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, kv_len, kv_heads, batch);
        ggml_tensor* v_in = ggml_new_tensor_4d(context, GGML_TYPE_F32, head_dim, kv_len, kv_heads, batch);
        ggml_tensor* k = ggml_new_tensor_4d(context, kv_type, head_dim, kv_len, kv_heads, batch);
        ggml_tensor* v = ggml_new_tensor_4d(context, kv_type, head_dim, kv_len, kv_heads, batch);
        ggml_tensor* bias = ggml_new_tensor_4d(context, GGML_TYPE_F32, kv_len, q_len, bias_heads, 1);
        ggml_tensor* vl = ggml_new_tensor_1d(context, GGML_TYPE_I32, batch);
        ggml_tensor* output = ggml_ops_attention(
            context, q, k, v, bias, nullptr, scale, -1, backend, vl, nullptr);
        require(output != nullptr, "failed to build multi-batch broadcast+valid_length attention node");
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
        require(buffer != nullptr, "failed to allocate multi-batch attention graph");
        ggml_backend_tensor_set(q, q_data.data(), 0, q_data.size() * sizeof(float));
        ggml_backend_tensor_set(k_in, k_data.data(), 0, k_data.size() * sizeof(float));
        ggml_backend_tensor_set(v_in, v_data.data(), 0, v_data.size() * sizeof(float));
        ggml_backend_tensor_set(bias, bias_small.data(), 0, bias_small.size() * sizeof(float));
        ggml_backend_tensor_set(vl, valid_lengths.data(), 0, valid_lengths.size() * sizeof(int32_t));
        ggml_cgraph* graph = ggml_new_graph(context);
        ggml_build_forward_expand(graph, ggml_cpy(context, k_in, k));
        ggml_build_forward_expand(graph, ggml_cpy(context, v_in, v));
        ggml_build_forward_expand(graph, output);
        require(ggml_ops_ext::ops_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
                "multi-batch broadcast+valid_length attention failed");
        std::vector<float> actual(expected.size());
        ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
        float max_err = 0.0f;
        for (size_t i = 0; i < actual.size(); ++i) {
            max_err = std::max(max_err, std::abs(actual[i] - expected[i]));
        }
        const float tolerance = ggml_is_quantized(kv_type) ? 2e-3f : 2e-4f;
        require(max_err < tolerance,
                std::string(device_name ? device_name : "unknown") +
                " multibatch bias_mode=" + std::to_string(bias_mode) +
                " kv=" + ggml_type_name(kv_type) + " error=" + std::to_string(max_err));
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
    }
    std::cout << (device_name ? device_name : "unknown")
              << " multibatch broadcast+valid_length kv=" << ggml_type_name(kv_type)
              << " passed\n";
    ggml_backend_free(backend);
}

} // namespace

int main() {
    std::cout.setf(std::ios::unitbuf);
    testing::init_ops_backends();
    testing::OpsHookGuard hook_guard;
    try {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t device = ggml_backend_dev_get(i);
            const std::string name = ggml_backend_dev_name(device) ? ggml_backend_dev_name(device) : "";
            if (name.find("BLAS") != std::string::npos) continue;
            const std::pair<ggml_type, ggml_type> cache_types[] = {
                {GGML_TYPE_F32, GGML_TYPE_F32},
                {GGML_TYPE_F16, GGML_TYPE_F16},
                {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
                {GGML_TYPE_Q4_0, GGML_TYPE_Q4_0},
                {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0},
            };
            for (const auto& [key_type, value_type] : cache_types) {
                run_backend(device, key_type, value_type);
                run_kv_cache_backend(device, key_type, value_type);
            }
            // Exercises the tiled quantized prefill path rather than decode-only dispatch.
            run_backend(device, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 17, 65);
            // Exercises the allocation-free strided MHA path used by DiT/ViT blocks.
            run_backend(device, GGML_TYPE_F32, GGML_TYPE_F32, 17, 65, 4, 4);
            // Exercises the explicit ggml FlashAttention route when supported (unmasked & masked, F32 & F16, B=2 GQA).
            run_backend(device, GGML_TYPE_F32, GGML_TYPE_F32, 17, 65, 4, 4, 64, false);
            run_backend(device, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 17, 65, 4, 2, 64, false);
            run_backend(device, GGML_TYPE_F32, GGML_TYPE_F32, 17, 65, 4, 2, 64, true, 2, false, GGML_TYPE_F32);
            run_backend(device, GGML_TYPE_F16, GGML_TYPE_F16, 17, 65, 4, 2, 64, true, 2, false, GGML_TYPE_F16);
            // Exercises CUDA/SYCL GQA B=2 strided-batched GEMM with and without attn_w.
            run_backend(device, GGML_TYPE_F32, GGML_TYPE_F32, 17, 65, 4, 2, 32, true, 2, false, GGML_TYPE_F32);
            run_backend(device, GGML_TYPE_F32, GGML_TYPE_F32, 17, 65, 4, 2, 32, true, 2, true, GGML_TYPE_F32);
            run_valid_length_prefill(device);
            run_external_prefill_update(device, GGML_TYPE_F16);
            run_external_prefill_update(device, GGML_TYPE_Q8_0);
            run_external_prefill_update(device, GGML_TYPE_Q4_0);
            run_multibatch_broadcast_and_valid_length(device, GGML_TYPE_F32);
            run_multibatch_broadcast_and_valid_length(device, GGML_TYPE_F16);
            run_multibatch_broadcast_and_valid_length(device, GGML_TYPE_Q8_0);
            run_multibatch_broadcast_and_valid_length(device, GGML_TYPE_Q4_0);
        }
    } catch (const std::exception& error) {
        // Rethrowing would hit std::terminate (0xC0000409 on MSVC) and swallow
        // the message; report and fail explicitly instead.
        std::cerr << "FAILED: " << error.what() << std::endl;
        return 1;
    } catch (...) {
        std::cerr << "FAILED: unknown exception" << std::endl;
        return 1;
    }
    return 0;
}
