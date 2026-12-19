#include "conv_nd_internal.h"

#include <algorithm>
#include <atomic>
#include <vector>

namespace ggml_ops_ext::cpu {

namespace {

using namespace conv_nd_detail;

template <ggml_type InputType>
bool execute_forward(
    ggml_backend_t backend, ggml_tensor* node, const ops_conv_nd_node_params& params,
    const ops_conv_nd_desc& desc
) {
    const int threads = backend_thread_count(backend);
    const ggml_tensor* weight = params.weight;
    const ggml_tensor* input = params.input;
    const int dims = desc.spatial_dims;
    constexpr int64_t spatial_tile = 8;
    std::atomic<bool> decode_failed{false};

    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t oc = 0; oc < desc.output_channels; ++oc) {
            std::vector<float> decoded(static_cast<size_t>(desc.kernel_volume * desc.input_channels_per_group));
            bool decoded_ok = true;
            if (desc.weight_layout == ops_weight_layout::flattened_rows) {
                decoded_ok = decode_flattened_row(weight, oc, desc.kernel_volume * desc.input_channels_per_group, decoded.data());
            } else {
                for (int64_t kernel = 0; kernel < desc.kernel_volume; ++kernel) {
                    decoded_ok = decoded_ok && decode_weight_row(
                        weight, kernel, oc, desc.input_channels_per_group,
                        decoded.data() + kernel * desc.input_channels_per_group);
                }
            }
            if (!decoded_ok) {
                // Zero the channel so downstream never reads uninitialized memory,
                // and fail the whole op instead of silently skipping the channel.
                decode_failed.store(true, std::memory_order_relaxed);
                for (int64_t batch = 0; batch < desc.batch; ++batch) {
                    for (int64_t oz = 0; oz < desc.output_size[2]; ++oz) {
                        for (int64_t oy = 0; oy < desc.output_size[1]; ++oy) {
                            for (int64_t ox = 0; ox < desc.output_size[0]; ++ox) {
                                store_activation<InputType>(
                                    node, output_offset(node, dims, ox, oy, oz, oc, batch, desc), 0.0f);
                            }
                        }
                    }
                }
                continue;
            }
            const int64_t group = oc / desc.output_channels_per_group;
            const float bias = params.bias ? load_float(params.bias, oc * params.bias->nb[0]) : 0.0f;
            for (int64_t batch = 0; batch < desc.batch; ++batch) {
              for (int64_t oz = 0; oz < desc.output_size[2]; ++oz) {
               for (int64_t oy = 0; oy < desc.output_size[1]; ++oy) {
                for (int64_t ox_base = 0; ox_base < desc.output_size[0]; ox_base += spatial_tile) {
                 const int64_t tile_count = std::min<int64_t>(spatial_tile, desc.output_size[0] - ox_base);
                 float sums[spatial_tile];
                 std::fill_n(sums, tile_count, bias);
                for (int64_t kernel = 0; kernel < desc.kernel_volume; ++kernel) {
                    const int64_t kx = kernel % desc.kernel_size[0];
                    const int64_t krem = kernel / desc.kernel_size[0];
                    const int64_t ky = krem % desc.kernel_size[1];
                    const int64_t kz = krem / desc.kernel_size[1];
                    const int64_t iy = oy * params.encoded.stride[1] - params.encoded.padding_before[1] + ky * params.encoded.dilation[1];
                    const int64_t iz = oz * params.encoded.stride[2] - params.encoded.padding_before[2] + kz * params.encoded.dilation[2];
                    if (iy < 0 || iy >= desc.input_size[1] || iz < 0 || iz >= desc.input_size[2]) continue;
                    for (int64_t local_ic = 0; local_ic < desc.input_channels_per_group; ++local_ic) {
                        const int64_t ic = group * desc.input_channels_per_group + local_ic;
                        const int64_t weight_index = desc.weight_layout == ops_weight_layout::flattened_rows
                            ? kernel + desc.kernel_volume * local_ic
                            : kernel * desc.input_channels_per_group + local_ic;
                        const float weight_value = decoded[weight_index];
                        #pragma omp simd
                        for (int64_t lane = 0; lane < tile_count; ++lane) {
                            const int64_t ox = ox_base + lane;
                            const int64_t ix = ox * params.encoded.stride[0] - params.encoded.padding_before[0] + kx * params.encoded.dilation[0];
                            if (ix >= 0 && ix < desc.input_size[0]) {
                                sums[lane] += load_activation<InputType>(input, activation_offset(input, dims, ix, iy, iz, ic, batch, desc)) * weight_value;
                            }
                        }
                    }
                }
                 for (int64_t lane = 0; lane < tile_count; ++lane) {
                    store_activation<InputType>(
                        node, output_offset(node, dims, ox_base + lane, oy, oz, oc, batch, desc), sums[lane]);
                 }
                }
               }
              }
            }
    }
    return !decode_failed.load(std::memory_order_relaxed);
}

template <ggml_type InputType>
bool execute_transposed(
    ggml_backend_t backend, ggml_tensor* node, const ops_conv_nd_node_params& params,
    const ops_conv_nd_desc& desc
) {
    const int threads = backend_thread_count(backend);
    const int dims = desc.spatial_dims;
    constexpr int64_t spatial_tile = 8;
    std::atomic<bool> decode_failed{false};

    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t oc = 0; oc < desc.output_channels; ++oc) {
            const int64_t group = oc / desc.output_channels_per_group;
            const int64_t local_oc = oc % desc.output_channels_per_group;
            std::vector<float> decoded(static_cast<size_t>(desc.kernel_volume * desc.input_channels_per_group));
            bool decoded_ok = true;
            for (int64_t local_ic = 0; local_ic < desc.input_channels_per_group; ++local_ic) {
                const int64_t ic = group * desc.input_channels_per_group + local_ic;
                if (desc.weight_layout == ops_weight_layout::flattened_rows) {
                    std::vector<float> row(static_cast<size_t>(desc.kernel_volume * desc.output_channels_per_group));
                    decoded_ok = decoded_ok && decode_flattened_row(
                        params.weight, ic, desc.kernel_volume * desc.output_channels_per_group, row.data());
                    for (int64_t kernel = 0; kernel < desc.kernel_volume; ++kernel) {
                        decoded[kernel * desc.input_channels_per_group + local_ic] =
                            row[kernel + desc.kernel_volume * local_oc];
                    }
                } else {
                    std::vector<float> row(static_cast<size_t>(desc.output_channels_per_group));
                    for (int64_t kernel = 0; kernel < desc.kernel_volume; ++kernel) {
                        decoded_ok = decoded_ok && decode_weight_row(
                            params.weight, kernel, ic, desc.output_channels_per_group, row.data());
                        decoded[kernel * desc.input_channels_per_group + local_ic] = row[local_oc];
                    }
                }
            }
            if (!decoded_ok) {
                decode_failed.store(true, std::memory_order_relaxed);
                for (int64_t batch = 0; batch < desc.batch; ++batch) {
                    for (int64_t oz = 0; oz < desc.output_size[2]; ++oz) {
                        for (int64_t oy = 0; oy < desc.output_size[1]; ++oy) {
                            for (int64_t ox = 0; ox < desc.output_size[0]; ++ox) {
                                store_activation<InputType>(
                                    node, output_offset(node, dims, ox, oy, oz, oc, batch, desc), 0.0f);
                            }
                        }
                    }
                }
                continue;
            }
            const float bias = params.bias ? load_float(params.bias, oc * params.bias->nb[0]) : 0.0f;
            const bool phase_path = params.encoded.dilation[0] == 1 &&
                params.encoded.dilation[1] == 1 && params.encoded.dilation[2] == 1 &&
                (params.encoded.stride[0] > 1 || params.encoded.stride[1] > 1 || params.encoded.stride[2] > 1);
            for (int64_t batch = 0; batch < desc.batch; ++batch) {
              for (int64_t oz = 0; oz < desc.output_size[2]; ++oz) {
               for (int64_t oy = 0; oy < desc.output_size[1]; ++oy) {
                for (int64_t ox_base = 0; ox_base < desc.output_size[0]; ox_base += spatial_tile) {
                 const int64_t tile_count = std::min<int64_t>(spatial_tile, desc.output_size[0] - ox_base);
                 float sums[spatial_tile];
                 std::fill_n(sums, tile_count, bias);
                 if (phase_path) {
                    for (int64_t lane = 0; lane < tile_count; ++lane) {
                        const int64_t ox = ox_base + lane;
                        const int64_t kx_start = (ox + params.encoded.padding_before[0]) % params.encoded.stride[0];
                        const int64_t ky_start = (oy + params.encoded.padding_before[1]) % params.encoded.stride[1];
                        const int64_t kz_start = (oz + params.encoded.padding_before[2]) % params.encoded.stride[2];
                        for (int64_t kz = kz_start; kz < desc.kernel_size[2]; kz += params.encoded.stride[2]) {
                            const int64_t sz = oz + params.encoded.padding_before[2] - kz;
                            if (sz < 0) continue;
                            const int64_t iz = sz / params.encoded.stride[2];
                            if (iz >= desc.input_size[2]) continue;
                            for (int64_t ky = ky_start; ky < desc.kernel_size[1]; ky += params.encoded.stride[1]) {
                                const int64_t sy = oy + params.encoded.padding_before[1] - ky;
                                if (sy < 0) continue;
                                const int64_t iy = sy / params.encoded.stride[1];
                                if (iy >= desc.input_size[1]) continue;
                                for (int64_t kx = kx_start; kx < desc.kernel_size[0]; kx += params.encoded.stride[0]) {
                                    const int64_t sx = ox + params.encoded.padding_before[0] - kx;
                                    if (sx < 0) continue;
                                    const int64_t ix = sx / params.encoded.stride[0];
                                    if (ix >= desc.input_size[0]) continue;
                                    const int64_t kernel = kx + desc.kernel_size[0] * (ky + desc.kernel_size[1] * kz);
                                    const float* row = decoded.data() + kernel * desc.input_channels_per_group;
                                    for (int64_t local_ic = 0; local_ic < desc.input_channels_per_group; ++local_ic) {
                                        const int64_t ic = group * desc.input_channels_per_group + local_ic;
                                        sums[lane] += load_activation<InputType>(params.input,
                                            activation_offset(params.input, dims, ix, iy, iz, ic, batch, desc)) * row[local_ic];
                                    }
                                }
                            }
                        }
                        store_activation<InputType>(
                            node, output_offset(node, dims, ox, oy, oz, oc, batch, desc), sums[lane]);
                    }
                    continue;
                 }
                for (int64_t kernel = 0; kernel < desc.kernel_volume; ++kernel) {
                    const int64_t kx = kernel % desc.kernel_size[0];
                    const int64_t krem = kernel / desc.kernel_size[0];
                    const int64_t ky = krem % desc.kernel_size[1];
                    const int64_t kz = krem / desc.kernel_size[1];
                    const int64_t sy = oy + params.encoded.padding_before[1] - ky * params.encoded.dilation[1];
                    const int64_t sz = oz + params.encoded.padding_before[2] - kz * params.encoded.dilation[2];
                    if (sy < 0 || sz < 0 || sy % params.encoded.stride[1] || sz % params.encoded.stride[2]) continue;
                    const int64_t iy = sy / params.encoded.stride[1];
                    const int64_t iz = sz / params.encoded.stride[2];
                    if (iy >= desc.input_size[1] || iz >= desc.input_size[2]) continue;
                    const float* row = decoded.data() + kernel * desc.input_channels_per_group;
                    for (int64_t local_ic = 0; local_ic < desc.input_channels_per_group; ++local_ic) {
                        const int64_t ic = group * desc.input_channels_per_group + local_ic;
                        const float weight_value = row[local_ic];
                        #pragma omp simd
                        for (int64_t lane = 0; lane < tile_count; ++lane) {
                            const int64_t sx = ox_base + lane + params.encoded.padding_before[0] - kx * params.encoded.dilation[0];
                            if (sx < 0 || sx % params.encoded.stride[0]) continue;
                            const int64_t ix = sx / params.encoded.stride[0];
                            if (ix < desc.input_size[0]) {
                                sums[lane] += load_activation<InputType>(params.input, activation_offset(params.input, dims, ix, iy, iz, ic, batch, desc)) * weight_value;
                            }
                        }
                    }
                }
                 for (int64_t lane = 0; lane < tile_count; ++lane) {
                    store_activation<InputType>(
                        node, output_offset(node, dims, ox_base + lane, oy, oz, oc, batch, desc), sums[lane]);
                 }
                }
               }
              }
            }
    }
    return !decode_failed.load(std::memory_order_relaxed);
}

} // namespace

bool ops_cpu_op_conv_nd(ggml_backend_t backend, ggml_tensor* node) {
    ops_conv_nd_node_params params;
    if (!ops_extract_conv_nd_params(node, params)) return false;
    const int op = static_cast<int>(node->op);
    const int dims = op == GGML_OP_OPS_VIRT_CONV_2D || op == GGML_OP_OPS_VIRT_CONV_TRANSPOSE_2D ? 2 : 3;
    const bool transposed = op == GGML_OP_OPS_VIRT_CONV_TRANSPOSE_2D || op == GGML_OP_OPS_VIRT_CONV_TRANSPOSE_3D;
    ggml_tensor* srcs[] = { params.weight, params.input, params.bias };
    ops_request request = { ggml_backend_get_device(backend), op, srcs, params.bias ? 3 : 2,
                            &params.encoded, sizeof(params.encoded), node };
    ops_conv_nd_desc desc;
    if (!ops_validate_conv_nd_contract(request, dims, transposed, &desc)) return false;
    if (!transposed && execute_pointwise_f32(backend, node, params, desc)) return true;
    if (transposed && execute_pointwise_transposed_f32(backend, node, params, desc)) return true;
    if (!transposed && execute_pointwise_quantized_f32(backend, node, params, desc)) return true;
    if (transposed && execute_pointwise_transposed_quantized_f32(backend, node, params, desc)) return true;
    if (!transposed) {
        if (params.input->type == GGML_TYPE_F32 &&
            execute_forward_tiled_gemm<GGML_TYPE_F32>(backend, node, params, desc)) return true;
        if (params.input->type == GGML_TYPE_F16 &&
            execute_forward_tiled_gemm<GGML_TYPE_F16>(backend, node, params, desc)) return true;
        if (params.input->type == GGML_TYPE_BF16 &&
            execute_forward_tiled_gemm<GGML_TYPE_BF16>(backend, node, params, desc)) return true;
    }
    if (transposed) {
        if (params.input->type == GGML_TYPE_F32 &&
            execute_transposed_tiled_gemm<GGML_TYPE_F32>(backend, node, params, desc)) return true;
        if (params.input->type == GGML_TYPE_F16 &&
            execute_transposed_tiled_gemm<GGML_TYPE_F16>(backend, node, params, desc)) return true;
        if (params.input->type == GGML_TYPE_BF16 &&
            execute_transposed_tiled_gemm<GGML_TYPE_BF16>(backend, node, params, desc)) return true;
    }
    switch (params.input->type) {
        case GGML_TYPE_F32:
            return transposed ? execute_transposed<GGML_TYPE_F32>(backend, node, params, desc)
                              : execute_forward<GGML_TYPE_F32>(backend, node, params, desc);
        case GGML_TYPE_F16:
            return transposed ? execute_transposed<GGML_TYPE_F16>(backend, node, params, desc)
                              : execute_forward<GGML_TYPE_F16>(backend, node, params, desc);
        case GGML_TYPE_BF16:
            return transposed ? execute_transposed<GGML_TYPE_BF16>(backend, node, params, desc)
                              : execute_forward<GGML_TYPE_BF16>(backend, node, params, desc);
        default: return false;
    }
}

} // namespace ggml_ops_ext::cpu
