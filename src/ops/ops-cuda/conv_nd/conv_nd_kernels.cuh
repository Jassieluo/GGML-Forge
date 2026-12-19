#pragma once

#include "conv_nd_common.cuh"

#include <mma.h>

namespace ggml_ops_ext::cuda {

template <int QuantType, typename WeightT, typename ValueT, bool Transposed>
__global__ void conv_nd_kernel(
    const void* weight, const ValueT* input, const void* bias, int bias_type, ValueT* output,
    ops_conv_nd_encoded_params params, ops_conv_nd_desc desc,
    size_t weight_nb0, size_t weight_nb1, size_t weight_nb2,
    size_t input_nb0, size_t input_nb1, size_t input_nb2, size_t input_nb3,
    size_t output_nb0, size_t output_nb1, size_t output_nb2, size_t output_nb3
) {
    __shared__ float weight_tile[256];
    const int64_t output_volume = desc.output_size[0] * desc.output_size[1] * desc.output_size[2];
    const int64_t spatial = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t oc = blockIdx.y;
    const int64_t batch = blockIdx.z;
    const bool active = spatial < output_volume;
    const int64_t ox = spatial % desc.output_size[0];
    const int64_t rem = spatial / desc.output_size[0];
    const int64_t oy = rem % desc.output_size[1];
    const int64_t oz = rem / desc.output_size[1];
    const int64_t group = oc / desc.output_channels_per_group;
    const int64_t local_oc = oc % desc.output_channels_per_group;
    float sum = 0.0f;
    if (bias) {
        sum = bias_type == 0 ? static_cast<const float*>(bias)[oc]
            : bias_type == 1 ? __half2float(static_cast<const half*>(bias)[oc])
                             : __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[oc]);
    }
    if constexpr (Transposed) {
        const bool phase_path = params.dilation[0] == 1 && params.dilation[1] == 1 &&
            params.dilation[2] == 1 &&
            (params.stride[0] > 1 || params.stride[1] > 1 || params.stride[2] > 1);
        if (phase_path) {
            if (active) {
                const int64_t kx_start = (ox + params.padding_before[0]) % params.stride[0];
                const int64_t ky_start = (oy + params.padding_before[1]) % params.stride[1];
                const int64_t kz_start = (oz + params.padding_before[2]) % params.stride[2];
                for (int64_t kz = kz_start; kz < desc.kernel_size[2]; kz += params.stride[2]) {
                    const int64_t sz = oz + params.padding_before[2] - kz;
                    if (sz < 0) continue;
                    const int64_t iz = sz / params.stride[2];
                    if (iz >= desc.input_size[2]) continue;
                    for (int64_t ky = ky_start; ky < desc.kernel_size[1]; ky += params.stride[1]) {
                        const int64_t sy = oy + params.padding_before[1] - ky;
                        if (sy < 0) continue;
                        const int64_t iy = sy / params.stride[1];
                        if (iy >= desc.input_size[1]) continue;
                        for (int64_t kx = kx_start; kx < desc.kernel_size[0]; kx += params.stride[0]) {
                            const int64_t sx = ox + params.padding_before[0] - kx;
                            if (sx < 0) continue;
                            const int64_t ix = sx / params.stride[0];
                            if (ix >= desc.input_size[0]) continue;
                            const int64_t kernel = kx + desc.kernel_size[0] * (ky + desc.kernel_size[1] * kz);
                            const int64_t input_flat = ix + desc.input_size[0] * (iy + desc.input_size[1] * iz);
                            for (int64_t local_ic = 0; local_ic < desc.input_channels_per_group; ++local_ic) {
                                const int64_t ic = group * desc.input_channels_per_group + local_ic;
                                const int64_t row_elements = desc.weight_layout == ops_weight_layout::flattened_rows
                                    ? desc.output_channels_per_group * desc.kernel_volume
                                    : desc.output_channels_per_group;
                                const char* input_address = desc.spatial_dims == 2
                                    ? reinterpret_cast<const char*>(input) + batch * input_nb3 + ic * input_nb2 + iy * input_nb1 + ix * input_nb0
                                    : reinterpret_cast<const char*>(input) + batch * input_nb2 + ic * input_nb1 + input_flat * input_nb0;
                                sum += conv_nd_to_float(*reinterpret_cast<const ValueT*>(input_address)) *
                                    conv_nd_weight<QuantType, WeightT>(weight, kernel, ic, local_oc, row_elements,
                                        desc.kernel_volume, desc.weight_layout, weight_nb0, weight_nb1, weight_nb2);
                            }
                        }
                    }
                }
                const int64_t output_flat = ox + desc.output_size[0] * (oy + desc.output_size[1] * oz);
                char* output_address = desc.spatial_dims == 2
                    ? reinterpret_cast<char*>(output) + batch * output_nb3 + oc * output_nb2 + oy * output_nb1 + ox * output_nb0
                    : reinterpret_cast<char*>(output) + batch * output_nb2 + oc * output_nb1 + output_flat * output_nb0;
                *reinterpret_cast<ValueT*>(output_address) = conv_nd_from_float<ValueT>(sum);
            }
            return;
        }
    }
    for (int64_t kernel = 0; kernel < desc.kernel_volume; ++kernel) {
        const int64_t kx = kernel % desc.kernel_size[0];
        const int64_t krem = kernel / desc.kernel_size[0];
        const int64_t ky = krem % desc.kernel_size[1];
        const int64_t kz = krem / desc.kernel_size[1];
        int64_t ix = -1, iy = -1, iz = -1;
        bool input_valid = active;
        if constexpr (!Transposed) {
            ix = ox * params.stride[0] - params.padding_before[0] + kx * params.dilation[0];
            iy = oy * params.stride[1] - params.padding_before[1] + ky * params.dilation[1];
            iz = oz * params.stride[2] - params.padding_before[2] + kz * params.dilation[2];
        } else {
            const int64_t sx = ox + params.padding_before[0] - kx * params.dilation[0];
            const int64_t sy = oy + params.padding_before[1] - ky * params.dilation[1];
            const int64_t sz = oz + params.padding_before[2] - kz * params.dilation[2];
            input_valid = input_valid && sx >= 0 && sy >= 0 && sz >= 0 &&
                sx % params.stride[0] == 0 && sy % params.stride[1] == 0 && sz % params.stride[2] == 0;
            if (input_valid) {
                ix = sx / params.stride[0];
                iy = sy / params.stride[1];
                iz = sz / params.stride[2];
            }
        }
        input_valid = input_valid && ix >= 0 && ix < desc.input_size[0] &&
            iy >= 0 && iy < desc.input_size[1] && iz >= 0 && iz < desc.input_size[2];
        if (desc.input_channels_per_group <= 4) {
            if (input_valid) {
                const int64_t input_flat = ix + desc.input_size[0] * (iy + desc.input_size[1] * iz);
                for (int64_t local_ic = 0; local_ic < desc.input_channels_per_group; ++local_ic) {
                    const int64_t ic = group * desc.input_channels_per_group + local_ic;
                    const int64_t outer = Transposed ? ic : oc;
                    const int64_t inner = Transposed ? local_oc : local_ic;
                    const int64_t row_channels = Transposed ? desc.output_channels_per_group : desc.input_channels_per_group;
                    const int64_t row_elements = desc.weight_layout == ops_weight_layout::flattened_rows
                        ? row_channels * desc.kernel_volume : row_channels;
                    const char* input_address = desc.spatial_dims == 2
                        ? reinterpret_cast<const char*>(input) + batch * input_nb3 + ic * input_nb2 + iy * input_nb1 + ix * input_nb0
                        : reinterpret_cast<const char*>(input) + batch * input_nb2 + ic * input_nb1 + input_flat * input_nb0;
                    sum += conv_nd_to_float(*reinterpret_cast<const ValueT*>(input_address)) *
                        conv_nd_weight<QuantType, WeightT>(weight, kernel, outer, inner, row_elements,
                            desc.kernel_volume, desc.weight_layout, weight_nb0, weight_nb1, weight_nb2);
                }
            }
            continue;
        }
        for (int64_t channel_base = 0; channel_base < desc.input_channels_per_group; channel_base += blockDim.x) {
            const int64_t loaded_ic = channel_base + threadIdx.x;
            if (loaded_ic < desc.input_channels_per_group) {
                const int64_t loaded_channel = group * desc.input_channels_per_group + loaded_ic;
                const int64_t outer = Transposed ? loaded_channel : oc;
                const int64_t inner = Transposed ? local_oc : loaded_ic;
                const int64_t row_channels = Transposed ? desc.output_channels_per_group : desc.input_channels_per_group;
                const int64_t row_elements = desc.weight_layout == ops_weight_layout::flattened_rows
                    ? row_channels * desc.kernel_volume : row_channels;
                weight_tile[threadIdx.x] = conv_nd_weight<QuantType, WeightT>(
                    weight, kernel, outer, inner, row_elements, desc.kernel_volume,
                    desc.weight_layout, weight_nb0, weight_nb1, weight_nb2);
            }
            __syncthreads();
            if (input_valid) {
                const int64_t remaining = desc.input_channels_per_group - channel_base;
                const int64_t tile_count = remaining < blockDim.x ? remaining : blockDim.x;
                const int64_t input_flat = ix + desc.input_size[0] * (iy + desc.input_size[1] * iz);
                for (int64_t tile_ic = 0; tile_ic < tile_count; ++tile_ic) {
                    const int64_t ic = group * desc.input_channels_per_group + channel_base + tile_ic;
                    const char* input_address = desc.spatial_dims == 2
                        ? reinterpret_cast<const char*>(input) + batch * input_nb3 + ic * input_nb2 + iy * input_nb1 + ix * input_nb0
                        : reinterpret_cast<const char*>(input) + batch * input_nb2 + ic * input_nb1 + input_flat * input_nb0;
                    sum += conv_nd_to_float(*reinterpret_cast<const ValueT*>(input_address)) * weight_tile[tile_ic];
                }
            }
            __syncthreads();
        }
    }
    if (!active) return;
    const int64_t output_flat = ox + desc.output_size[0] * (oy + desc.output_size[1] * oz);
    char* output_address = desc.spatial_dims == 2
        ? reinterpret_cast<char*>(output) + batch * output_nb3 + oc * output_nb2 + oy * output_nb1 + ox * output_nb0
        : reinterpret_cast<char*>(output) + batch * output_nb2 + oc * output_nb1 + output_flat * output_nb0;
    *reinterpret_cast<ValueT*>(output_address) = conv_nd_from_float<ValueT>(sum);
}

template <int QuantType, typename WeightT, typename ValueT>
__global__ void conv_nd_implicit_gemm_kernel(
    const void* weight, const ValueT* input, const void* bias, int bias_type, ValueT* output,
    ops_conv_nd_encoded_params params, ops_conv_nd_desc desc,
    size_t weight_nb0, size_t weight_nb1, size_t weight_nb2,
    size_t input_nb0, size_t input_nb1, size_t input_nb2, size_t input_nb3,
    size_t output_nb0, size_t output_nb1, size_t output_nb2, size_t output_nb3
) {
    constexpr int tile = 16;
    __shared__ float input_tile[tile][tile + 1];
    __shared__ float weight_tile[tile][tile + 1];
    const int lane = threadIdx.x;
    const int spatial_lane = lane & (tile - 1);
    const int output_channel_lane = lane / tile;
    const int64_t output_volume = desc.output_size[0] * desc.output_size[1] * desc.output_size[2];
    const int64_t spatial = static_cast<int64_t>(blockIdx.x) * tile + spatial_lane;
    const int64_t channel_tiles = (desc.output_channels_per_group + tile - 1) / tile;
    const int64_t group = blockIdx.y / channel_tiles;
    const int64_t local_oc = (blockIdx.y % channel_tiles) * tile + output_channel_lane;
    const int64_t oc = group * desc.output_channels_per_group + local_oc;
    const int64_t batch = blockIdx.z;
    const bool spatial_active = spatial < output_volume;
    const bool channel_active = local_oc < desc.output_channels_per_group;
    const int64_t ox = spatial % desc.output_size[0];
    const int64_t rem = spatial / desc.output_size[0];
    const int64_t oy = rem % desc.output_size[1];
    const int64_t oz = rem / desc.output_size[1];
    float sum = 0.0f;
    if (spatial_active && channel_active && bias) {
        sum = bias_type == 0 ? static_cast<const float*>(bias)[oc]
            : bias_type == 1 ? __half2float(static_cast<const half*>(bias)[oc])
                             : __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[oc]);
    }
    const int64_t reduction = desc.kernel_volume * desc.input_channels_per_group;
    const int64_t row_elements = desc.weight_layout == ops_weight_layout::flattened_rows
        ? reduction : desc.input_channels_per_group;
    const bool pointwise = desc.kernel_volume == 1 && params.stride[0] == 1 &&
        params.stride[1] == 1 && params.stride[2] == 1 &&
        params.padding_before[0] == 0 && params.padding_before[1] == 0 && params.padding_before[2] == 0;
    const bool common_3x3 = desc.kernel_size[0] == 3 && desc.kernel_size[1] == 3 &&
        (desc.spatial_dims == 2 || desc.kernel_size[2] == 3) &&
        desc.input_channels_per_group % tile == 0 &&
        params.stride[0] == 1 && params.stride[1] == 1 &&
        params.dilation[0] == 1 && params.dilation[1] == 1 &&
        (desc.spatial_dims == 2 || (params.stride[2] == 1 && params.dilation[2] == 1));
    for (int64_t reduction_base = 0; reduction_base < reduction; reduction_base += tile) {
        const int64_t tile_kernel = pointwise ? 0
            : (common_3x3 ? reduction_base / desc.input_channels_per_group : -1);
        const int64_t tile_channel_base = (pointwise || common_3x3)
            ? reduction_base - tile_kernel * desc.input_channels_per_group : -1;
        const int64_t input_reduction = reduction_base + output_channel_lane;
        float input_value = 0.0f;
        if (spatial_active && input_reduction < reduction) {
            const int64_t kernel = (pointwise || common_3x3)
                ? tile_kernel : input_reduction / desc.input_channels_per_group;
            const int64_t local_ic = (pointwise || common_3x3)
                ? tile_channel_base + output_channel_lane : input_reduction % desc.input_channels_per_group;
            const int64_t kx = pointwise ? 0 : kernel % desc.kernel_size[0];
            const int64_t krem = pointwise ? 0 : kernel / desc.kernel_size[0];
            const int64_t ky = pointwise ? 0 : krem % desc.kernel_size[1];
            const int64_t kz = pointwise ? 0 : krem / desc.kernel_size[1];
            const int64_t ix = pointwise ? ox : ox * params.stride[0] - params.padding_before[0] + kx * params.dilation[0];
            const int64_t iy = pointwise ? oy : oy * params.stride[1] - params.padding_before[1] + ky * params.dilation[1];
            const int64_t iz = pointwise ? oz : oz * params.stride[2] - params.padding_before[2] + kz * params.dilation[2];
            if (ix >= 0 && ix < desc.input_size[0] && iy >= 0 && iy < desc.input_size[1] &&
                iz >= 0 && iz < desc.input_size[2]) {
                const int64_t ic = group * desc.input_channels_per_group + local_ic;
                const int64_t input_flat = ix + desc.input_size[0] * (iy + desc.input_size[1] * iz);
                const char* input_address = desc.spatial_dims == 2
                    ? reinterpret_cast<const char*>(input) + batch * input_nb3 + ic * input_nb2 + iy * input_nb1 + ix * input_nb0
                    : reinterpret_cast<const char*>(input) + batch * input_nb2 + ic * input_nb1 + input_flat * input_nb0;
                input_value = conv_nd_to_float(*reinterpret_cast<const ValueT*>(input_address));
            }
        }
        input_tile[spatial_lane][output_channel_lane] = input_value;

        const int64_t weight_reduction = reduction_base + spatial_lane;
        float weight_value = 0.0f;
        if (channel_active && weight_reduction < reduction) {
            const int64_t kernel = (pointwise || common_3x3)
                ? tile_kernel : weight_reduction / desc.input_channels_per_group;
            const int64_t local_ic = (pointwise || common_3x3)
                ? tile_channel_base + spatial_lane : weight_reduction % desc.input_channels_per_group;
            weight_value = conv_nd_weight<QuantType, WeightT>(
                weight, kernel, oc, local_ic, row_elements, desc.kernel_volume,
                desc.weight_layout, weight_nb0, weight_nb1, weight_nb2);
        }
        weight_tile[output_channel_lane][spatial_lane] = weight_value;
        __syncthreads();
        if (spatial_active && channel_active) {
            const int64_t remaining = reduction - reduction_base;
            const int count = remaining < tile ? static_cast<int>(remaining) : tile;
            #pragma unroll
            for (int k = 0; k < tile; ++k) {
                if (k < count) sum += input_tile[spatial_lane][k] * weight_tile[output_channel_lane][k];
            }
        }
        __syncthreads();
    }
    if (!spatial_active || !channel_active) return;
    const int64_t output_flat = ox + desc.output_size[0] * (oy + desc.output_size[1] * oz);
    char* output_address = desc.spatial_dims == 2
        ? reinterpret_cast<char*>(output) + batch * output_nb3 + oc * output_nb2 + oy * output_nb1 + ox * output_nb0
        : reinterpret_cast<char*>(output) + batch * output_nb2 + oc * output_nb1 + output_flat * output_nb0;
    *reinterpret_cast<ValueT*>(output_address) = conv_nd_from_float<ValueT>(sum);
}

template <int QuantType, typename WeightT, typename ValueT>
__global__ void conv_transpose_2d_phase_gemm_kernel(
    const void* weight, const ValueT* input, const void* bias, int bias_type, ValueT* output,
    ops_conv_nd_encoded_params params, ops_conv_nd_desc desc,
    size_t weight_nb0, size_t weight_nb1, size_t weight_nb2,
    size_t input_nb0, size_t input_nb1, size_t input_nb2, size_t input_nb3,
    size_t output_nb0, size_t output_nb1, size_t output_nb2, size_t output_nb3
) {
    constexpr int tile = 16;
    __shared__ float input_tile[tile][tile + 1];
    __shared__ float weight_tile[tile][tile + 1];
    const int lane = threadIdx.x;
    const int spatial_lane = lane & (tile - 1);
    const int output_channel_lane = lane / tile;
    const int64_t channel_tiles = (desc.output_channels_per_group + tile - 1) / tile;
    const int64_t phase_count = static_cast<int64_t>(params.stride[0]) * params.stride[1];
    const int64_t phase_and_group = blockIdx.y / channel_tiles;
    const int64_t channel_tile = blockIdx.y % channel_tiles;
    const int64_t phase = phase_and_group % phase_count;
    const int64_t group = phase_and_group / phase_count;
    const int64_t phase_x = phase % params.stride[0];
    const int64_t phase_y = phase / params.stride[0];
    const int64_t padding_x_mod = params.padding_before[0] % params.stride[0];
    const int64_t padding_y_mod = params.padding_before[1] % params.stride[1];
    const int64_t first_x = (phase_x - padding_x_mod + params.stride[0]) % params.stride[0];
    const int64_t first_y = (phase_y - padding_y_mod + params.stride[1]) % params.stride[1];
    const int64_t phase_width = first_x < desc.output_size[0]
        ? (desc.output_size[0] - 1 - first_x) / params.stride[0] + 1 : 0;
    const int64_t phase_height = first_y < desc.output_size[1]
        ? (desc.output_size[1] - 1 - first_y) / params.stride[1] + 1 : 0;
    const int64_t phase_volume = phase_width * phase_height;
    const int64_t packed_spatial = static_cast<int64_t>(blockIdx.x) * tile + spatial_lane;
    const bool spatial_active = packed_spatial < phase_volume;
    const int64_t packed_x = phase_width > 0 ? packed_spatial % phase_width : 0;
    const int64_t packed_y = phase_width > 0 ? packed_spatial / phase_width : 0;
    const int64_t ox = first_x + packed_x * params.stride[0];
    const int64_t oy = first_y + packed_y * params.stride[1];
    const int64_t local_oc = channel_tile * tile + output_channel_lane;
    const int64_t oc = group * desc.output_channels_per_group + local_oc;
    const bool channel_active = local_oc < desc.output_channels_per_group;
    const int64_t batch = blockIdx.z;
    float sum = 0.0f;
    if (spatial_active && channel_active && bias) {
        sum = bias_type == 0 ? static_cast<const float*>(bias)[oc]
            : bias_type == 1 ? __half2float(static_cast<const half*>(bias)[oc])
                             : __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[oc]);
    }

    const int64_t kernel_x_count = phase_x < desc.kernel_size[0]
        ? (desc.kernel_size[0] - 1 - phase_x) / params.stride[0] + 1 : 0;
    const int64_t kernel_y_count = phase_y < desc.kernel_size[1]
        ? (desc.kernel_size[1] - 1 - phase_y) / params.stride[1] + 1 : 0;
    const int64_t phase_kernel_count = kernel_x_count * kernel_y_count;
    const int64_t reduction = phase_kernel_count * desc.input_channels_per_group;
    const int64_t row_elements = desc.weight_layout == ops_weight_layout::flattened_rows
        ? desc.output_channels_per_group * desc.kernel_volume : desc.output_channels_per_group;
    for (int64_t reduction_base = 0; reduction_base < reduction; reduction_base += tile) {
        const int64_t input_reduction = reduction_base + output_channel_lane;
        float input_value = 0.0f;
        if (spatial_active && input_reduction < reduction) {
            const int64_t phase_kernel = input_reduction / desc.input_channels_per_group;
            const int64_t local_ic = input_reduction % desc.input_channels_per_group;
            const int64_t kx = phase_x + (phase_kernel % kernel_x_count) * params.stride[0];
            const int64_t ky = phase_y + (phase_kernel / kernel_x_count) * params.stride[1];
            const int64_t ix = (ox + params.padding_before[0] - kx) / params.stride[0];
            const int64_t iy = (oy + params.padding_before[1] - ky) / params.stride[1];
            if (ix >= 0 && ix < desc.input_size[0] && iy >= 0 && iy < desc.input_size[1]) {
                const int64_t ic = group * desc.input_channels_per_group + local_ic;
                const char* address = reinterpret_cast<const char*>(input) + batch * input_nb3 +
                    ic * input_nb2 + iy * input_nb1 + ix * input_nb0;
                input_value = conv_nd_to_float(*reinterpret_cast<const ValueT*>(address));
            }
        }
        input_tile[spatial_lane][output_channel_lane] = input_value;

        const int64_t weight_reduction = reduction_base + spatial_lane;
        float weight_value = 0.0f;
        if (channel_active && weight_reduction < reduction) {
            const int64_t phase_kernel = weight_reduction / desc.input_channels_per_group;
            const int64_t local_ic = weight_reduction % desc.input_channels_per_group;
            const int64_t kx = phase_x + (phase_kernel % kernel_x_count) * params.stride[0];
            const int64_t ky = phase_y + (phase_kernel / kernel_x_count) * params.stride[1];
            const int64_t kernel = kx + desc.kernel_size[0] * ky;
            const int64_t ic = group * desc.input_channels_per_group + local_ic;
            weight_value = conv_nd_weight<QuantType, WeightT>(
                weight, kernel, ic, local_oc, row_elements, desc.kernel_volume,
                desc.weight_layout, weight_nb0, weight_nb1, weight_nb2);
        }
        weight_tile[output_channel_lane][spatial_lane] = weight_value;
        __syncthreads();
        if (spatial_active && channel_active) {
            const int64_t remaining = reduction - reduction_base;
            const int count = remaining < tile ? static_cast<int>(remaining) : tile;
            #pragma unroll
            for (int k = 0; k < tile; ++k) {
                if (k < count) sum += input_tile[spatial_lane][k] * weight_tile[output_channel_lane][k];
            }
        }
        __syncthreads();
    }
    if (!spatial_active || !channel_active) return;
    char* address = reinterpret_cast<char*>(output) + batch * output_nb3 +
        oc * output_nb2 + oy * output_nb1 + ox * output_nb0;
    *reinterpret_cast<ValueT*>(address) = conv_nd_from_float<ValueT>(sum);
}

template <int QuantType, typename WeightT, typename ValueT>
__global__ void conv_transpose_2d_phase_wmma_kernel(
    const void* weight, const ValueT* input, const void* bias, int bias_type, ValueT* output,
    ops_conv_nd_encoded_params params, ops_conv_nd_desc desc,
    size_t weight_nb0, size_t weight_nb1, size_t weight_nb2,
    size_t input_nb0, size_t input_nb1, size_t input_nb2, size_t input_nb3,
    size_t output_nb0, size_t output_nb1, size_t output_nb2, size_t output_nb3
) {
    using namespace nvcuda;
    constexpr int tile = 16;
    constexpr int warps_per_block = 8;
    __shared__ half input_tile[tile * tile];
    __shared__ half weight_tiles[warps_per_block][tile * tile];
    __shared__ float output_tiles[warps_per_block][tile * tile];

    const int thread = threadIdx.x;
    const int warp = thread / warpSize;
    const int lane = thread % warpSize;
    const int64_t channel_tiles = (desc.output_channels_per_group + tile - 1) / tile;
    const int64_t channel_blocks = (channel_tiles + warps_per_block - 1) / warps_per_block;
    const int64_t phase_count = static_cast<int64_t>(params.stride[0]) * params.stride[1];
    const int64_t phase_and_group = blockIdx.y / channel_blocks;
    const int64_t channel_block = blockIdx.y % channel_blocks;
    const int64_t phase = phase_and_group % phase_count;
    const int64_t group = phase_and_group / phase_count;
    const int64_t channel_tile = channel_block * warps_per_block + warp;
    const int64_t phase_x = phase % params.stride[0];
    const int64_t phase_y = phase / params.stride[0];
    const int64_t padding_x_mod = params.padding_before[0] % params.stride[0];
    const int64_t padding_y_mod = params.padding_before[1] % params.stride[1];
    const int64_t first_x = (phase_x - padding_x_mod + params.stride[0]) % params.stride[0];
    const int64_t first_y = (phase_y - padding_y_mod + params.stride[1]) % params.stride[1];
    const int64_t phase_width = first_x < desc.output_size[0]
        ? (desc.output_size[0] - 1 - first_x) / params.stride[0] + 1 : 0;
    const int64_t phase_height = first_y < desc.output_size[1]
        ? (desc.output_size[1] - 1 - first_y) / params.stride[1] + 1 : 0;
    const int64_t phase_volume = phase_width * phase_height;
    const int64_t batch = blockIdx.z;
    const int64_t kernel_x_count = phase_x < desc.kernel_size[0]
        ? (desc.kernel_size[0] - 1 - phase_x) / params.stride[0] + 1 : 0;
    const int64_t kernel_y_count = phase_y < desc.kernel_size[1]
        ? (desc.kernel_size[1] - 1 - phase_y) / params.stride[1] + 1 : 0;
    const int64_t reduction = kernel_x_count * kernel_y_count * desc.input_channels_per_group;
    const int64_t row_elements = desc.weight_layout == ops_weight_layout::flattened_rows
        ? desc.output_channels_per_group * desc.kernel_volume : desc.output_channels_per_group;

    wmma::fragment<wmma::accumulator, tile, tile, tile, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    for (int64_t reduction_base = 0; reduction_base < reduction; reduction_base += tile) {
        for (int index = thread; index < tile * tile; index += blockDim.x) {
            const int spatial_lane = index / tile;
            const int reduction_lane = index % tile;
            const int64_t packed_spatial = static_cast<int64_t>(blockIdx.x) * tile + spatial_lane;
            const int64_t r = reduction_base + reduction_lane;
            float value = 0.0f;
            if (packed_spatial < phase_volume && r < reduction) {
                const int64_t packed_x = packed_spatial % phase_width;
                const int64_t packed_y = packed_spatial / phase_width;
                const int64_t ox = first_x + packed_x * params.stride[0];
                const int64_t oy = first_y + packed_y * params.stride[1];
                const int64_t phase_kernel = r / desc.input_channels_per_group;
                const int64_t local_ic = r % desc.input_channels_per_group;
                const int64_t kx = phase_x + (phase_kernel % kernel_x_count) * params.stride[0];
                const int64_t ky = phase_y + (phase_kernel / kernel_x_count) * params.stride[1];
                const int64_t ix = (ox + params.padding_before[0] - kx) / params.stride[0];
                const int64_t iy = (oy + params.padding_before[1] - ky) / params.stride[1];
                if (ix >= 0 && ix < desc.input_size[0] && iy >= 0 && iy < desc.input_size[1]) {
                    const int64_t ic = group * desc.input_channels_per_group + local_ic;
                    const char* address = reinterpret_cast<const char*>(input) + batch * input_nb3 +
                        ic * input_nb2 + iy * input_nb1 + ix * input_nb0;
                    value = conv_nd_to_float(*reinterpret_cast<const ValueT*>(address));
                }
            }
            input_tile[index] = __float2half(value);
        }

        for (int index = lane; index < tile * tile; index += warpSize) {
            const int output_channel_lane = index / tile;
            const int reduction_lane = index % tile;
            const int64_t local_oc = channel_tile * tile + output_channel_lane;
            const int64_t r = reduction_base + reduction_lane;
            float value = 0.0f;
            if (channel_tile < channel_tiles && local_oc < desc.output_channels_per_group && r < reduction) {
                const int64_t phase_kernel = r / desc.input_channels_per_group;
                const int64_t local_ic = r % desc.input_channels_per_group;
                const int64_t kx = phase_x + (phase_kernel % kernel_x_count) * params.stride[0];
                const int64_t ky = phase_y + (phase_kernel / kernel_x_count) * params.stride[1];
                const int64_t kernel = kx + desc.kernel_size[0] * ky;
                const int64_t ic = group * desc.input_channels_per_group + local_ic;
                value = conv_nd_weight<QuantType, WeightT>(
                    weight, kernel, ic, local_oc, row_elements, desc.kernel_volume,
                    desc.weight_layout, weight_nb0, weight_nb1, weight_nb2);
            }
            weight_tiles[warp][reduction_lane + output_channel_lane * tile] = __float2half(value);
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, tile, tile, tile, half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, tile, tile, tile, half, wmma::col_major> b;
        wmma::load_matrix_sync(a, input_tile, tile);
        wmma::load_matrix_sync(b, weight_tiles[warp], tile);
        wmma::mma_sync(accumulator, a, b, accumulator);
        __syncthreads();
    }

    wmma::store_matrix_sync(output_tiles[warp], accumulator, tile, wmma::mem_row_major);
    __syncwarp();
    for (int index = lane; index < tile * tile; index += warpSize) {
        const int spatial_lane = index / tile;
        const int output_channel_lane = index % tile;
        const int64_t packed_spatial = static_cast<int64_t>(blockIdx.x) * tile + spatial_lane;
        const int64_t local_oc = channel_tile * tile + output_channel_lane;
        if (channel_tile >= channel_tiles || packed_spatial >= phase_volume ||
            local_oc >= desc.output_channels_per_group) continue;

        const int64_t packed_x = packed_spatial % phase_width;
        const int64_t packed_y = packed_spatial / phase_width;
        const int64_t ox = first_x + packed_x * params.stride[0];
        const int64_t oy = first_y + packed_y * params.stride[1];
        const int64_t oc = group * desc.output_channels_per_group + local_oc;
        float value = output_tiles[warp][index];
        if (bias) {
            value += bias_type == 0 ? static_cast<const float*>(bias)[oc]
                : bias_type == 1 ? __half2float(static_cast<const half*>(bias)[oc])
                                 : __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[oc]);
        }
        char* address = reinterpret_cast<char*>(output) + batch * output_nb3 +
            oc * output_nb2 + oy * output_nb1 + ox * output_nb0;
        *reinterpret_cast<ValueT*>(address) = conv_nd_from_float<ValueT>(value);
    }
}

template <int QuantType, typename WeightT, typename ValueT, bool Transposed = false>
__global__ void conv_nd_wmma_kernel(
    const void* weight, const ValueT* input, const void* bias, int bias_type, ValueT* output,
    ops_conv_nd_encoded_params params, ops_conv_nd_desc desc,
    size_t weight_nb0, size_t weight_nb1, size_t weight_nb2,
    size_t input_nb0, size_t input_nb1, size_t input_nb2, size_t input_nb3,
    size_t output_nb0, size_t output_nb1, size_t output_nb2, size_t output_nb3
) {
    using namespace nvcuda;
    constexpr int tile = 16;
    constexpr int warps_per_block = 8;
    __shared__ half input_tile[tile * tile];
    __shared__ half weight_tiles[warps_per_block][tile * tile];
    __shared__ float output_tiles[warps_per_block][tile * tile];
    const int thread = threadIdx.x;
    const int warp = thread / warpSize;
    const int lane = thread % warpSize;
    const int64_t output_volume = desc.output_size[0] * desc.output_size[1] * desc.output_size[2];
    const int64_t channel_tiles = (desc.output_channels_per_group + tile - 1) / tile;
    const int64_t channel_blocks = (channel_tiles + warps_per_block - 1) / warps_per_block;
    const int64_t group = blockIdx.y / channel_blocks;
    const int64_t channel_block = blockIdx.y % channel_blocks;
    const int64_t channel_tile = channel_block * warps_per_block + warp;
    const int64_t batch = blockIdx.z;
    const int64_t reduction = desc.kernel_volume * desc.input_channels_per_group;
    const int64_t row_channels = Transposed
        ? desc.output_channels_per_group : desc.input_channels_per_group;
    const int64_t row_elements = desc.weight_layout == ops_weight_layout::flattened_rows
        ? row_channels * desc.kernel_volume : row_channels;
    const bool pointwise = desc.kernel_volume == 1 && params.stride[0] == 1 &&
        params.stride[1] == 1 && params.stride[2] == 1 &&
        params.padding_before[0] == 0 && params.padding_before[1] == 0 && params.padding_before[2] == 0;
    const bool common_3x3 = desc.kernel_size[0] == 3 && desc.kernel_size[1] == 3 &&
        (desc.spatial_dims == 2 || desc.kernel_size[2] == 3) &&
        desc.input_channels_per_group % tile == 0 &&
        params.stride[0] == 1 && params.stride[1] == 1 &&
        params.dilation[0] == 1 && params.dilation[1] == 1 &&
        (desc.spatial_dims == 2 || (params.stride[2] == 1 && params.dilation[2] == 1));
    wmma::fragment<wmma::accumulator, tile, tile, tile, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    for (int64_t reduction_base = 0; reduction_base < reduction; reduction_base += tile) {
        const int64_t tile_kernel = pointwise ? 0
            : (common_3x3 ? reduction_base / desc.input_channels_per_group : -1);
        const int64_t tile_channel_base = (pointwise || common_3x3)
            ? reduction_base - tile_kernel * desc.input_channels_per_group : -1;
        for (int index = thread; index < tile * tile; index += blockDim.x) {
            const int spatial_lane = index / tile;
            const int reduction_lane = index % tile;
            const int64_t spatial = static_cast<int64_t>(blockIdx.x) * tile + spatial_lane;
            const int64_t r = reduction_base + reduction_lane;
            float value = 0.0f;
            if (spatial < output_volume && r < reduction) {
                const int64_t ox = spatial % desc.output_size[0];
                const int64_t rem = spatial / desc.output_size[0];
                const int64_t oy = rem % desc.output_size[1];
                const int64_t oz = rem / desc.output_size[1];
                const int64_t kernel = (pointwise || common_3x3)
                    ? tile_kernel : r / desc.input_channels_per_group;
                const int64_t local_ic = (pointwise || common_3x3)
                    ? tile_channel_base + reduction_lane : r % desc.input_channels_per_group;
                const int64_t kx = pointwise ? 0 : kernel % desc.kernel_size[0];
                const int64_t krem = pointwise ? 0 : kernel / desc.kernel_size[0];
                const int64_t ky = pointwise ? 0 : krem % desc.kernel_size[1];
                const int64_t kz = pointwise ? 0 : krem / desc.kernel_size[1];
                const int64_t ix = pointwise ? ox : ox * params.stride[0] - params.padding_before[0] + kx * params.dilation[0];
                const int64_t iy = pointwise ? oy : oy * params.stride[1] - params.padding_before[1] + ky * params.dilation[1];
                const int64_t iz = pointwise ? oz : oz * params.stride[2] - params.padding_before[2] + kz * params.dilation[2];
                if (ix >= 0 && ix < desc.input_size[0] && iy >= 0 && iy < desc.input_size[1] &&
                    iz >= 0 && iz < desc.input_size[2]) {
                    const int64_t ic = group * desc.input_channels_per_group + local_ic;
                    const int64_t input_flat = ix + desc.input_size[0] * (iy + desc.input_size[1] * iz);
                    const char* address = desc.spatial_dims == 2
                        ? reinterpret_cast<const char*>(input) + batch * input_nb3 + ic * input_nb2 + iy * input_nb1 + ix * input_nb0
                        : reinterpret_cast<const char*>(input) + batch * input_nb2 + ic * input_nb1 + input_flat * input_nb0;
                    value = conv_nd_to_float(*reinterpret_cast<const ValueT*>(address));
                }
            }
            input_tile[index] = __float2half(value);
        }
        for (int index = lane; index < tile * tile; index += warpSize) {
            const int output_channel_lane = index / tile;
            const int weight_reduction_lane = index % tile;
            const int64_t local_oc = channel_tile * tile + output_channel_lane;
            const int64_t oc = group * desc.output_channels_per_group + local_oc;
            const int64_t wr = reduction_base + weight_reduction_lane;
            float weight_value = 0.0f;
            if (channel_tile < channel_tiles && local_oc < desc.output_channels_per_group && wr < reduction) {
                const int64_t kernel = (pointwise || common_3x3)
                    ? tile_kernel : wr / desc.input_channels_per_group;
                const int64_t local_ic = (pointwise || common_3x3)
                    ? tile_channel_base + weight_reduction_lane : wr % desc.input_channels_per_group;
                const int64_t weight_outer = Transposed
                    ? group * desc.input_channels_per_group + local_ic : oc;
                const int64_t weight_inner = Transposed ? local_oc : local_ic;
                weight_value = conv_nd_weight<QuantType, WeightT>(
                    weight, kernel, weight_outer, weight_inner, row_elements, desc.kernel_volume,
                    desc.weight_layout, weight_nb0, weight_nb1, weight_nb2);
            }
            // WMMA B is column-major: [K, N].
            weight_tiles[warp][weight_reduction_lane + output_channel_lane * tile] = __float2half(weight_value);
        }
        __syncthreads();
        wmma::fragment<wmma::matrix_a, tile, tile, tile, half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, tile, tile, tile, half, wmma::col_major> b;
        wmma::load_matrix_sync(a, input_tile, tile);
        wmma::load_matrix_sync(b, weight_tiles[warp], tile);
        wmma::mma_sync(accumulator, a, b, accumulator);
        __syncthreads();
    }
    wmma::store_matrix_sync(output_tiles[warp], accumulator, tile, wmma::mem_row_major);
    __syncwarp();
    for (int index = lane; index < tile * tile; index += warpSize) {
        const int spatial_lane = index / tile;
        const int output_channel_lane = index % tile;
        const int64_t spatial = static_cast<int64_t>(blockIdx.x) * tile + spatial_lane;
        const int64_t local_oc = channel_tile * tile + output_channel_lane;
        if (channel_tile >= channel_tiles || spatial >= output_volume ||
            local_oc >= desc.output_channels_per_group) continue;
        const int64_t oc = group * desc.output_channels_per_group + local_oc;
        float value = output_tiles[warp][index];
        if (bias) {
            value += bias_type == 0 ? static_cast<const float*>(bias)[oc]
                : bias_type == 1 ? __half2float(static_cast<const half*>(bias)[oc])
                                 : __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[oc]);
        }
        const int64_t ox = spatial % desc.output_size[0];
        const int64_t rem = spatial / desc.output_size[0];
        const int64_t oy = rem % desc.output_size[1];
        const int64_t oz = rem / desc.output_size[1];
        const int64_t output_flat = ox + desc.output_size[0] * (oy + desc.output_size[1] * oz);
        char* address = desc.spatial_dims == 2
            ? reinterpret_cast<char*>(output) + batch * output_nb3 + oc * output_nb2 + oy * output_nb1 + ox * output_nb0
            : reinterpret_cast<char*>(output) + batch * output_nb2 + oc * output_nb1 + output_flat * output_nb0;
        *reinterpret_cast<ValueT*>(address) = conv_nd_from_float<ValueT>(value);
    }
}

} // namespace ggml_ops_ext::cuda
