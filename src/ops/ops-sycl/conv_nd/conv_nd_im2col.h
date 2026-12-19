#pragma once

#include "conv_nd_common.h"

namespace ggml_ops_ext::sycl {

// Non-transposed ConvND: build an im2col matrix and run one oneMKL GEMM per
// (batch, group) instead of the low-throughput implicit-GEMM SYCL kernel.
// The packed weight keeps the conv_nd_weight accessor's K order:
// k = local_ic * kernel_volume + kernel.
template <int QuantType, typename WeightT, typename ValueT>
bool launch_conv_nd_im2col_mkl_sycl(
    ::sycl::queue* queue, ggml_backend_t backend, const ops_conv_nd_node_params& values,
    const ops_conv_nd_desc& desc, ggml_tensor* output
) {
    if (desc.spatial_dims != 2 && desc.spatial_dims != 3) return false;
    if (!ggml_is_contiguous(values.input) || !ggml_is_contiguous(output)) return false;
    const int64_t output_volume = desc.output_size[0] * desc.output_size[1] * desc.output_size[2];
    const int64_t K = desc.kernel_volume * desc.input_channels_per_group;
    const int64_t N = desc.output_channels_per_group;
    if (output_volume <= 0 || K <= 0 || N <= 0) return false;

    const int64_t total_weight = desc.groups * N * K;
    const int64_t total_col = desc.batch * desc.groups * output_volume * K;
    ops_sycl_pool_alloc<float> packed_weight_alloc(backend);
    ops_sycl_pool_alloc<float> col_alloc(backend);
    if (!packed_weight_alloc.alloc(static_cast<size_t>(total_weight))) return false;
    if (!col_alloc.alloc(static_cast<size_t>(total_col))) return false;
    float* packed_weight = packed_weight_alloc.get();
    float* col = col_alloc.get();
    constexpr bool float_out = std::is_same_v<ValueT, float>;
    ops_sycl_pool_alloc<float> out_f32_alloc(backend);
    float* out_f32 = nullptr;
    if constexpr (!float_out) {
        if (!out_f32_alloc.alloc(static_cast<size_t>(ggml_nelements(output)))) return false;
        out_f32 = out_f32_alloc.get();
    }

    const int64_t row_elements = desc.weight_layout == ops_weight_layout::flattened_rows
        ? desc.kernel_volume * desc.input_channels_per_group : desc.input_channels_per_group;
    const size_t weight_nb0 = values.weight->nb[0], weight_nb1 = values.weight->nb[1],
                 weight_nb2 = values.weight->nb[2];
    const void* weight = values.weight->data;
    queue->submit([&](::sycl::handler& handler) {
        handler.parallel_for<ConvNDPackWeightFloatKernel<QuantType, WeightT, ValueT>>(
            ::sycl::range<1>(static_cast<size_t>(total_weight)), [=](::sycl::id<1> id) {
                const int64_t idx = static_cast<int64_t>(id[0]);
                const int64_t k = idx % K;
                const int64_t t = idx / K;
                const int64_t n = t % N;
                const int64_t group = t / N;
                const int64_t local_ic = k / desc.kernel_volume;
                const int64_t kernel = k % desc.kernel_volume;
                const int64_t oc = group * N + n;
                packed_weight[idx] = conv_nd_weight_sycl<QuantType, WeightT>(
                    weight, kernel, oc, local_ic, row_elements, desc.kernel_volume,
                    desc.weight_layout, weight_nb0, weight_nb1, weight_nb2);
            });
    });

    const ValueT* input = static_cast<const ValueT*>(values.input->data);
    const size_t input_nb0 = values.input->nb[0], input_nb1 = values.input->nb[1];
    const size_t input_nb2 = values.input->nb[2], input_nb3 = values.input->nb[3];
    const ops_conv_nd_encoded_params enc = values.encoded;
    queue->submit([&](::sycl::handler& handler) {
        handler.parallel_for<ConvNDIm2ColFloatKernel<QuantType, WeightT, ValueT>>(
            ::sycl::range<1>(static_cast<size_t>(total_col)), [=](::sycl::id<1> id) {
                const int64_t idx = static_cast<int64_t>(id[0]);
                const int64_t k = idx % K;
                const int64_t t = idx / K;
                const int64_t spatial = t % output_volume;
                const int64_t t2 = t / output_volume;
                const int64_t group = t2 % desc.groups;
                const int64_t batch = t2 / desc.groups;

                const int64_t ox = spatial % desc.output_size[0];
                const int64_t orem = spatial / desc.output_size[0];
                const int64_t oy = orem % desc.output_size[1];
                const int64_t oz = orem / desc.output_size[1];
                const int64_t local_ic = k / desc.kernel_volume;
                const int64_t kernel = k % desc.kernel_volume;
                const int64_t kx = kernel % desc.kernel_size[0];
                const int64_t krem = kernel / desc.kernel_size[0];
                const int64_t ky = krem % desc.kernel_size[1];
                const int64_t kz = krem / desc.kernel_size[1];
                const int64_t ix = ox * enc.stride[0] - enc.padding_before[0] + kx * enc.dilation[0];
                const int64_t iy = oy * enc.stride[1] - enc.padding_before[1] + ky * enc.dilation[1];
                const int64_t iz = oz * enc.stride[2] - enc.padding_before[2] + kz * enc.dilation[2];
                float value = 0.0f;
                if (ix >= 0 && ix < desc.input_size[0] && iy >= 0 && iy < desc.input_size[1] &&
                    iz >= 0 && iz < desc.input_size[2]) {
                    const int64_t ic = group * desc.input_channels_per_group + local_ic;
                    if (desc.spatial_dims == 2) {
                        const char* addr = reinterpret_cast<const char*>(input) + batch * input_nb3 +
                            ic * input_nb2 + iy * input_nb1 + ix * input_nb0;
                        value = static_cast<float>(*reinterpret_cast<const ValueT*>(addr));
                    } else {
                        const int64_t input_flat = ix + desc.input_size[0] * (iy + desc.input_size[1] * iz);
                        const char* addr = reinterpret_cast<const char*>(input) + batch * input_nb2 +
                            ic * input_nb1 + input_flat * input_nb0;
                        value = static_cast<float>(*reinterpret_cast<const ValueT*>(addr));
                    }
                }
                col[idx] = value;
            });
    });

    std::vector<::sycl::event> events;
    events.reserve(static_cast<size_t>(desc.batch * desc.groups));
    char* output_base = float_out ? static_cast<char*>(output->data) : reinterpret_cast<char*>(out_f32);
    // out_f32 is always a float buffer: use float element strides (for the float
    // output path these equal output->nb[1 or 2]).
    const size_t output_channel_stride = static_cast<size_t>(output_volume) * sizeof(float);
    const size_t output_batch_stride = output_channel_stride * static_cast<size_t>(desc.output_channels);
    for (int64_t batch = 0; batch < desc.batch; ++batch) {
        for (int64_t group = 0; group < desc.groups; ++group) {
            const float* col_g = col + (batch * desc.groups + group) * output_volume * K;
            const float* w_g = packed_weight + group * N * K;
            float* out_g = reinterpret_cast<float*>(output_base + batch * output_batch_stride +
                group * desc.output_channels_per_group * output_channel_stride);
            events.push_back(oneapi::mkl::blas::column_major::gemm(
                *queue,
                oneapi::mkl::transpose::trans,
                oneapi::mkl::transpose::nontrans,
                output_volume, N, K,
                1.0f,
                col_g, K,
                w_g, K,
                0.0f,
                out_g, output_volume));
        }
    }

    if constexpr (float_out) {
        if (values.bias) {
            const int64_t total = ggml_nelements(output);
            const int64_t spatial = output_volume;
            const int64_t output_channels = desc.output_channels;
            const void* bias = values.bias->data;
            const int bias_type = values.bias->type == GGML_TYPE_F32 ? 0 : 1;
            float* destination = static_cast<float*>(output->data);
            queue->submit([&](::sycl::handler& handler) {
                handler.depends_on(events);
                handler.parallel_for<ConvNDIm2colBiasKernel<QuantType, WeightT, ValueT>>(
                    ::sycl::range<1>(static_cast<size_t>(total)), [=](::sycl::id<1> id) {
                        const int64_t index = static_cast<int64_t>(id[0]);
                        const int64_t output_channel = (index / spatial) % output_channels;
                        const float bias_value = bias_type == 0
                            ? static_cast<const float*>(bias)[output_channel]
                            : static_cast<float>(static_cast<const ::sycl::half*>(bias)[output_channel]);
                        destination[index] = static_cast<float>(destination[index]) + bias_value;
                    });
            });
        }
    } else {
        const int64_t total = ggml_nelements(output);
        const int64_t spatial = output_volume;
        const int64_t output_channels = desc.output_channels;
        const void* bias = values.bias ? values.bias->data : nullptr;
        const int bias_type = !values.bias || values.bias->type == GGML_TYPE_F32 ? 0 : 1;
        ValueT* destination = static_cast<ValueT*>(output->data);
        queue->submit([&](::sycl::handler& handler) {
            handler.depends_on(events);
            handler.parallel_for<ConvNDOutFromFloatKernel<QuantType, WeightT, ValueT>>(
                ::sycl::range<1>(static_cast<size_t>(total)), [=](::sycl::id<1> id) {
                    const int64_t index = static_cast<int64_t>(id[0]);
                    float v = out_f32[index];
                    if (bias) {
                        const int64_t output_channel = (index / spatial) % output_channels;
                        v += bias_type == 0
                            ? static_cast<const float*>(bias)[output_channel]
                            : static_cast<float>(static_cast<const ::sycl::half*>(bias)[output_channel]);
                    }
                    destination[index] = static_cast<ValueT>(v);
                });
        });
    }
    return true;
}

// Transposed ConvND: GEMM the input against the [N=out_group*kernel_volume, K=in_group]
// packed weight matrix (col[i][oc*kv+k] = sum_ic input[i][ic]*w[ic][oc*kv+k]),
// then a small gather/col2im kernel accumulates the kernel taps into output.
template <int QuantType, typename WeightT, typename ValueT>
bool launch_conv_transpose_nd_im2col_mkl_sycl(
    ::sycl::queue* queue, ggml_backend_t backend, const ops_conv_nd_node_params& values,
    const ops_conv_nd_desc& desc, ggml_tensor* output
) {
    if (desc.spatial_dims != 2 && desc.spatial_dims != 3) return false;
    if (!ggml_is_contiguous(values.input) || !ggml_is_contiguous(output)) return false;
    const int64_t input_volume = desc.input_size[0] * desc.input_size[1] * desc.input_size[2];
    const int64_t output_volume = desc.output_size[0] * desc.output_size[1] * desc.output_size[2];
    const int64_t K = desc.input_channels_per_group;
    const int64_t N = desc.output_channels_per_group * desc.kernel_volume;
    if (input_volume <= 0 || output_volume <= 0 || K <= 0 || N <= 0) return false;

    const int64_t total_weight = desc.groups * N * K;
    const int64_t total_col = desc.batch * desc.groups * input_volume * N;
    // F16 activation -> pack the weights as half too and use oneMKL's mixed
    // half/half/float gemm (no activation cast, F32 accumulation/output).
    using PackedT = std::conditional_t<std::is_same_v<ValueT, ::sycl::half>, ::sycl::half, float>;
    ops_sycl_pool_alloc<PackedT> packed_weight_alloc(backend);
    ops_sycl_pool_alloc<float> col_alloc(backend);
    if (!packed_weight_alloc.alloc(static_cast<size_t>(total_weight))) return false;
    if (!col_alloc.alloc(static_cast<size_t>(total_col))) return false;
    PackedT* packed_weight = packed_weight_alloc.get();
    float* col = col_alloc.get();

    const int64_t row_elements = desc.weight_layout == ops_weight_layout::flattened_rows
        ? desc.kernel_volume * desc.output_channels_per_group : desc.output_channels_per_group;
    const size_t weight_nb0 = values.weight->nb[0], weight_nb1 = values.weight->nb[1],
                 weight_nb2 = values.weight->nb[2];
    const void* weight = values.weight->data;
    queue->submit([&](::sycl::handler& handler) {
        handler.parallel_for<ConvTransposeNDPackWeightKernel<QuantType, WeightT, ValueT, PackedT>>(
            ::sycl::range<1>(static_cast<size_t>(total_weight)), [=](::sycl::id<1> id) {
                const int64_t idx = static_cast<int64_t>(id[0]);
                const int64_t ic = idx % K;
                const int64_t t = idx / K;
                const int64_t n = t % N;
                const int64_t group = t / N;
                const int64_t local_oc = n / desc.kernel_volume;
                const int64_t kernel = n % desc.kernel_volume;
                const int64_t global_ic = group * K + ic;
                packed_weight[idx] = static_cast<PackedT>(conv_nd_weight_sycl<QuantType, WeightT>(
                    weight, kernel, global_ic, local_oc, row_elements, desc.kernel_volume,
                    desc.weight_layout, weight_nb0, weight_nb1, weight_nb2));
            });
    });

    const ValueT* input = static_cast<const ValueT*>(values.input->data);
    std::vector<::sycl::event> events;
    events.reserve(static_cast<size_t>(desc.batch * desc.groups));
    for (int64_t batch = 0; batch < desc.batch; ++batch) {
        for (int64_t group = 0; group < desc.groups; ++group) {
            const ValueT* in_g = input + (batch * desc.input_channels + group * K) * input_volume;
            const PackedT* w_g = packed_weight + group * N * K;
            float* col_g = col + (batch * desc.groups + group) * input_volume * N;
            // For F16 this resolves to oneMKL's mixed half/half/float gemm
            // overload; for F32 it is the ordinary sgemm.
            events.push_back(oneapi::mkl::blas::column_major::gemm(
                *queue,
                oneapi::mkl::transpose::nontrans,
                oneapi::mkl::transpose::nontrans,
                input_volume, N, K,
                1.0f,
                in_g, input_volume,
                w_g, K,
                0.0f,
                col_g, input_volume));
        }
    }

    const ops_conv_nd_encoded_params enc = values.encoded;
    const int64_t total_out = desc.batch * desc.groups * output_volume * desc.output_channels_per_group;
    const void* bias = values.bias ? values.bias->data : nullptr;
    const int bias_type = !values.bias || values.bias->type == GGML_TYPE_F32 ? 0 : 1;
    char* output_base = static_cast<char*>(output->data);
    queue->submit([&](::sycl::handler& handler) {
        handler.depends_on(events);
        handler.parallel_for<ConvTransposeNDCol2ImFloatKernel<QuantType, WeightT, ValueT>>(
            ::sycl::range<1>(static_cast<size_t>(total_out)), [=](::sycl::id<1> id) {
                const int64_t idx = static_cast<int64_t>(id[0]);
                // spatial-fastest order: consecutive work items read neighbouring
                // col entries and write neighbouring output elements (the old
                // channel-fastest mapping was strided on both sides).
                const int64_t spatial = idx % output_volume;
                const int64_t t = idx / output_volume;
                const int64_t local_oc = t % desc.output_channels_per_group;
                const int64_t t2 = t / desc.output_channels_per_group;
                const int64_t group = t2 % desc.groups;
                const int64_t batch = t2 / desc.groups;
                const int64_t oc = group * desc.output_channels_per_group + local_oc;

                const int64_t ox = spatial % desc.output_size[0];
                const int64_t orem = spatial / desc.output_size[0];
                const int64_t oy = orem % desc.output_size[1];
                const int64_t oz = orem / desc.output_size[1];

                float sum = 0.0f;
                if (bias) {
                    sum = bias_type == 0 ? static_cast<const float*>(bias)[oc]
                                         : static_cast<float>(static_cast<const ::sycl::half*>(bias)[oc]);
                }
                const float* col_g = col + (batch * desc.groups + group) * input_volume * N;
                const float* col_oc = col_g + local_oc * desc.kernel_volume * input_volume;
                const int64_t kx_size = desc.kernel_size[0];
                const int64_t ky_size = desc.kernel_size[1];
                const int64_t kz_size = desc.kernel_size[2];
                const int64_t in_x = desc.input_size[0];
                const int64_t in_y = desc.input_size[1];
                const int64_t in_z = desc.input_size[2];
                const int64_t stride_x = enc.stride[0];
                const int64_t stride_y = enc.stride[1];
                const int64_t stride_z = enc.stride[2];

                if (enc.dilation[0] == 1 && enc.dilation[1] == 1 && enc.dilation[2] == 1) {
                    // Valid kernel taps for one axis are k = (coord + pad) % stride,
                    // then += stride; the corresponding input index starts at
                    // (coord + pad) / stride and decreases by one per tap.  This
                    // avoids the per-tap div/mod and skips stride holes entirely.
                    const int64_t sx0 = ox + enc.padding_before[0];
                    const int64_t sy0 = oy + enc.padding_before[1];
                    const int64_t sz0 = oz + enc.padding_before[2];
                    for (int64_t kz = sz0 % stride_z, iz = sz0 / stride_z; kz < kz_size && iz >= 0;
                         kz += stride_z, --iz) {
                        if (iz >= in_z) continue;
                        for (int64_t ky = sy0 % stride_y, iy = sy0 / stride_y; ky < ky_size && iy >= 0;
                             ky += stride_y, --iy) {
                            if (iy >= in_y) continue;
                            for (int64_t kx = sx0 % stride_x, ix = sx0 / stride_x; kx < kx_size && ix >= 0;
                                 kx += stride_x, --ix) {
                                if (ix >= in_x) continue;
                                const int64_t kernel = kx + kx_size * (ky + ky_size * kz);
                                const int64_t i = ix + in_x * (iy + in_y * iz);
                                sum += col_oc[kernel * input_volume + i];
                            }
                        }
                    }
                } else {
                    for (int64_t kz = 0; kz < kz_size; ++kz) {
                        const int64_t sz = oz + enc.padding_before[2] - kz * enc.dilation[2];
                        if (sz < 0 || sz % stride_z) continue;
                        const int64_t iz = sz / stride_z;
                        if (iz >= in_z) continue;
                        for (int64_t ky = 0; ky < ky_size; ++ky) {
                            const int64_t sy = oy + enc.padding_before[1] - ky * enc.dilation[1];
                            if (sy < 0 || sy % stride_y) continue;
                            const int64_t iy = sy / stride_y;
                            if (iy >= in_y) continue;
                            for (int64_t kx = 0; kx < kx_size; ++kx) {
                                const int64_t sx = ox + enc.padding_before[0] - kx * enc.dilation[0];
                                if (sx < 0 || sx % stride_x) continue;
                                const int64_t ix = sx / stride_x;
                                if (ix >= in_x) continue;
                                const int64_t kernel = kx + kx_size * (ky + ky_size * kz);
                                const int64_t i = ix + in_x * (iy + in_y * iz);
                                sum += col_oc[kernel * input_volume + i];
                            }
                        }
                    }
                }
                // output is contiguous (checked above); use the linear layout to
                // keep the write coalesced with the spatial-fastest work order.
                // Use the captured host pointer (never dereference `output` in device code).
                ValueT* destination = reinterpret_cast<ValueT*>(output_base);
                destination[(batch * desc.output_channels + oc) * output_volume + spatial] =
                    static_cast<ValueT>(sum);
            });
    });
    return true;
}

} // namespace ggml_ops_ext::sycl
