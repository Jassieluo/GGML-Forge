# Using Ops

Custom operations are exposed through `include/ops/builders.h` (or the
`include/ops/ops.h` umbrella header). Most model code should use the
corresponding `nn::functional` / `nn::layers` wrapper, which operates on
`tensor::Tensor` and takes its context from the operands. Direct `ggml_ops_*`
calls are intended for lower-level graph construction and backend work.

## Runtime lifecycle

Backend libraries register their kernels when loaded. A standalone Ops runtime
must keep the Forge bridge installed while custom graphs execute:

```cpp
ggml_ops_ext::acquire_ops_hook();

ggml_tensor* output = ggml_ops_mish(context, input, backend);
if (!output) {
    // The concrete backend, dtype, or shape is unsupported.
}

ggml_cgraph* graph = ggml_new_graph_custom(context, GGML_DEFAULT_GRAPH_SIZE, false);
ggml_build_forward_expand(graph, output);
ggml_status status = ggml_ops_ext::ops_backend_graph_compute(backend, graph);

ggml_ops_ext::release_ops_hook();
```

Every successful acquire must have a matching release. Higher-level category
runtimes manage this lifetime themselves.

## Capability checks

Use `ggml_ops_backend_supports_op` before creating a node when only source
tensors and encoded parameters are known. Use `probe_ops_kernel` with an
`ops_request` when the output tensor is available and its dtype and shape must
also be validated. Unsupported quantization, layout, dtype, or shape is an
explicit failure; callers must not assume silent CPU fallback.

CPU thread count is backend-instance state and can be configured with
`ggml_ops_ext_cpu_set_n_threads`. Distinct backend instances have independent
execution lanes; sessions sharing one backend instance serialize whole-graph
execution.

## Tensor-level wrappers

`nn::functional` is the preferred entry point. It validates inputs, takes the
context from the tensor, and returns a `tensor::Tensor`:

```cpp
tensor::Context ctx(backend);
tensor::Tensor x = ctx.constant<float>("x", {width, height, channels, batch}, data);

ggml_ops_ext::ops_pool_nd_config config;
config.spatial_dims = 2;
config.input_size[0] = width;
config.input_size[1] = height;
config.kernel_size[0] = config.kernel_size[1] = 3;
config.stride[0] = config.stride[1] = 2;

tensor::Tensor y = nn::functional::max_pool2d(x, config);
```

Use `ctx.use_backend(target)` (or `Context::BackendGuard`) to route graph-time
capability checks to another backend; the context's `compute_policy()` supplies
numeric policy.

## Inference convolution family

`ggml_ops_conv_1d`, `ggml_ops_conv_transpose_1d`, `ggml_ops_conv_2d`,
`ggml_ops_conv_transpose_2d`, `ggml_ops_conv_3d`, and
`ggml_ops_conv_transpose_3d` cover stride, per-side padding, dilation, groups,
depthwise grouping, optional bias, and transposed-convolution output padding.

New ConvND weights use channel-row storage:

```text
ConvND:          [input_channels/groups, kernel_volume, output_channels]
ConvTransposeND: [output_channels/groups, kernel_volume, input_channels]
```

Conv2D activations use `[width, height, channels, batch]`. Batched Conv3D has
five logical dimensions, while GGML tensors have four physical dimensions, so
its public physical representation is `[width*height*depth, channels, batch]`;
`ops_conv_nd_config::input_size` preserves the logical spatial geometry.

```cpp
ggml_ops_ext::ops_conv_nd_config config;
config.spatial_dims = 3;
config.input_size[0] = width;
config.input_size[1] = height;
config.input_size[2] = depth;
config.kernel_size[0] = config.kernel_size[1] = config.kernel_size[2] = 3;

ggml_tensor* output = ggml_ops_conv_3d(
    context, weight, packed_input, config, backend, bias);
```

`nn::Conv2d`, `nn::ConvTranspose2d`, `nn::Conv3d`, and `nn::ConvTranspose3d`
accept the corresponding parameter layouts. `nn::Conv2d` detects channel-row
and flattened-row storage and sends both through direct ConvND kernels.

## Pooling, padding, resize

`ggml_ops_pool_1d/2d/3d` (plus adaptive variants) support per-axis kernel size,
stride, dilation, asymmetric padding, ceil mode, and the AvgPool
`count_include_pad` policy. Pool2D uses `[width,height,channels,batch]`; Pool3D
uses the same packed convention as Conv3D. `ggml_ops_pad_1d/2d/3d` support
constant, reflect, replicate, and circular modes. `ggml_ops_resize_1d/2d/3d`
support nearest and N-linear interpolation with `align_corners`.

These kernels map output coordinates directly and allocate no im2col or other
activation-sized workspace. Reflect padding requires each side to be smaller
than the corresponding input dimension.

```cpp
ggml_ops_ext::ops_pad_nd_config pad;
pad.spatial_dims = 2;
pad.input_size[0] = width;
pad.input_size[1] = height;
pad.padding_before[0] = 1;
pad.padding_after[0] = 2;
pad.mode = ggml_ops_ext::ops_pad_mode::reflect;

tensor::Tensor padded = nn::functional::pad2d(input, pad);
```

## Foundational and fused operators

Use native GGML nodes where GGML already has the correct primitive: affine
RMSNorm, affine GroupNorm, axis-aware L2 normalization, SwiGLU/GeGLU/ReGLU
through the generic gated activation. Forge adds fused kernels where useful:
`ggml_ops_layer_norm`, `ggml_ops_instance_norm`, `ggml_ops_ada_ln`,
`ggml_ops_fused_norm_act`, `ggml_ops_alias_free_activation`,
`ggml_ops_gated_tanh_sigmoid`, `ggml_ops_snake`, and `ggml_ops_snake_beta`.

## Other families

- **Attention / cache / sampling** — `ggml_ops_attention`, `ggml_ops_kv_cache_update`,
  relative-position keys/values, `ggml_ops_pos_encoding`, `ggml_ops_sample_dist`.
- **Spectral** — `ggml_ops_stft`, `ggml_ops_istft`, `ggml_ops_fft`,
  `ggml_ops_complex_abs`; complex data uses two F32 planes (`dim2: 0=real, 1=imag`).
- **Recurrent / sequence** — `ggml_ops_gru`, `ggml_ops_lstm`,
  `ggml_ops_length_regulate`.
- **Reduction / selection** — `ggml_ops_reduce_nd`, `ggml_ops_arg_reduce_nd`,
  `ggml_ops_compare`, `ggml_ops_logical`, `ggml_ops_where`,
  `ggml_ops_grid_sample_2d`.

See [api.md](api.md) for the full inventory and [extending.md](extending.md) for
the contract and kernel workflow.
