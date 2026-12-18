# Ops public API reference

## Architecture boundary

Forge Ops has four layers:

```text
public ggml_ops_* wrapper
        -> semantic contract and encoded parameters
        -> virtual GGML node and capability probe
        -> CPU / CUDA / SYCL registered kernel
```

The public surface is split into focused headers under `include/ops/`:
`builders.h` (the `ggml_ops_*` graph builders), `kernel.h` (kernel
registration, probing, dispatch, and hook lifecycle), `virtual_ops.h` (virtual
op ids and node helpers), `validation.h` (contract validation routing used by
backend probes), `params.h` (node parameter structs and `ops_extract_*`
accessors), and `types.h` (shared request/status types). `ops.h` is the
umbrella header that includes all of them. Contracts live under
`include/ops/contracts/`; kernels live under `src/ops/ops-cpu`, `ops-cuda`, and
`ops-sycl`.

Native GGML remains the preferred implementation for MatMul/Linear, RoPE,
ordinary Softmax, elementwise arithmetic, and other mature primitives. Forge
Ops covers missing semantics, fused operations, quantized direct kernels, and
cases where a native composition would create unacceptable intermediate memory.

See [usage.md](usage.md) for the hook acquire/release lifecycle and examples.
Register backend kernels before acquiring the hook; there is no automatic CPU
fallback.

## Capability and dispatch API

| API | Meaning |
| --- | --- |
| `ggml_ops_backend_supports_op` | Graph-build query from source tensors and optional encoded parameters. |
| `probe_ops_kernel(device, ...)` | Query a concrete device without a backend instance. |
| `probe_ops_kernel(ops_request)` | Full probe; validates the output tensor and reports workspace bytes/reason. |
| `register_ops_backend` | Cold-path registration of a backend prefix and kernel table. |
| `execute_ops_kernel` | Execute one virtual node on a backend (normally called by the bridge hook). |
| `ops_new_virtual_node` | Create a virtual node after semantic and capability checks. |
| `ops_backend_graph_compute` | Execute a graph with Forge lane serialization. |

`ops_request` carries device, op id, sources, encoded parameters, and an
optional output tensor. A probe without an output validates only what is known
at construction time; execution probes also validate output shape and dtype.
`ops_probe_result` reports `supported`, optional `workspace_bytes`, and a
diagnostic `reason`. Dispatch selects the highest-priority compatible kernel.

## Public operator inventory

Forge exposes 53 `ggml_ops_*` graph builders (plus the capability query above).

### Indexing

| Function | Semantics |
| --- | --- |
| `ggml_ops_embedding` | Shared 2D embedding table with up to three I32 index dimensions; returns `[embedding_width, ...index_shape]`. Uses native GGML GET_ROWS kernels and accepts floating or compatible quantized rows. |

### Attention, cache, sampling

| Function | Semantics |
| --- | --- |
| `ggml_ops_attention` | Unified MHA/GQA attention with optional bias, weight output, sliding window, runtime valid length, and dependency. |
| `ggml_ops_kv_cache_update` | In-place logical K/V cache update for F32/F16/Q4_0/Q8_0 cache storage. |
| `ggml_ops_relative_pe_keys` | Relative-position key score contribution. |
| `ggml_ops_relative_pe_values` | Relative-position value contribution. |
| `ggml_ops_sample_dist` | Fused temperature softmax + top-k/top-p sampling over one logits row (host-supplied uniform, I32 `[1]` result). |
| `ggml_ops_pos_encoding` | Adds sinusoidal positional encoding with an optional runtime offset. |

Attention routing is capability-based: native GGML FlashAttention → Forge
streaming/fused attention → native MatMul/Softmax composition. FlashAttention
is used only when its semantics match (generic per-head bias, requested weights,
runtime valid length, and cache dependency may require the Forge path). No GPU
model name is part of routing.

### Convolution

| Functions | Semantics |
| --- | --- |
| `ggml_ops_conv_1d`, `ggml_ops_conv_transpose_1d` | 1D grouped/depthwise convolution and transpose. |
| `ggml_ops_conv_2d`, `ggml_ops_conv_transpose_2d` | 2D direct convolution with per-axis geometry and transpose output padding. |
| `ggml_ops_conv_3d`, `ggml_ops_conv_transpose_3d` | Packed 3D convolution; logical W/H/D is carried by the config. |

ConvND supports stride, asymmetric padding, dilation, groups, bias,
channel-row and flattened-row weight layouts, and backend-supported quantized
storage. Conv2D uses `[W,H,C,N]`; packed Conv3D uses `[W*H*D,C,N]` because GGML
has four physical dimensions.

### Pooling, padding, resize

| Functions | Semantics |
| --- | --- |
| `ggml_ops_pool_1d/2d/3d` | Max or average pool; kernel, stride, dilation, asymmetric padding, ceil mode, average padding policy. |
| `ggml_ops_adaptive_pool_1d/2d/3d` | Adaptive max or average pool to explicit output sizes (PyTorch uneven-window semantics). |
| `ggml_ops_pad_1d/2d/3d` | Constant, reflect, replicate, or circular padding. |
| `ggml_ops_resize_1d/2d/3d` | Nearest or N-linear resize, including `align_corners`. |

These kernels map output coordinates directly and allocate no im2col or
index/weight workspace. 3D variants use the same packed spatial convention as
Conv3D.

### Normalization

| Function | Implementation |
| --- | --- |
| `ggml_ops_layer_norm`, `ggml_ops_instance_norm` | Forge fused CPU/CUDA/SYCL kernels. |
| `ggml_ops_ada_ln` | Forge kernel with native GGML composition fallback. |
| `ggml_ops_fused_norm_act` | LayerNorm + optional residual + activation (SiLU/GELU/ReLU/identity) in one node. |
| `ggml_ops_rms_norm` | Native GGML RMSNorm plus optional affine multiplication. |
| `ggml_ops_group_norm` | Native GGML GroupNorm plus optional affine terms. |
| `ggml_ops_l2_normalize` | Axis-aware native GGML composition. |

### Activation and fused blocks

| Function | Semantics |
| --- | --- |
| `ggml_ops_mish`, `ggml_ops_double_swish` | Activations. |
| `ggml_ops_glu` | Sigmoid GLU with composition fallback. |
| `ggml_ops_gated_activation` | SwiGLU, GeGLU, ReGLU, or identity gate on a selected axis. |
| `ggml_ops_gated_tanh_sigmoid` | Fused tanh/sigmoid gating. |
| `ggml_ops_snake`, `ggml_ops_snake_beta` | Periodic audio activations. |
| `ggml_ops_alias_free_activation` | Fused depthwise 2x up-filter, SnakeBeta, and 2x down-filter. |

### Spectral, sequence, recurrent

| Function | Semantics |
| --- | --- |
| `ggml_ops_stft`, `ggml_ops_istft` | Windowed real STFT/iSTFT on F32 `[samples, batch]`; complex spectra use two F32 planes (`[bins, frames, 2, batch]`); no implicit center padding; iSTFT applies NOLA normalization. |
| `ggml_ops_fft` | Batched 1-D complex FFT along dim 0; inverse includes `1/n` scaling. |
| `ggml_ops_complex_abs` | Magnitude (or power, when `squared`) of a complex-plane tensor. |
| `ggml_ops_length_regulate` | Duration-based frame expansion: repeats each frame by its I32 duration. |
| `ggml_ops_gru`, `ggml_ops_lstm` | Sequence-level fused recurrent cells; one node runs the whole sequence, gate order matches `torch.nn.GRU` / `torch.nn.LSTM`. |

### Reductions, comparison, selection

| Function | Semantics |
| --- | --- |
| `ggml_ops_reduce_nd` | Arbitrary-axis sum/mean/max/min/product/variance/std/logsumexp via an axis mask. |
| `ggml_ops_arg_reduce_nd` | Arbitrary-axis argmax/argmin. |
| `ggml_ops_compare` | Same-shape comparison returning I32 (`equal`, `not_equal`, `less`, `less_equal`, `greater`, `greater_equal`). |
| `ggml_ops_logical` | Logical and/or/xor/not on I32 tensors. |
| `ggml_ops_where` | Select between two same-shape tensors by an I32 condition. |
| `ggml_ops_grid_sample_2d` | 2D grid sampling: nearest/bilinear, zeros/border/reflection padding, `align_corners`. |

## Configuration contracts

Public geometry structs live in contract headers:

- `ops_conv_nd_config`;
- `ops_pool_nd_config`, `ops_adaptive_pool_nd_config`;
- `ops_pad_nd_config`;
- `ops_resize_nd_config`;
- `ops_reduce_nd_config`, `ops_arg_reduce_nd_config`;
- `ops_grid_sample_2d_config`.

Public configs use readable 32-bit fields. Wrappers validate and encode them
into compact parameter structs stored in `ggml_tensor::op_params`; encoded
structs must fit the 64-byte GGML limit. Backends decode the same struct and
must not reinterpret public configs or infer geometry independently.

## Types and quantization

`ops_quantization_desc` separates storage, compute, accumulation type, block
size, quantization scheme, axis, and weight layout. Use
`ops_describe_quantization` rather than switching on tensor names.

Exact support is backend- and operator-specific; capability probes are the
authority. Main policy: activations are F32/F16 (BF16 on selected CPU/CUDA
paths); normalization and accumulation-sensitive reductions use F32
accumulation; Conv/ConvTranspose consume supported low-bit weights directly
without a complete F16/F32 expansion; quantized rows must satisfy their GGML
block size; unsupported storage is an explicit unsupported result, not hidden
conversion or CPU transfer.

See [runtime.md](runtime.md) and [NN quantization](../nn/quantization.md).

## Return values and errors

Public graph builders return `nullptr` when inputs/configuration are invalid or
the selected backend has no compatible direct kernel and no semantic fallback.
Callers must check before graph expansion.

Kernel execution uses `ops_status`: `success`, `not_handled`,
`invalid_request`, `unsupported`, `execution_failed`.

Backend kernels submit work to the backend stream/queue and avoid unnecessary
device-wide waits; synchronization belongs at graph, transfer, or application
boundaries.
