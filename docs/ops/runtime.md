# Ops Runtime Architecture

```text
nn/model -> op contract -> virtual GGML node -> kernel dispatcher -> backend kernel
```

## Contracts and dispatch

An op contract owns parameter encoding, validation, weight-layout interpretation,
and output-shape inference. Backend capability checks do not redefine those
rules. `ops_request` carries device, op id, source tensors, encoded parameters,
and an optional output tensor, so graph-time probes validate output dtype and
shape while pre-build capability queries may omit the output.

Each backend registers named kernels with a priority, probe, and execute
function. Registration publishes an immutable registry snapshot atomically: a
per-backend, per-op-id candidate index sorted by priority. Dispatch reads the
snapshot without a lock and looks candidates up by virtual op id instead of
scanning the whole kernel table. Kernel execution receives an
`ops_execution_context`; streams, scratch memory, and thread counts belong to
the backend instance or execution lane, never a process-global kernel cache.

Public graph builders validate input, probe the selected backend, create the
output, store encoded parameters, and apply the documented fallback policy.
Encoded parameters must fit the 64-byte `ggml_tensor::op_params` limit and use
fixed-width fields.

## Quantization

Quantization distinguishes storage, compute, and accumulation types. ConvND
storage support on CPU, CUDA, and SYCL includes Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, and MXFP4. Activations remain
F32/F16 (BF16 on selected CPU/CUDA paths) and accumulation-sensitive paths use
F32.

ConvND accepts channel-row and flattened-row storage. Channel rows keep one
input-channel row per kernel position; flattened rows keep the complete
`kernel_volume * channels` receptive field in one row. Backends consume both
layouts directly without constructing an im2col activation matrix.

Quantized rows must satisfy their format block size (32 for Q4_0/Q4_1/Q5_0/
Q5_1/Q8_0/IQ4_NL/MXFP4; 256 for K-quants and IQ4_XS). A preferred format that
does not fit falls back through compatible Q formats and finally F16. Full
model loading keeps packed convolution tensors in their GGUF storage type and
layout; no backend retains a complete F16/F32 copy of a compressed weight.

CPU quantized pointwise convolution decodes only a bounded 32-row weight tile
per step. CUDA and SYCL decode blocks inside device kernels. On CUDA,
F16-weight/F16-input forward convolution may use WMMA tiles (compute capability
7.0+) with F32 accumulation; quantized weights keep the direct kernel. For
ConvTranspose with unit dilation and stride > 1, all backends derive the valid
kernel phase from the output coordinate and iterate only congruent positions.

Batched Conv3D keeps logical five-dimensional geometry without changing
`GGML_MAX_DIMS`: the volume is flattened into one contiguous spatial dimension
and the contract carries width, height, depth, channels, groups, and batch.

See [quantization-audit.md](quantization-audit.md) for the measured quantized
path coverage, benchmarks, and the fixes applied.

## Backend notes

- **CPU** — F32 pointwise convolution uses the stored `[Cout,Cin] x [Cin,spatial]`
  layout through the thread-local BLAS/MKL utility. Quantized pointwise
  ConvTranspose decodes input-channel tiles and accumulates without col2im.
  Thread count is backend-instance state
  (`ggml_backend_cpu_set_n_threads`, `ggml_ops_ext_cpu_set_n_threads`); custom
  CPU parallel regions use the same copy-on-write value.
- **CUDA** — streams are backend-owned; temporary allocations are
  stream-ordered. Large forward convolution tiles share generated input tiles
  and decoded weight tiles in shared memory; small/grouped paths avoid
  synchronization. No `cudaDeviceSynchronize` inside operators.
- **SYCL** — Windows presets compile upstream GGML and Forge kernels ahead of
  time for the configured `GGML_SYCL_DEVICE_ARCH` through `spir64_gen`;
  generic SPIR-V fallback is rejected. The preset sets
  `FORGE_SYCL_AOT_LINK_JOBS=20` and `FORGE_SYCL_DEVICE_CODE_SPLIT=off` so the
  upstream `ggml-sycl.dll` image is unaffected when a Forge kernel relinks.
  Operators submit asynchronously and synchronize only at graph or transfer
  boundaries.

## Concurrency

The kernel registry is process-wide; every registration atomically publishes a
new immutable snapshot shared by all runtimes. The ops runtime has no
process-global prepared-weight cache; model-specific immutable transforms
belong to the model instance. `ops_backend_graph_compute` assigns an execution
lane to each backend instance: sessions sharing one backend are serialized for
the whole graph, while distinct backend instances and heterogeneous devices
remain concurrent. Custom kernel dispatch reuses the same recursive lane; when
the calling thread already holds it (the normal graph-compute path), nested
vtable adapters do not relock it.

## Development build and validation

The Windows CUDA/SYCL/CPU preset has a focused Ops development companion:

```powershell
cmake --build --preset x64-windows-cuda-sycl-cpu-dl-release-f16-ops-dev
ctest --preset x64-windows-cuda-sycl-cpu-dl-release-f16-ops-dev
```

The build preset targets `forge-ops-dev` (Forge Ops backend libraries and Ops
tests; no provider apps, UI, tools, or examples). The regular full build preset
remains the validation path after changing GGML, the compiler/AOT target,
shared ABI configuration, or project-wide CMake structure.

Focused correctness and benchmark entry points:

- `test_ops_quantized_conv --benchmark [CPU|CUDA0|SYCL0]` — large-channel
  Conv/ConvTranspose and small-group ConvTranspose timings.
- `test_conv_nd [--benchmark] [CPU|CUDA0|SYCL0]` — 2D/3D forward/transpose,
  asymmetric padding, output padding, groups, batches, and common Q/K formats.
- `test_pool_nd`, `test_adaptive_pool_nd`, `test_pad_nd`, `test_resize_nd` —
  every available Forge backend against host references.
- `test_ops_foundation` — affine RMSNorm, axis-aware L2 normalization, gated
  activation composition.

Absolute thresholds are intentionally not hard-coded because one binary targets
heterogeneous devices; compare named cases against per-device baselines.
