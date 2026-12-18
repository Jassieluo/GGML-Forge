# Runtime and IO

`runtime/` executes tensor graphs; `io/` turns model artifacts into validated,
backend-resident weights. Both sit directly on `tensor` and `ops`.

## Executor and Graph

`runtime::Executor` owns the graph allocator/workspace for one backend (or a
scheduler for several backends) and produces `runtime::Graph` objects from
`tensor::Tensor` outputs.

```cpp
#include "runtime/executor.h"
#include "runtime/graph.h"

runtime::Executor executor(backend);              // or Executor({gpu, cpu})
runtime::Graph graph = executor.build(ctx, y);    // single output
runtime::Graph multi = executor.build(ctx, {y1, y2});

graph.set_input(x, std::vector<float>{/* values */});
graph.run();
std::vector<float> out = graph.read_output<float>(y);
```

- `build(ctx, output(s), BuildOptions)` captures every node reachable from
  the outputs and allocates the graph. It throws on undefined outputs, an
  empty output list, or a moved-from context/executor.
- `BuildOptions { persistent = false, enable_pinned_staging = true }`.
  `persistent = true` gives the graph its own workspace and device buffers so
  repeated `run()` calls keep intermediates allocated (hot inference loops);
  one-shot builds reuse the executor's shared workspace. A persistent graph
  owns its context storage, so the `tensor::Context` may go out of scope after
  `build` as long as the returned `Graph` and its input/output tensors stay
  alive.
- `Graph::set_input(tensor, data)` accepts raw pointer + count, `std::span`, or
  `std::vector`; the element type and count must match the tensor.
- `Graph::read_output<T>(tensor)` (or the single-output overloads) returns a
  typed host vector; `raw_graph()`, `node_count()`, `graph_uid()`,
  `is_persistent()`, `outputs()`, `is_valid()` expose graph metadata.
- `Graph::reset()` frees graph resources; `run()` can be called repeatedly
  after inputs are updated.

### Workspaces and policy

- `runtime::Workspace` wraps `ggml_gallocr_t` for one backend buffer type;
  `reserve`, `alloc`, `buffer_size`, and `reset` mirror the allocator.
  Pass a `Workspace*` to `Executor` to share transient graph buffers between
  executors/models on the same backend. `WorkspacePool` caches one workspace
  per backend buffer type.
- `runtime::ComputePolicy` selects graph-time numeric policy:
  `activation_type` (F32 by default), `cast_f16_weights_on_cpu`,
  `cast_f16_inputs_on_cpu`, and `accumulation_precision`. Presets are
  `default_policy()`, `fast_cpu()`, `gpu_f16()`, and
  `for_backend(backend, prefer_f16_on_gpu)`.
- A multi-backend `Executor` uses `ggml_backend_sched`; use
  `tensor::Tensor::pin(target)` or `Context::pin_backend` to place nodes.

## Runtime C API

`include/runtime/runtime.h` is the C entry point used by category runtimes to
own machine policy:

- `ggml_runtime_params { device, n_threads, max_concurrency }` and
  `ggml_runtime_default_params()`.
- `ggml_runtime_create/free`, `ggml_runtime_get_device`,
  `ggml_runtime_get_thread_count`, `ggml_runtime_get_max_concurrency`.
- `ggml_runtime_set_component_policy(runtime, component, device, residency)`
  for per-component device/residency overrides
  (`GGML_RUNTIME_RESIDENCY_RESIDENT` or `GGML_RUNTIME_RESIDENCY_ON_DEMAND`).
- `ggml_runtime_get_last_error`, `ggml_runtime_clear_last_error`,
  `ggml_runtime_set_log_level` / `get_log_level`.

## Artifacts and loading

`io::Source` is the generic artifact abstraction: `size()`, `info(index)`,
`find(name)`, and a bounded `read(index, offset, destination, bytes)`.
`io::TensorInfo` carries the source name, storage type, storage shape, logical
shape, `tensor::Layout`, and byte size. `io::GGUFSource` implements the
interface for GGUF files and exposes `metadata_context()`;
`io::gguf_metadata.h` contains typed metadata readers.

`io::StateDict` owns the backend buffer allocated for loaded weights and maps
parameter paths to tensors (`find(path)`, `size()`, `allocation_count()`).
`io::ModelSchema` / `ParameterSchema` describe a module: path, logical shape,
required/optional presence, parameter usage, sensitivity, accepted direct
storage types, and quantized layout. `module.schema()` or
`ModelSchema::from(module)` produces a schema; `to_json()` is intended for
conversion tooling and diagnostics.

```cpp
io::GGUFSource source(path);
io::LoadResult loaded = io::load_into(model, source, backend);
if (!loaded) {
    throw std::runtime_error(loaded.error);
}
// loaded.state is attached to model; model's parameters are bound.
```

- `load_into(module, source, backend)` or a `BackendSelector` (per-path
  backend choice) validates and binds all module parameters. `LoadOptions`
  defaults to `strict = true`.
- Validation covers missing required parameters, unexpected source tensors,
  duplicate names, logical shape mismatch, and storage type/layout support
  (`Parameter::storage_capability()`). Optional parameters may be absent.
- `LoadResult` exposes `state`, `error`, `missing_keys`, `unexpected_keys`, and
  `shape_mismatches`; `operator bool` is true only on success.
- Loading never dequantizes or silently converts unsupported storage. If a
  backend cannot consume the stored type directly, conversion must pick
  another storage type or the operator must gain support.
- `io/fs.h` provides UTF-8 path helpers and whole-file read/write utilities.

See [NN quantization](../nn/quantization.md) for the storage/layout contract
and [Ops](../ops/README.md) for the operator side.
