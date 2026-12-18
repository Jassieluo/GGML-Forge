# Tensor and Context

`tensor/context.h` and `tensor/tensor.h` define the typed graph-construction
surface used by NN, runtime, and IO. Builders return `tensor::Tensor` values
instead of raw `ggml_tensor*`; the owning `tensor::Context` is carried
implicitly.

## Shape convention

- `tensor::Shape` is in **logical order**: dimension 0 is the outermost
  dimension, as in PyTorch. GGML's reversed `ne` order is an internal detail;
  `Tensor::shape()` and `Tensor::size()` always return the logical order.
  Layer and parameter schemas declare their own logical shapes (for example
  `nn::Linear::weight` is `{in_features, out_features}`).
- `as_ggml_1d/2d/3d/4d/nd()` expose the raw handle reshaped to the requested
  GGML rank. `raw()` is the unmodified node.
- `tensor::Layout` records a logical view over permuted storage for loaded
  weights (`Layout::identity()`, `Layout::permuted({...})`); NN parameters
  keep logical shape, layout, and storage type separate.
- `Context::type_of<T>()` maps `float`, `double`, `ggml_fp16_t`, `int8_t`,
  `int16_t`, `int32_t`, and `int64_t` to GGML types.

## Context

A `tensor::Context` owns graph metadata (slabs grow automatically), the
backend pointer, the `runtime::ComputePolicy`, staged constant data, and input
records.

| API | Purpose |
| --- | --- |
| `Context(backend = nullptr, policy = default_policy())` | Create a context bound to one backend. |
| `empty<T>(name, shape)` | Uninitialized tensor node. |
| `input<T>(name, shape)` | Graph input; bind values with `Graph::set_input` before `run()`. |
| `constant<T>(name, shape, data)` | Copy host data into context-owned staging. Accepts pointer + count, `std::span`, or `std::vector`. |
| `zeros<T>`, `ones<T>`, `full<T>(name, shape, value)`, `arange<T>(name, [start,] end [, step])` | Filled constants. |
| `wrap(raw)` / `wrap(raw, shape)` | Adopt an existing `ggml_tensor*`. |
| `backend()`, `use_backend(target)`, `compute_policy()` | Read or temporarily override graph-time routing; `use_backend` returns an RAII `BackendGuard`. |
| `pin_backend(raw, target)` | Pin a node to a backend during multi-backend scheduling. |
| `reset()` | Drop all tensors and constants; the context can be reused. |

`empty_like`, `zeros_like`, `ones_like`, and `full_like<T>` create a tensor on
the same context as a reference tensor (or an explicit `Context*`).

## Tensor

`tensor::Tensor` is a lightweight value handle: raw node, logical shape, and a
weak reference to its `Context`. Every builder checks that operands share one
context.

- **Metadata**: `defined()`, `raw()`, `ctx()`, `shape()` / `size()`, `ndim()`,
  `size(dim)`, `numel()`, `dtype()`, `nbytes()`, `is_contiguous()`.
- **Views and layout**: `contiguous()`, `clone()`, `reshape`, `view`,
  `unsqueeze`, `squeeze`, `flatten`, `unflatten`, `transpose`, `t`, `mT`,
  `movedim`, `permute`, `expand`, `expand_as`, `repeat`, `pin`.
- **Indexing**: `slice(dim, start, end, step)`, `narrow`, `select`,
  `index_select`, `chunk`, `split`, `unbind`, `roll`, `flip`, `cat`, `stack`.
- **Math**: `silu`, `gelu`, `gelu_erf`, `gelu_quick`, `relu`, `leaky_relu`,
  `elu`, `sigmoid`, `tanh`, `neg`, `exp`, `log`, `log1p`, `sin`, `cos`,
  `sqrt`, `rsqrt`, `square`, `pow`, `abs`, `round`, `floor`, `ceil`, `sign`,
  `clamp*`, `cast` / `to`, `softmax`, `log_softmax`.
- **Reductions**: `sum`, `mean`, `var`, `std`, `argmax`, `cumsum` (whole
  tensor or one dimension with optional `keepdim`).
- **Products**: `matmul` (1D/2D/batched) and `bmm`.
- **Operators**: `+ - * /` with a tensor or float scalar; left scalar forms of
  `-` and `/` are provided.

Misuse — shape mismatch, mixed contexts, an invalid axis, a missing context —
throws `std::invalid_argument` / `std::logic_error` (or `std::out_of_range`).

## Build and run

```cpp
#include "tensor/context.h"
#include "runtime/executor.h"
#include "runtime/graph.h"

tensor::Context ctx(backend);
tensor::Tensor x = ctx.input<float>("x", {2, 4});
tensor::Tensor w = ctx.constant<float>("w", {4, 3}, weights);
tensor::Tensor y = (x.matmul(w) + 1.0f).silu();

runtime::Executor executor(backend);
runtime::Graph graph = executor.build(ctx, y);
graph.set_input(x, std::vector<float>{/* 8 values */});
graph.run();
std::vector<float> out = graph.read_output<float>(y);
```

Lifetime: the backend outlives the context and executor; the context owns the
tensors built from it. A `runtime::Graph` holds its own reference to the
context storage, so a context may go out of scope after `build` (this is what
`BuildOptions::persistent` relies on) — do not call tensor operations on those
tensors afterwards (`ctx()` becomes null), only `Graph::set_input` /
`read_output`. See [runtime/README.md](../runtime/README.md) for `Executor`,
`Graph`, workspaces, and multi-backend scheduling.
