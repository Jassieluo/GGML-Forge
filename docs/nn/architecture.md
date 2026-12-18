# NN Architecture

`nn` is the reusable composition layer above `tensor`/`ops` and below the
category providers. It owns no model-category policy and no backend kernels.

- `core/` — `Module`, `Parameter`, `Sequential`, `ModuleDict`, and the
  C++23 reflection used to discover module fields.
- `functional/` — stateless builders over `tensor::Tensor`: linear, activation,
  attention, convolution, normalization, pooling, padding, interpolation,
  elementwise, positional.
- `layers/` — reusable stateful layers: Linear, Embedding, Conv/ConvTranspose
  1D–3D, normalization, activations, feed-forward, attention, transformer
  blocks, recurrent cells.
- `cache/kv_cache.h` — backend-resident K/V cache and attention builders.
- `diffusion/flow_matching.h` — host-side timestep/schedule/ODE helpers.

```text
provider model -> nn::layers -> nn::functional -> tensor / ops -> GGML
```

Modules build graph nodes and return `tensor::Tensor`; they never execute
eagerly. `tensor::Context` owns graph metadata, the backend pointer, and the
compute policy; `runtime::Executor` builds and runs the graph.

`nn::Module` is an empty, copy-deleted base class (no virtual functions, no
data members). Aggregate modules have their fields discovered automatically by
C++23 reflection; classes with custom constructors opt in with
`NN_MODULE(...)`. Parameter and child-module field names form canonical dot
paths used by schemas, loaders, and state dictionaries.

Execution state that must persist across calls (KV cache) lives in its own
objects, never in a `tensor::Context` or a process-global cache.
