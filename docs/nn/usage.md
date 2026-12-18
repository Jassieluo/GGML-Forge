# Using NN

Include `nn/nn.h` for the complete public NN surface, or individual headers
when a smaller dependency boundary is preferred. See
[api.md](api.md) for the reference and [tensor/README.md](../tensor/README.md)
for shape conventions.

## Build and execute a graph

```cpp
#include "nn/nn.h"
#include "runtime/executor.h"
#include "runtime/graph.h"

tensor::Context ctx(backend);
nn::Linear projection(4, 8);

projection.weight.bind(ctx.constant<float>("projection.weight", {4, 8}, w));
projection.bias.bind(ctx.constant<float>("projection.bias", {8}, b));

tensor::Tensor x = ctx.input<float>("x", {2, 4});
tensor::Tensor y = projection(x).silu();

runtime::Executor executor(backend);
runtime::Graph graph = executor.build(ctx, y);

graph.set_input(x, std::vector<float>{/* 8 values */});
graph.run();
std::vector<float> out = graph.read_output<float>(y);
```

The `tensor::Context` owns graph metadata, the backend pointer, and the compute
policy. `runtime::Executor` builds a `runtime::Graph` from one or more outputs;
`set_input`, `run`, and `read_output` execute and read it. For repeated calls
with static shapes, build with `BuildOptions{.persistent = true}` (see
[runtime/README.md](../runtime/README.md)).

## Define modules

Aggregate modules derive from `nn::Module` and implement `forward`; their
fields are discovered by C++23 reflection. Classes with custom constructors
use `NN_MODULE(...)` instead.

```cpp
struct Block final : public nn::Module {
    nn::Linear projection{4, 4};
    nn::LayerNorm norm{nn::LayerNormOptions{.normalized_dim = 4}};
    nn::SiLU act;

    tensor::Tensor forward(const tensor::Tensor& x) {
        return act(norm(projection(x)));
    }
};
```

Field names become canonical parameter paths: `projection.weight`,
`projection.bias`, `norm.gamma`, `norm.beta`. Use `nn::Sequential`,
`nn::ModuleDict<T>`, `std::vector<Block>`, or `std::optional` for dynamic
collections. Construct the final module tree before loading weights.

## Load weights

```cpp
#include "io/gguf.h"
#include "io/load.h"

Block model;
io::GGUFSource source(path);
io::LoadResult loaded = io::load_into(model, source, backend);
if (!loaded) {
    throw std::runtime_error(loaded.error);
}
```

`load_into` validates missing, unexpected, duplicate, shape-mismatched, and
unsupported-storage parameters before attaching the `StateDict` to the module.
Use `model.schema()` (or `io::ModelSchema::from(model)`) to inspect the
expected paths, logical shapes, and storage capabilities before conversion.
For a custom artifact format implement `io::Source`; see
[runtime/README.md](../runtime/README.md).

## Boundaries

- Model-category and provider decisions (tokenizers, version policy, pipeline
  layout) do not belong in NN modules.
- `forward` builds graph nodes only; persistent mutable state such as
  `nn::KVCache` is a separate runtime object.
- Prefer `nn::functional` and `nn::Module` over direct `ggml_ops_*` calls; add
  an operator only when GGML cannot express the semantics efficiently.
