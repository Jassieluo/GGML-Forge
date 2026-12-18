# Extending NN

## Where the code belongs

| Requirement | Location |
| --- | --- |
| Stateless composition of tensor/ops/GGML calls | `include/nn/functional/`, `src/nn/functional/` |
| Reusable object with parameters or child modules | `include/nn/layers/`, `src/nn/layers/` |
| Mutable reusable execution state | `include/nn/cache/` or a dedicated runtime object |
| New tensor-level operation | `include/tensor/tensor.h`, `src/tensor/tensor.cpp` |
| New fused semantics or backend kernel | Add/extend Ops first, then expose through NN |
| Artifact parsing, schema, weight binding | `include/io/`, `src/io/` |
| Model-version, provider, tokenizer, pipeline policy | The provider, not NN |

Do not create a Forge virtual operator merely to rename an existing GGML
primitive; a small `nn::functional` wrapper is enough. Embedding is an example
of a public NN wrapper that keeps native GET_ROWS kernels.

## Add a functional builder

1. Declare `tensor::Tensor name(const tensor::Tensor&, ...)` in the relevant
   header under `include/nn/functional/`.
2. Implement it under `src/nn/functional/`.
3. Take the context from an operand with `tensor::require_context(x)` (or
   `tensor::require_same_context(a, b, ...)`); pass `ctx.native_handle()`,
   `ctx.backend()`, and `ctx.compute_policy()` to raw builders.
4. Validate shapes and throw a clear `std::invalid_argument` on misuse.
5. Return `tensor::Tensor::from_ggml(ctx, raw[, shape])`. It infers the logical
   shape from the GGML node, or accepts an explicit shape whose element count
   must match.
6. Add the source file to `src/nn/CMakeLists.txt`; export the header from
   `include/nn/nn.h` when it is general-purpose.
7. Add a test under `tests/nn/`.

```cpp
// include/nn/functional/example.h
namespace nn::functional {
tensor::Tensor example(const tensor::Tensor& x);
}

// src/nn/functional/example.cpp
#include "nn/functional/example.h"

namespace nn::functional {
tensor::Tensor example(const tensor::Tensor& x) {
    tensor::Context& ctx = tensor::require_context(x);
    ggml_tensor* out = ggml_sqr(ctx.native_handle(), x.raw());
    return tensor::Tensor::from_ggml(ctx, out);
}
}
```

Raw helpers that need a backend or policy live in a `detail` namespace (see
`nn::functional::detail::linear`); the public `tensor::Tensor` overload is the
only surface model code should call. Backend kernel details, streams, and
device-name checks do not belong in NN.

## Add a stateful layer

Derive from `nn::Module`, expose parameters and child modules as fields, and
implement `forward` through functional builders. Aggregate modules need no
macro; classes with user-defined constructors use `NN_MODULE(...)`.

```cpp
class AffineActivation final : public nn::Module {
public:
    nn::Parameter weight = nn::Parameter::required(
        std::nullopt, nn::Parameter::Usage::linear_weight);
    nn::Parameter bias = nn::Parameter::optional(
        std::nullopt, nn::Parameter::Usage::bias);

    NN_MODULE(weight, bias)

    tensor::Tensor forward(const tensor::Tensor& x) {
        tensor::Context& ctx = tensor::require_context(x);
        ggml_tensor* out = functional::detail::linear(
            ctx.native_handle(), x.raw(), weight.tensor(), bias.local_tensor(),
            resolve_backend(ctx), ctx.compute_policy());
        if (!out) throw std::runtime_error("AffineActivation::forward returned nullptr");
        return tensor::Tensor::from_ggml(ctx, out, x.shape());
    }
};
```

Rules:

- Field names form canonical parameter paths (`layers.0.attn.q_proj.weight`).
  They must match the converter and GGUF tensor names.
- Use `local_tensor()` for optional parameters; `tensor()` resolves required
  and tied parameters and throws when unbound.
- Pick the most specific `Parameter::Usage`; never mark convolution or
  embedding weights as `generic` merely to bypass loader validation.
- Fields may be `nn::Parameter`, child `nn::Module`s, `std::optional`,
  `unique_ptr`/`shared_ptr`, `std::vector`, `std::array`, or string-keyed maps.
- Modules are non-copyable and movable; do not store registered fields in
  containers that invalidate their addresses.
- `forward` builds graph nodes only. Persistent mutable buffers belong in
  runtime objects (such as `nn::KVCache`), not in a context or global.

## Dynamic module structures

`nn::Sequential` chains steps (`add<T>(name, args...)`,
`emplace_back<T>(args...)`, or a `std::function<tensor::Tensor(tensor::Tensor)>`).
`nn::ModuleDict<T>` holds named variants (`emplace(name, args...)`, `at(name)`).
A `std::vector<Block>` field is visited by reflection with index paths
(`layers.0.*`). Construct the final module tree before loading weights.

## Parameter storage policy

Storage capability is defined by `ops_parameter_usage` and
`ops_storage_capability` in `include/ops/contracts/quantization.h`.

When a parameter family needs a distinct layout or type policy:

1. Add a semantic usage value; never key policy by tensor name.
2. Define accepted direct storage types and quantized layout.
3. Assign the usage in the NN layer.
4. Make the converter emit storage shape, logical shape, and layout metadata
   that satisfy the policy.
5. Add strict loader tests for accepted and rejected artifacts.

The loader never dequantizes or guesses layouts: an unsupported type must be
handled by conversion or by a backend kernel.

## Add a custom artifact source

Implement `io::Source` when weights are not GGUF: stable `TensorInfo` records,
unique lookup names, exact byte sizes, and bounded `read` behavior. Keep
format/version policy in the provider or converter; `io::load_into` sees only
a generic tensor source. See [runtime/README.md](../runtime/README.md).

## Tests and review checklist

Cover at minimum: canonical parameter paths and `ModelSchema`; required,
optional, tied, missing, extra, and duplicate parameters; logical/storage
shape and layout validation; graph output against a host reference; all
intended CPU/CUDA/SYCL routes; and borrowed/copied input lifetimes.

- Is the code in NN rather than a provider or backend for a concrete reason?
- Are parameter paths stable and converter-compatible?
- Are logical shape and storage layout kept separate?
- Are errors explicit and are unsupported paths rejected, not silently moved?
- Are backend/device-name branches absent from model and functional code?

For NN-only changes build the relevant test target, for example:

```powershell
cmake --build --preset x64-windows-cuda-sycl-cpu-dl-release-f16 --target test_nn_blocks
ctest --test-dir build-x64-windows-cuda-sycl-cpu-dl-release-f16 -R "^nn\\." --output-on-failure
```

Run an end-to-end provider test after changing a layer used by a real model.
