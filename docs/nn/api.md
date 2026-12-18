# NN public API reference

Include `nn/nn.h` for the complete surface, or individual headers under
`include/nn/` for a narrower dependency. `nn::F` aliases `nn::functional`.

NN builders take and return `tensor::Tensor`; the owning `tensor::Context` is
taken from the operands. Shapes follow the logical PyTorch order described in
[tensor/README.md](../tensor/README.md). Builders only create graph nodes —
nothing runs until `runtime::Executor::build(...)` returns a `Graph` and
`Graph::run()` is called.

## Module

`nn::Module` is an empty base class (no virtual functions, no data members).
A module implements `forward(...) -> tensor::Tensor`; `operator()` forwards to
it. Fields of these types are discovered automatically:

- `nn::Parameter`;
- `nn::Module` subclasses;
- `std::optional`, `std::unique_ptr`, `std::shared_ptr`;
- `std::vector`, `std::array`, and `std::string`-keyed maps.

Aggregate modules need no macro. Classes with user-defined constructors use
`NN_MODULE(field1, field2, ...)` to expose their fields. Field names joined
with `.` are the canonical parameter paths (`layers.0.attn.q_proj.weight`).

Common members:

| API | Purpose |
| --- | --- |
| `for_each_parameter`, `find_parameter`, `parameter_count` | Walk or look up parameters by path. |
| `for_each_module`, `apply`, `for_each_buffer`, `find_buffer` | Walk the module tree and non-parameter buffers. |
| `schema()` | Return an `io::ModelSchema` describing every parameter. |
| `to(backend)`, `set_backend`, `backend`, `resolve_backend(ctx)` | Propagate or read the module backend. |
| `state_dict()`, `attach_state_dict(state)` | Owned loaded weight state (`std::shared_ptr<const io::StateDict>`). |
| `register_parameter`, `register_module`, `register_buffer` | Register fields held outside the reflected member list. |

Modules are non-copyable and movable; registered fields keep stable addresses.

## Parameter

`nn::Parameter` describes presence, logical shape, usage, and sensitivity
separately from the bound tensor.

```cpp
nn::Parameter weight = nn::Parameter::required(
    tensor::Shape{768, 768}, nn::Parameter::Usage::linear_weight);
nn::Parameter bias = nn::Parameter::optional(
    std::nullopt, nn::Parameter::Usage::bias);
```

- `required(shape, usage, sensitivity)` / `optional(...)`;
- `spec()`, `is_bound()`, `is_required()`, `is_tied()`, `sensitivity()`;
- `bind(ggml_tensor*)`, `bind(const tensor::Tensor&)`, `bind(tensor, shape, layout, owner)`;
- `tensor()` (resolves a tied parameter), `local_tensor()`, `clear()`;
- `tie(other)`, `resolve_tie()`;
- `logical_shape()`, `layout()`, `storage_type()`, `storage_capability()`,
  `supports_direct_storage(type)`.

`Parameter::Usage` is `ggml_ops_ext::ops_parameter_usage`: `generic`,
`opaque_storage`, `linear_weight`, `embedding_weight`, `conv1d_weight`,
`conv2d_weight`, `conv_transpose1d_weight`, `conv_transpose2d_weight`,
`conv3d_weight`, `conv_transpose3d_weight`, `bias`, `norm_affine`, `scalar`,
`relative_position`, `lookup_table`. It drives loader validation and the
accepted storage types/layout — see [quantization.md](quantization.md).

## Containers

- `nn::Sequential` — `add<T>(name, args...)`, `emplace_back<T>(args...)`, or
  `add(name, std::function<tensor::Tensor(tensor::Tensor)>)`; `forward` threads
  the tensor through every step. Also `size()`, `empty()`, `clear()`.
- `nn::ModuleDict<T>` — `emplace(name, args...)`, `at(name)`, `contains(name)`,
  `size()`, `empty()`, `clear()`. Names become path segments.
- `std::vector<Block>` fields work through reflection: indices become path
  segments (`layers.0.attn`).

## Functional API (`nn::functional` / `nn::F`)

| Header | Functions |
| --- | --- |
| `functional/linear.h` | `linear` |
| `functional/activation.h` | `mish`, `gated_tanh_sigmoid`, `alias_free_activation1d`, `swiglu`, `geglu`, `reglu` |
| `functional/attention.h` | `attention`, `causal_mask` |
| `functional/convolution.h` | `conv1d`, `conv_transpose1d`, `conv2d` |
| `functional/normalization.h` | `layer_norm`, `rms_norm`, `group_norm`, `l2_normalize` |
| `functional/pooling.h` | max/avg pool 1D–3D, adaptive max/avg pool 1D–3D |
| `functional/padding.h` | `pad1d`, `pad2d`, `pad3d` |
| `functional/interpolation.h` | `resize1d/2d/3d`, `interpolate_nearest`, `interpolate_linear`, `interpolate_nearest_2x` |
| `functional/elementwise.h` | `add_scalar` |
| `functional/positional.h` | `sinusoidal_position_embedding` |

Builders validate their inputs and throw on invalid shapes/context. Detailed
signatures and configuration structs (`ops_conv_nd_config`,
`ops_pool_nd_config`, …) live in the headers and
`include/ops/contracts/`.

## Layers

- Linear, Embedding.
- Conv1d, ConvTranspose1d, CausalConv1d, CausalConvTranspose1d, Conv2d,
  ConvTranspose2d, Conv3d, ConvTranspose3d.
- LayerNorm, RMSNorm, GroupNorm, InstanceNorm, AdaLN, AdaLayerNormZero,
  LayerScale, AdaIN1d.
- SiLU, GELU, ReLU, Mish, Snake, SnakeBeta, PReLU, GLU.
- FeedForward, SwiGLU.
- MultiHeadAttention, KVHeadAttention.
- TransformerEncoderLayer, TransformerDecoderLayer, DiTBlock,
  TransformerEncoder, TransformerDecoder.
- GRUCell, GRU, LSTM, BiLSTM.

Layer fields expose architecture configuration; constructors accept option
structs where provided (for example `nn::LayerNormOptions`,
`nn::GroupNormOptions`).

## KV cache

`nn::KVCache::allocate(backend, head_dim, max_len, n_heads, n_layers,
KVCacheConfig{key_type, value_type})` allocates backend-resident K/V tensors.
F32, F16, Q8_0, and Q4_0 storage is accepted when `head_dim` satisfies the
format block size. `prefill_attention(layer, q, new_k, new_v, scale, mask)` and
`decode_attention(layer, q, new_k, new_v, position, valid_length, scale, mask)`
build cache updates and attention nodes for one layer. The cache and backend
must outlive every graph that references them.

## Diffusion helpers

`nn::diffusion` (host code, no graph): `sinusoidal_timestep_embedding`,
`make_linear_schedule`, `apply_cfg`, `euler_step`, `midpoint_integrate`,
`heun_integrate`.

## Schemas and loading

`module.schema()` returns an `io::ModelSchema`; `io::load_into(module, source,
backend)` validates and attaches weights. See
[runtime/README.md](../runtime/README.md).

## Failure and lifetime rules

- Misuse (shape/context mismatch, invalid axis, missing input) throws
  `std::invalid_argument`, `std::logic_error`, `std::out_of_range`, or
  `std::runtime_error` from the public `tensor::Tensor` wrappers.
- A `tensor::Context` must outlive the tensors created from it; the backend
  outlives the context and executor; a `StateDict` and a `KVCache` outlive
  graphs that reference them.
- NN never silently moves an unsupported operation to CPU.
