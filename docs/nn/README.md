# NN documentation

The NN subsystem provides reusable graph composition above `tensor`/`ops`:
stateless `nn::functional` builders, stateful `nn::Module` layers, KV cache,
and diffusion helpers. It owns no provider policy and no backend kernels.

- [Architecture](architecture.md)
- [Public API reference](api.md)
- [Using NN](usage.md)
- [Extending NN](extending.md)
- [Quantization runtime](quantization.md)
- [中文索引](README.zh-CN.md)

Include `nn/nn.h` for the complete surface. New model code should prefer
`nn::functional` and `nn::Module` over direct Ops calls; add a Forge operator
only when GGML primitives cannot express the required semantics efficiently.
