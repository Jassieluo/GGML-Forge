# Repository Layout

GGML-Forge is organized by responsibility first and category/provider second.
`include/` mirrors `src/`, and `tests/` mirrors both.

```text
include/ src/
├── tensor/      typed Tensor/Context handles and PyTorch-style graph ops
├── ops/         operator contracts, virtual GGML nodes, CPU/CUDA/SYCL kernels
├── nn/          functional builders, reusable layers/modules, KV cache, diffusion helpers
├── runtime/     Graph/Executor/Workspace, ComputePolicy, runtime C API
├── io/          GGUF sources, StateDict, ModelSchema, strict loaders, file helpers
├── domains/     shared audio/text/vision transforms and IO
└── categories/  public category APIs and providers
    ├── tts/                  fish_speech, gpt_sovits, indextts, kokoro, moss_tts_nano, qwen3_tts, voxcpm2
    ├── llm/                  llama_cpp
    ├── asr/                  whisper_cpp
    ├── visual_generation/    stable_diffusion_cpp
    └── visual_perception/    yolo, fastdepth, stereonet, lraspp

scripts/         conversion/ (artifacts and models) and maintenance/ (dependencies, patches)
models/          runtime configurations and assets by category/provider
tools/           server/, quantize/, model_schema/
ui/eui_neo/      managed EUI-NEO upstream framework
examples/        direct category examples, server clients, ui-demo
apps/            reserved for future Forge-owned applications
tests/           mirrors src/; CMake test registration lives in tests/CMakeLists.txt
docs/            single home for project documentation
ggml/            managed GGML runtime and Forge bridge patches
```

## Layers

Lower layers are reused by the ones above:

```text
ggml -> ops -> tensor -> io / runtime / nn -> categories -> tools / examples
```

- `ggml` is the managed inference runtime; `ops` owns operator semantics
  (contracts) and backend execution. Native GGML remains the default for
  mature primitives; Forge ops cover missing semantics, fusion, and quantized
  direct kernels.
- `tensor` owns `tensor::Context` and `tensor::Tensor`: typed graph handles,
  logical shapes, backend/compute policy, and the PyTorch-style op surface.
- `io` turns artifacts into validated, bound weights (`io::Source`,
  `io::StateDict`, `io::ModelSchema`, `io::load_into`); `runtime` builds and
  runs graphs (`runtime::Executor`, `runtime::Graph`, `runtime::Workspace`).
- `nn` composes `tensor`/`ops` into stateless `nn::functional` builders and
  stateful `nn::Module` layers. It owns no model-category policy or kernels.
- `domains` holds shared audio/text/vision preprocessing and IO.
- `categories` own lifecycle and request contracts; each provider owns its
  model-family details behind the category API. `tools` and `examples` are
  thin clients over those public APIs.

## Rules

- Shared layers never learn about a concrete model family. Model-specific
  names, layouts, tokenizers, and pipeline decisions stay in the provider.
- `tools/server` is a protocol adapter over the public category APIs; it does
  not contain provider logic or a second inference runtime.
- `ui/eui_neo` is a managed upstream tree. Forge-owned UI code belongs in
  `examples/` or `apps/`, never inside the framework directory.
- Runtime assets follow the same category/provider boundary; see
  [runtime-assets.md](runtime-assets.md).
- Documentation lives under `docs/`; source directories do not carry project
  README files (upstream provenance is the only exception).
