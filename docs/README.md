# GGML-Forge Documentation

GGML-Forge is a C++23 inference foundation built on GGML. Documentation is
grouped by subsystem; shared layers stay provider-independent and each model
category owns its own lifecycle.

## Architecture

- [Repository layout](architecture/repository-layout.md) — directories, layers, dependency direction
- [Runtime assets](architecture/runtime-assets.md) — model and asset placement

## Execution foundation

- [Tensor and Context](tensor/README.md) — `tensor::Context` / `tensor::Tensor`, shape conventions, graph construction
- [Runtime and IO](runtime/README.md) — `runtime::Executor` / `Graph`, workspaces, schemas, strict weight loading
- [Ops](ops/README.md) / [Ops 中文索引](ops/README.zh-CN.md)
  - [Ops public API](ops/api.md) / [Ops 公共接口](ops/api.zh-CN.md)
  - [Using Ops](ops/usage.md)
  - [Extending Ops](ops/extending.md) / [扩展 Ops](ops/extending.zh-CN.md)
  - [Ops runtime](ops/runtime.md)
- [NN](nn/README.md) / [NN 中文索引](nn/README.zh-CN.md)
  - [NN architecture](nn/architecture.md)
  - [NN public API](nn/api.md) / [NN 公共接口](nn/api.zh-CN.md)
  - [Using NN](nn/usage.md)
  - [Extending NN](nn/extending.md) / [扩展 NN](nn/extending.zh-CN.md)
  - [Quantization runtime](nn/quantization.md)

## Model categories

- [TTS architecture](tts/architecture.md)
- [Using TTS](tts/usage.md)
- [TTS runtime ownership](tts/runtime.md)
- [TTS providers](tts/providers/README.md)
- [LLM architecture](llm/architecture.md)
- [Using LLM](llm/usage.md)
- [llama.cpp integration](llm/providers/llama_cpp/integration.md)
- [llama.cpp conversion tools](llm/providers/llama_cpp/conversion.md)
- [ASR architecture](asr/architecture.md)
- [Using ASR](asr/usage.md)
- [whisper.cpp integration](asr/providers/whisper_cpp/integration.md)
- [whisper.cpp conversion tools](asr/providers/whisper_cpp/conversion.md)
- [Visual generation architecture](visual_generation/architecture.md)
- [Using visual generation](visual_generation/usage.md)
- [stable-diffusion.cpp integration](visual_generation/providers/stable_diffusion_cpp/integration.md)
- [stable-diffusion.cpp conversion tools](visual_generation/providers/stable_diffusion_cpp/conversion.md)
- [Visual perception](visual_perception/README.md)
- [Instance perception conversion and YOLOv8](visual_perception/instance_perception.md)
- [Image classification and YOLOv8-CLS](visual_perception/image_classification.md)
- [Semantic segmentation conversion](visual_perception/semantic_segmentation.md)
- [Depth estimation conversion](visual_perception/depth_estimation.md)

## Tooling and maintenance

- [UI architecture](ui/architecture.md)
- [Server architecture](server/architecture.md)
- [Using forge-server](server/usage.md)
- [Server API compatibility](server/api.md)
- [Conversion architecture](conversion/architecture.md)
- [Using conversion tools](conversion/usage.md)
- [Maintenance architecture](maintenance/architecture.md)
- [Using dependency updates](maintenance/usage.md)
