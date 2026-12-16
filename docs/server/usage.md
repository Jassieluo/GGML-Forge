# Using forge-server

Enable the tool with the project preset, then build it:

```powershell
cmake --preset x64-windows-cuda-sycl-cpu-dl-release-f16 -DINFERENCE_BUILD_SERVER=ON
cmake --build --preset x64-windows-cuda-sycl-cpu-dl-release-f16 --target forge-server
```

At least one model must be supplied. Multiple categories may be served by the
same process:

```powershell
build-x64-windows-cuda-sycl-cpu-dl-release-f16/bin/forge-server.exe `
  --host 127.0.0.1 --port 8080 --api-key local-secret `
  --device CUDA0 --threads 8 --llm-gpu-layers -1 `
  --llm-model models/llm/llama_cpp/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf `
  --llm-mmproj models/llm/llama_cpp/qwen3.5-4b/mmproj-F16.gguf `
  --asr-model models/asr/whisper_cpp/whisper-small-q4_0.bin
```

Authentication is optional. When `--api-key` is present, use either
`Authorization: Bearer local-secret` or `x-api-key: local-secret`. `/health`
remains public. Inspect `/v1/models` for loaded category/provider pairs and
`/forge/v1/capabilities` for registered routes.

`--tts-model` accepts a Forge TTS composition JSON. `--visual-model` accepts a
model supported by the active visual provider, including a stable-diffusion.cpp
safetensors checkpoint. See `examples/server` for compiled C++ clients covering
the OpenAI, Anthropic, ASR, TTS, image, and video routes.

## Shared TTS service with prepared voices

Use the same CUDA/SYCL build above; enabled backends do not require loading
other category models. Supplying only `--tts-model` loads only TTS:

```powershell
build-x64-windows-cuda-sycl-cpu-dl-release-f16/bin/forge-server.exe `
  --host 127.0.0.1 --port 8080 --device CUDA0 --threads 4 `
  --tts-model models/tts/gpt_sovits/configs/v2-q4.json `
  --tts-voices models/tts/gpt_sovits/voices `
  --tts-voice-cache 8 --tts-max-pending 4
```

CUDA and SYCL stay compiled into the same build; `--device` selects the runtime
device. The Windows SYCL preset disables Intel's optional CMake feature probe,
whose test executable cannot find runtime DLLs in this environment. The project
uses its existing `-fsycl` compile/link fallback and deploys runtime DLLs into
`bin`; this does not disable `GGML_SYCL` or change its F16 setting. CUDA runtime
deployment also checks the CUDA 13 `bin/x64` directory, so CUDA 12 DLLs left
in an old build directory cannot substitute for missing CUDA 13 DLLs.

Add `--tts-reference-on-demand` to avoid keeping GPT-SoVITS reference encoders
resident. Prepare each configured voice once; valid feature-cache hits skip
loading CNHuBERT and the optional speaker encoder, including after restart.

Repeat `--tts-voices <root>` for separate account/workspace catalogs. Models and
the bounded session cache remain shared; disk reference features stay under
each owning root. Duplicate voice names across roots cause startup failure.

See [reference voice API](api.md#reusable-reference-voices) for preparation and
synthesis requests. Use one shared service for multiple accounts rather than
loading a model for every account. Speech results still belong in each
account's own workspace; the Forge cache contains reusable voice features only.

Opt-in real-model verification (uses isolated voice fixtures, no QQ traffic):

```powershell
python tests/server_test/test_speech_cache.py `
  build-x64-windows-cuda-sycl-cpu-dl-release-f16/bin/forge-server.exe `
  models/tts/gpt_sovits/configs/v2-q4.json `
  models/tts/gpt_sovits/voices/doubao CUDA0
```
