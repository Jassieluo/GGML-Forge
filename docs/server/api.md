# Server API

## Compatibility routes

| Protocol | Method and path | Current behavior |
| --- | --- | --- |
| OpenAI | `GET /v1/models` | Loaded Forge models with category/provider extensions |
| OpenAI | `POST /v1/chat/completions` | Text and base64 data-URI image/audio content; SSE supported |
| OpenAI | `POST /v1/completions` | Text completion; SSE supported |
| OpenAI | `POST /v1/responses` | Text or message-array input; non-streaming |
| OpenAI | `POST /v1/audio/transcriptions` | Multipart PCM16/float32 WAV; JSON or text response |
| OpenAI | `POST /v1/audio/speech` | PCM16 WAV response; Forge reference-voice extensions |
| OpenAI | `POST /v1/images/generations` | One PNG as `b64_json` or data URI |
| Anthropic | `POST /v1/messages` | Text and base64 image content; SSE supported |
| Forge | `GET /forge/v1/capabilities` | Active categories and endpoint discovery |
| Forge | `GET /forge/v1/audio/voices` | Configured character/emotion voice names |
| Forge | `POST /forge/v1/audio/voices/prepare` | Prepare and persist a reference without generating speech |
| Forge | `POST /forge/v1/videos/generations` | Synchronous PNG frame array |

These are compatibility surfaces, not claims of complete vendor API parity.
Unknown vendor fields are generally ignored. Structured tool/function calls,
logprobs, embeddings, remote image URLs, prompt caching, batch APIs, and
streaming Responses are not implemented. Token usage fields are currently zero
because the public category contract does not yet expose tokenizer accounting.

The video API intentionally uses the Forge namespace: no stable cross-vendor
video schema exists, and the current response is a synchronous frame bundle,
not an encoded WebM/MP4 or asynchronous job. A model without video capability
returns a generation error.

OpenAI-style errors use an `error` object. Authentication accepts Bearer or
`x-api-key`; the Anthropic version header is accepted but is not currently used
for schema negotiation.

## Reusable reference voices

Start with `--tts-model <composition.json> --tts-voices <voices-root>`. Repeat
`--tts-voices` to load catalogs from separate workspaces in one model process.
Each catalog uses its own `.cache/reference_features`; duplicate voice IDs
across roots are rejected instead of silently overriding a voice. The
catalog reuses the existing `<character>/config.json` (`lang`, `emotions`,
reference `audio` and its `text`); WAVs remain under `<character>/audios/`.
`GET /forge/v1/audio/voices` lists names such as `doubao/兴奋`.

Pre-encode a reference with `POST /forge/v1/audio/voices/prepare`:

```json
{"voice":"doubao/兴奋"}
```

Then synthesize with `POST /v1/audio/speech`:

```json
{"input":"太好了，终于修好啦。","language":"zh","voice":"doubao/兴奋","speed":1.0}
```

No reference waveform or encoded feature blob needs to cross HTTP again.
Preparation is also lazy on first synthesis. GPT-SoVITS stores its existing
`.features.bin` format in `<voices-root>/.cache/reference_features/`, keyed by
model artifact contents, dictionaries, reference samples/rate/transcript/language
and backend type. Changing these inputs produces a different key; an unreadable,
malformed or incompatible cache is recomputed. Models/resources should stay immutable while
the server runs; restart after editing the catalog or replacing model assets.
Legacy feature files without this content identity are not blindly imported.

The model remains loaded once. Up to `--tts-voice-cache` reference sessions
(default 8) remain in memory with least-recently-used eviction. Eviction or a
server restart retains disk features. HTTP TTS runs one operation at a time;
`--tts-max-pending` (default 4) bounds running plus waiting operations, including
preparation. Excess work returns HTTP 429. Disk entries are not automatically
deleted. Use one server process per cache directory.

With `--tts-reference-on-demand`, GPT-SoVITS loads CNHuBERT and the optional
speaker encoder only for a reference-cache miss, then releases them. Preparing
all voices once allows fresh sessions and server restarts to synthesize from
disk features without loading those reference encoders. BERT, T2S and VITS
remain necessary for new target text and waveform generation. Cache identity
still checks the original model files; this is not a portable replacement for
the model composition or an HTTP upload of arbitrary feature binaries.

`voice` must be a configured name; unknown names return HTTP 400. It cannot be
combined with `reference_audio`. The original base64-WAV `reference_audio`,
`reference_text`, `reference_language` path remains available but creates an
uncached, per-request session. Speech input is limited to 8000 UTF-8 bytes and
the speech JSON body to 20 MiB. The response remains PCM16 WAV.

An emotion name selects that recording's delivery; it is not a provider-level
guarantee of an exact emotion. Client disconnection does not cancel native
synthesis: a timeout must not trigger automatic duplicate generation.
