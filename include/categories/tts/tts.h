#pragma once

#include "runtime/runtime.h"

#include <stddef.h>
#include <stdint.h>
#ifndef __cplusplus
#include <stdbool.h>
#endif

#ifdef _WIN32
#  if defined(TTS_BUILD_SHARED)
#    define TTS_API __declspec(dllexport)
#  elif defined(TTS_USE_SHARED)
#    define TTS_API __declspec(dllimport)
#  else
#    define TTS_API
#  endif
#else
#  define TTS_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handles representing core structures
typedef struct tts_model* tts_model_ptr;
typedef struct tts_session* tts_session_ptr;
typedef void (*tts_audio_chunk_callback)(const float* audio, size_t sample_count, void* user_data);
// Reports synthesis progress in [0, 1]. Called from the synthesis thread.
typedef void (*tts_progress_callback)(float progress, void* user_data);

struct tts_capabilities {
    bool streaming;
    bool voice_cloning;
    bool speaker_id;
    bool speaker_embedding;
    bool emotion;
    bool deterministic_seed;
    bool speed_control;
};

// 1. Model Lifecycle Management
TTS_API tts_model_ptr tts_load_model(ggml_runtime_ptr runtime, const char* path);
TTS_API void          tts_free_model(tts_model_ptr model);
TTS_API const char*   tts_model_get_name(tts_model_ptr model);
TTS_API const char*   tts_model_get_provider(tts_model_ptr model);
TTS_API struct tts_capabilities tts_model_get_capabilities(tts_model_ptr model);

// 3. Session Lifecycle Management
TTS_API tts_session_ptr tts_create_session(tts_model_ptr model);
TTS_API void            tts_free_session(tts_session_ptr session);
TTS_API bool tts_session_set_reference(
    tts_session_ptr session,
    const float* audio,
    size_t sample_count,
    int32_t sample_rate,
    const char* text,
    const char* language
);
// Pre-encode the current reference without generating speech. An optional local
// directory enables provider-owned, model-specific persistent feature caching.
// Repeated calls reuse prepared features. Unsupported providers return false.
// The directory is application-controlled; never accept it from remote clients.
TTS_API bool tts_session_prepare_reference(tts_session_ptr session, const char* cache_directory);
// Provider-defined options are attached to subsequent requests. Stable generic
// options include "speed" (float); providers may document additional names.
TTS_API bool tts_session_set_float_option(tts_session_ptr session, const char* name, float value);
TTS_API bool tts_session_set_string_option(tts_session_ptr session, const char* name, const char* value);
// Progress applies to subsequent synthesize calls on this session. Pass a null
// callback to detach. Providers report best-effort estimates; values are
// monotonic within one request.
TTS_API bool tts_session_set_progress_callback(
    tts_session_ptr session,
    tts_progress_callback callback,
    void* user_data
);
TTS_API int32_t tts_session_get_output_sample_rate(tts_session_ptr session);

// 4. Speech Synthesis Pipeline API
// Synthesizes text to float32 mono audio waveform (22050Hz or similar, depending on model)
// Returns pointer to internal buffer (owned by context, valid until next synthesis)
TTS_API const float* tts_synthesize(
    tts_session_ptr session,
    const char*     text,
    const char*     lang,
    float           speed,
    int32_t*        out_samples_count
);
TTS_API bool tts_synthesize_streaming(
    tts_session_ptr session,
    const char* text,
    const char* lang,
    float speed,
    tts_audio_chunk_callback callback,
    void* user_data
);

#ifdef __cplusplus
}
#endif
