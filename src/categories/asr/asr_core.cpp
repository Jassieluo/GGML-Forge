#include "categories/asr/asr.h"
#include "asr_internal.h"
#include "domains/audio/transforms/resample.h"
#include "runtime/runtime_internal.h"

#include <memory>

asr_model_ptr asr_load_model(ggml_runtime_ptr rt, const char* path) {
    if (!rt || !path || !path[0]) {
        runtime::set_last_error(!rt ? "runtime handle is null" : "ASR model path is empty");
        return nullptr;
    }
    runtime::RuntimeConfig cfg;
    if (!runtime::snapshot_runtime(rt, cfg)) return nullptr;
    auto provider = asr::ProviderRegistry::get().create("whisper.cpp");
    if (!provider) return nullptr;
    const asr::RuntimeConfig asr_cfg{cfg.device_name, cfg.n_threads};
    auto implementation = provider->load(path, asr_cfg);
    if (!implementation) return nullptr;
    auto model = std::make_unique<asr_model>();
    model->provider_name = provider->name();
    model->implementation = std::move(implementation);
    return model.release();
}

void asr_free_model(asr_model_ptr model) { delete model; }

const char* asr_model_get_provider(asr_model_ptr model) {
    return model ? model->provider_name.c_str() : nullptr;
}

struct asr_capabilities asr_model_get_capabilities(asr_model_ptr model) {
    return model && model->implementation
        ? model->implementation->capabilities()
        : asr_capabilities{};
}

asr_session_ptr asr_create_session(asr_model_ptr model) {
    if (!model || !model->implementation) return nullptr;
    auto session = std::make_unique<asr_session>();
    session->model = model->implementation;
    session->implementation = session->model->create_session();
    return session->implementation ? session.release() : nullptr;
}

void asr_free_session(asr_session_ptr session) { delete session; }

bool asr_session_reset(asr_session_ptr session) {
    return session && session->implementation && session->implementation->reset();
}

struct asr_request_params asr_request_default_params(void) {
    return {ASR_TASK_TRANSCRIBE, "auto", false};
}

bool asr_transcribe(
    asr_session_ptr session,
    const float* mono_audio,
    size_t sample_count,
    int32_t sample_rate,
    struct asr_request_params params,
    asr_event_callback callback,
    void* user_data
) {
    if (!session || !session->implementation || !callback ||
        (params.task != ASR_TASK_TRANSCRIBE && params.task != ASR_TASK_TRANSLATE) ||
        !domains::audio::valid_mono_audio(mono_audio, sample_count, sample_rate)) return false;
    auto normalized = domains::audio::resample_mono(mono_audio, sample_count, sample_rate, 16000);
    if (normalized.empty()) return false;

    asr::Request request;
    request.audio = normalized.data();
    request.sample_count = normalized.size();
    request.language = params.language ? params.language : "";
    request.task = params.task;
    request.token_timestamps = params.token_timestamps;
    return session->implementation->transcribe(request, [callback, user_data](const asr_event& event) {
        return callback(&event, user_data);
    });
}
