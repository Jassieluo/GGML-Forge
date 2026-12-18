#include "categories/tts/tts.h"
#include "tts_internal.h"
#include "providers/tts_provider.h"
#include "model_config.h"
#include "runtime/runtime_internal.h"
#include <iostream>
#include <string>
#include <vector>
#include <memory>
#include <cstring>
#include <filesystem>
#include "io/fs.h"
#include <algorithm>
#include <cctype>
#include <cmath>

tts_model_ptr tts_load_model(ggml_runtime_ptr rt, const char* path) {
    if (!rt || !path) {
        runtime::set_last_error(!rt ? "runtime handle is null" : "model path is null");
        return nullptr;
    }

    runtime::RuntimeConfig rt_cfg;
    if (!runtime::snapshot_runtime(rt, rt_cfg)) {
        return nullptr;
    }

    std::cout << "[TTS Core] Loading model from: " << path << std::endl;

    auto model = std::make_unique<tts_model>();

    // 1. Parse the portable model composition.
    std::string path_str(path);
    tts::ModelConfig config;
    const std::filesystem::path input_path = io::utf8_to_path(path_str);

    if (!std::filesystem::is_regular_file(input_path) || input_path.extension() != ".json") {
        const std::string err = "Expected a tts-model JSON composition: " + path_str;
        runtime::set_last_error(err);
        std::cerr << "[TTS Core] Error: " << err << std::endl;
        return nullptr;
    }
    std::string error;
    if (!tts::load_model_config(input_path, config, error)) {
        runtime::set_last_error(error);
        std::cerr << "[TTS Core] Error: " << error << std::endl;
        return nullptr;
    }
    model->provider_name = config.provider;
    model->config = config;
    model->runtime = std::make_shared<const runtime::RuntimeConfig>(std::move(rt_cfg));

    // 2. Instantiate the provider selected by the portable composition.
    auto provider = tts::TTSProviderRegistry::get().create(model->provider_name);
    if (!provider) {
        const std::string err = "Unsupported model provider: " + model->provider_name;
        runtime::set_last_error(err);
        std::cerr << "[TTS Core] Error: " << err << std::endl;
        return nullptr;
    }

    if (!provider->validate(model->config, error)) {
        const std::string err = "Invalid " + model->provider_name + " composition: " + error;
        runtime::set_last_error(err);
        std::cerr << "[TTS Core] Error: " << err << std::endl;
        return nullptr;
    }

    // 3. Load provider components using the machine-specific runtime selection.
    model->implementation = provider->load(model->config, *model->runtime);
    if (!model->implementation) {
        if (ggml_runtime_get_last_error()[0] == '\0') {
            runtime::set_last_error("Failed to load provider: " + model->provider_name);
        }
        std::cerr << "[TTS Core] Error: Failed to load provider: " << model->provider_name << std::endl;
        return nullptr;
    }

    return model.release();
}

void tts_free_model(tts_model_ptr model) {
    if (model) {
        delete model;
    }
}

const char* tts_model_get_name(tts_model_ptr model) {
    return model ? model->config.name.c_str() : nullptr;
}

const char* tts_model_get_provider(tts_model_ptr model) {
    return model ? model->provider_name.c_str() : nullptr;
}

struct tts_capabilities tts_model_get_capabilities(tts_model_ptr model) {
    struct tts_capabilities result = {};
    if (!model || !model->implementation) return result;
    const auto& capabilities = model->implementation->capabilities();
    result.streaming = capabilities.streaming;
    result.voice_cloning = capabilities.voice_cloning;
    result.speaker_id = capabilities.speaker_id;
    result.speaker_embedding = capabilities.speaker_embedding;
    result.emotion = capabilities.emotion;
    result.deterministic_seed = capabilities.deterministic_seed;
    result.speed_control = capabilities.speed_control;
    return result;
}

tts_session_ptr tts_create_session(tts_model_ptr model) {
    if (!model) return nullptr;

    auto session = std::make_unique<tts_session>();
    session->model = model->implementation;
    session->session = session->model->create_session();
    if (!session->session) {
        std::cerr << "[TTS Core] Error: Provider failed to create a session." << std::endl;
        return nullptr;
    }

    return session.release();
}

void tts_free_session(tts_session_ptr session) {
    if (session) {
        delete session;
    }
}

bool tts_session_set_reference(
    tts_session_ptr session,
    const float* audio,
    size_t sample_count,
    int32_t sample_rate,
    const char* text,
    const char* language
) {
    if (!session || !session->session || !audio || sample_count == 0 || sample_rate <= 0) return false;

    tts::VoiceReference reference;
    reference.audio.assign(audio, audio + sample_count);
    reference.sample_rate = sample_rate;
    reference.text = text ? text : "";
    reference.language = language ? language : "zh";
    return session->session->set_reference(reference);
}

bool tts_session_prepare_reference(tts_session_ptr session, const char* cache_directory) {
    if (!session || !session->session) return false;
    try {
        return session->session->prepare_reference(cache_directory ? cache_directory : "");
    } catch (const std::exception& error) {
        std::cerr << "[TTS Core] Reference preparation failed: " << error.what() << '\n';
        return false;
    }
}

bool tts_session_set_float_option(tts_session_ptr session, const char* name, float value) {
    if (!session || !name || name[0] == '\0' || !std::isfinite(value)) return false;
    session->float_params[name] = value;
    return true;
}

bool tts_session_set_string_option(tts_session_ptr session, const char* name, const char* value) {
    if (!session || !name || name[0] == '\0' || !value) return false;
    session->string_params[name] = value;
    return true;
}

bool tts_session_set_progress_callback(
    tts_session_ptr session,
    tts_progress_callback callback,
    void* user_data
) {
    if (!session) return false;
    session->progress_callback = callback;
    session->progress_user_data = callback ? user_data : nullptr;
    return true;
}

int32_t tts_session_get_output_sample_rate(tts_session_ptr session) {
    return session && session->session ? session->session->output_sample_rate() : 0;
}

const float* tts_synthesize(
    tts_session_ptr session,
    const char*     text,
    const char*     lang,
    float           speed,
    int32_t*        out_samples_count
) {
    if (!session || !text || !out_samples_count) {
        if (out_samples_count) *out_samples_count = 0;
        return nullptr;
    }

    if (!session->session) {
        std::cerr << "[TTS Core] Error: Session is not initialized" << std::endl;
        *out_samples_count = 0;
        return nullptr;
    }

    tts::SynthesisRequest req;
    req.text = text;
    req.language = lang ? lang : "zh";
    req.float_params = session->float_params;
    req.string_params = session->string_params;
    req.float_params["speed"] = speed;
    if (session->progress_callback) {
        req.progress = [callback = session->progress_callback,
                        user_data = session->progress_user_data](float progress) {
            callback(progress, user_data);
        };
    }

    // Execute synthesis
    session->audio_output = session->session->synthesize(req);

    *out_samples_count = static_cast<int32_t>(session->audio_output.size());
    return session->audio_output.data();
}

bool tts_synthesize_streaming(
    tts_session_ptr session,
    const char* text,
    const char* lang,
    float speed,
    tts_audio_chunk_callback callback,
    void* user_data
) {
    if (!session || !session->session || !text || !callback) return false;

    tts::SynthesisRequest req;
    req.text = text;
    req.language = lang ? lang : "zh";
    req.float_params = session->float_params;
    req.string_params = session->string_params;
    req.float_params["speed"] = speed;
    if (session->progress_callback) {
        req.progress = [progress_callback = session->progress_callback,
                        progress_user_data = session->progress_user_data](float progress) {
            progress_callback(progress, progress_user_data);
        };
    }
    return session->session->synthesize_streaming(req, [callback, user_data](const float* audio, size_t count) {
        callback(audio, count, user_data);
    });
}
