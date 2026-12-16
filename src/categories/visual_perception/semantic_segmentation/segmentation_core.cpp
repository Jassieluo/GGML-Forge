#include "categories/visual_perception/semantic_segmentation.h"
#include "segmentation_internal.h"
#include "runtime/runtime_internal.h"

#include "gguf.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>

namespace {

// The provider is chosen by the model file itself: GGUF `general.architecture`
// names the network family and providers register for the architectures they
// implement.
std::string read_gguf_architecture(const char* path) {
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = nullptr;
    gguf_context* metadata = gguf_init_from_file(path, params);
    if (!metadata) return {};
    std::string architecture;
    const int key = gguf_find_key(metadata, "general.architecture");
    if (key >= 0 && gguf_get_kv_type(metadata, key) == GGUF_TYPE_STRING) {
        architecture = gguf_get_val_str(metadata, key);
    }
    gguf_free(metadata);
    return architecture;
}

bool image_valid(const segmentation_image* image) {
    return image && image->data && image->width > 0 && image->height > 0 &&
           (image->channels == 1 || image->channels == 3 || image->channels == 4);
}

} // namespace

segmentation_model_ptr segmentation_load_model(ggml_runtime_ptr rt, const char* path) {
    if (!rt || !path || !path[0]) {
        runtime::set_last_error(!rt ? "runtime handle is null" : "segmentation model path is empty");
        return nullptr;
    }
    runtime::RuntimeConfig cfg;
    if (!runtime::snapshot_runtime(rt, cfg)) return nullptr;
    const std::string architecture = read_gguf_architecture(path);
    if (architecture.empty()) {
        runtime::set_last_error(std::string("Not a GGUF model with general.architecture: ") + path);
        std::cerr << "[Segmentation Core] Error: Not a GGUF model with general.architecture: "
                  << path << std::endl;
        return nullptr;
    }
    auto provider = segmentation::ProviderRegistry::get().create_for(architecture);
    if (!provider) {
        runtime::set_last_error("Unsupported architecture: " + architecture);
        std::cerr << "[Segmentation Core] Error: Unsupported architecture: " << architecture
                  << std::endl;
        return nullptr;
    }
    const segmentation::RuntimeConfig seg_cfg{cfg.device_name, cfg.n_threads};
    auto implementation = provider->load(path, seg_cfg);
    if (!implementation) {
        std::cerr << "[Segmentation Core] Error: Failed to load provider: " << provider->name()
                  << std::endl;
        return nullptr;
    }
    auto model = std::make_unique<segmentation_model>();
    model->provider_name = provider->name();
    model->implementation = std::move(implementation);
    return model.release();
}

void segmentation_free_model(segmentation_model_ptr model) { delete model; }

const char* segmentation_model_get_provider(segmentation_model_ptr model) {
    return model ? model->provider_name.c_str() : nullptr;
}

struct segmentation_capabilities segmentation_model_get_capabilities(segmentation_model_ptr model) {
    return model && model->implementation
        ? model->implementation->capabilities()
        : segmentation_capabilities{};
}

const char* segmentation_model_get_label(segmentation_model_ptr model, int32_t class_id) {
    return model && model->implementation ? model->implementation->label(class_id) : nullptr;
}

bool segmentation_model_get_color(segmentation_model_ptr model, int32_t class_id, uint8_t rgb[3]) {
    return model && model->implementation && rgb &&
           model->implementation->color(class_id, rgb);
}

segmentation_session_ptr segmentation_create_session(segmentation_model_ptr model) {
    if (!model || !model->implementation) return nullptr;
    auto session = std::make_unique<segmentation_session>();
    session->model = model->implementation;
    session->implementation = session->model->create_session();
    return session->implementation ? session.release() : nullptr;
}

void segmentation_free_session(segmentation_session_ptr session) { delete session; }

struct segmentation_request_params segmentation_request_default_params(void) {
    return {false};
}

bool segmentation_segment(
    segmentation_session_ptr session,
    const struct segmentation_image* image,
    struct segmentation_request_params params,
    struct segmentation_result* result
) {
    if (result) *result = {0, 0, nullptr, nullptr};
    if (!session || !session->implementation || !result || !image_valid(image)) return false;
    if (params.want_confidence && !session->model->capabilities().confidence) return false;

    segmentation::Request request;
    request.image = image;
    request.want_confidence = params.want_confidence;

    segmentation::Result provider_result;
    if (!session->implementation->segment(request, provider_result)) return false;
    const size_t count = static_cast<size_t>(provider_result.width) * provider_result.height;
    if (count == 0 || provider_result.class_map.size() != count) return false;
    if (params.want_confidence && provider_result.confidence.size() != count) return false;

    auto* class_map = static_cast<int32_t*>(std::malloc(count * sizeof(int32_t)));
    if (!class_map) return false;
    std::memcpy(class_map, provider_result.class_map.data(), count * sizeof(int32_t));
    float* confidence = nullptr;
    if (params.want_confidence) {
        confidence = static_cast<float*>(std::malloc(count * sizeof(float)));
        if (!confidence) {
            std::free(class_map);
            return false;
        }
        std::memcpy(confidence, provider_result.confidence.data(), count * sizeof(float));
    }
    result->width = provider_result.width;
    result->height = provider_result.height;
    result->class_map = class_map;
    result->confidence = confidence;
    return true;
}

void segmentation_free_result(struct segmentation_result* result) {
    if (!result) return;
    std::free(result->class_map);
    std::free(result->confidence);
    result->class_map = nullptr;
    result->confidence = nullptr;
    result->width = 0;
    result->height = 0;
}
