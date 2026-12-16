#include "categories/visual_perception/instance_perception.h"
#include "instance_internal.h"
#include "runtime/runtime_internal.h"

#include "gguf.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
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

bool image_valid(const instance_image* image) {
    return image && image->data && image->width > 0 && image->height > 0 &&
           (image->channels == 1 || image->channels == 3 || image->channels == 4);
}

bool task_supported(const instance_capabilities& capabilities, instance_task task) {
    switch (task) {
        case INSTANCE_TASK_BOXES:          return capabilities.boxes;
        case INSTANCE_TASK_ORIENTED_BOXES: return capabilities.oriented_boxes;
        case INSTANCE_TASK_MASKS:          return capabilities.instance_masks;
        case INSTANCE_TASK_KEYPOINTS:      return capabilities.keypoints;
    }
    return false;
}

// Deep-copies the provider result so everything reachable from
// instance_result is owned by it and released by instance_free_result.
bool copy_result(const visual_perception::instance::Result& source, instance_result* out) {
    out->instances = nullptr;
    out->instance_count = 0;
    if (source.instances.empty()) return true;
    auto* instances = static_cast<perceived_instance*>(
        std::calloc(source.instances.size(), sizeof(perceived_instance)));
    if (!instances) return false;
    size_t count = 0;
    for (const perceived_instance& instance : source.instances) {
        perceived_instance copy = instance;
        copy.mask = nullptr;
        copy.keypoints = nullptr;
        if (instance.mask && instance.mask_width > 0 && instance.mask_height > 0) {
            const size_t bytes = static_cast<size_t>(instance.mask_width) * instance.mask_height;
            auto* mask = static_cast<uint8_t*>(std::malloc(bytes));
            if (!mask) {
                instance_result partial{instances, count};
                instance_free_result(&partial);
                return false;
            }
            std::memcpy(mask, instance.mask, bytes);
            copy.mask = mask;
        }
        if (instance.keypoints && instance.keypoint_count > 0) {
            const size_t bytes = instance.keypoint_count * sizeof(instance_keypoint);
            auto* keypoints = static_cast<instance_keypoint*>(std::malloc(bytes));
            if (!keypoints) {
                std::free(const_cast<uint8_t*>(copy.mask));
                instance_result partial{instances, count};
                instance_free_result(&partial);
                return false;
            }
            std::memcpy(keypoints, instance.keypoints, bytes);
            copy.keypoints = keypoints;
        }
        instances[count++] = copy;
    }
    out->instances = instances;
    out->instance_count = count;
    return true;
}

} // namespace

instance_model_ptr instance_load_model(ggml_runtime_ptr rt, const char* path) {
    if (!rt || !path || !path[0]) {
        runtime::set_last_error(!rt ? "runtime handle is null" : "instance model path is empty");
        return nullptr;
    }
    runtime::RuntimeConfig cfg;
    if (!runtime::snapshot_runtime(rt, cfg)) return nullptr;
    const std::string architecture = read_gguf_architecture(path);
    if (architecture.empty()) {
        runtime::set_last_error(std::string("Not a GGUF model with general.architecture: ") + path);
        std::cerr << "[Detection Core] Error: Not a GGUF model with general.architecture: "
                  << path << std::endl;
        return nullptr;
    }
    auto provider = visual_perception::instance::ProviderRegistry::get().create_for(architecture);
    if (!provider) {
        runtime::set_last_error("Unsupported architecture: " + architecture);
        std::cerr << "[Detection Core] Error: Unsupported architecture: " << architecture
                  << std::endl;
        return nullptr;
    }
    const visual_perception::instance::RuntimeConfig inst_cfg{cfg.device_name, cfg.n_threads};
    auto implementation = provider->load(path, inst_cfg);
    if (!implementation) {
        std::cerr << "[Detection Core] Error: Failed to load provider: " << provider->name()
                  << std::endl;
        return nullptr;
    }
    auto model = std::make_unique<instance_model>();
    model->provider_name = provider->name();
    model->implementation = std::move(implementation);
    return model.release();
}

void instance_free_model(instance_model_ptr model) { delete model; }

const char* instance_model_get_provider(instance_model_ptr model) {
    return model ? model->provider_name.c_str() : nullptr;
}

struct instance_capabilities instance_model_get_capabilities(instance_model_ptr model) {
    return model && model->implementation
        ? model->implementation->capabilities()
        : instance_capabilities{};
}

const char* instance_model_get_label(instance_model_ptr model, int32_t class_id) {
    return model && model->implementation ? model->implementation->label(class_id) : nullptr;
}

instance_session_ptr instance_create_session(instance_model_ptr model) {
    if (!model || !model->implementation) return nullptr;
    auto session = std::make_unique<instance_session>();
    session->model = model->implementation;
    session->implementation = session->model->create_session();
    return session->implementation ? session.release() : nullptr;
}

void instance_free_session(instance_session_ptr session) { delete session; }

struct instance_request_params instance_request_default_params(void) {
    return {INSTANCE_TASK_BOXES, 0.25f, 0.45f, 300};
}

bool instance_perceive(
    instance_session_ptr session,
    const struct instance_image* image,
    struct instance_request_params params,
    struct instance_result* result
) {
    if (result) *result = {nullptr, 0};
    if (!session || !session->implementation || !result || !image_valid(image) ||
        params.score_threshold < 0.0f || params.score_threshold > 1.0f ||
        params.iou_threshold <= 0.0f || params.iou_threshold > 1.0f ||
        params.max_instances < 1) return false;
    if (!task_supported(session->model->capabilities(), params.task)) return false;

    visual_perception::instance::Request request;
    request.image = image;
    request.task = params.task;
    request.score_threshold = params.score_threshold;
    request.iou_threshold = params.iou_threshold;
    request.max_instances = params.max_instances;

    visual_perception::instance::Result provider_result;
    if (!session->implementation->perceive(request, provider_result)) return false;
    return copy_result(provider_result, result);
}

void instance_free_result(struct instance_result* result) {
    if (!result || !result->instances) return;
    for (size_t i = 0; i < result->instance_count; ++i) {
        std::free(const_cast<uint8_t*>(result->instances[i].mask));
        std::free(const_cast<instance_keypoint*>(result->instances[i].keypoints));
    }
    std::free(result->instances);
    result->instances = nullptr;
    result->instance_count = 0;
}
