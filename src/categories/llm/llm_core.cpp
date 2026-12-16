#include "categories/llm/llm.h"
#include "llm_internal.h"
#include "runtime/runtime_internal.h"

#include <algorithm>
#include <memory>
#include <string>

llm::ProviderRegistry& llm::ProviderRegistry::get() {
    static ProviderRegistry registry;
    return registry;
}

namespace {

llm_model_ptr load_model(ggml_runtime_ptr rt, const llm_model_params& params) {
    if (!rt || !params.model || params.model[0] == '\0') {
        runtime::set_last_error(!rt ? "runtime handle is null" : "LLM model path is empty");
        return nullptr;
    }
    runtime::RuntimeConfig cfg;
    if (!runtime::snapshot_runtime(rt, cfg)) return nullptr;
    auto provider = llm::ProviderRegistry::get().create("llama.cpp");
    if (!provider) return nullptr;
    llm::ModelConfig config;
    config.model = params.model;
    config.mmproj = params.mmproj ? params.mmproj : "";
    llm::RuntimeConfig llm_cfg;
    llm_cfg.n_ctx = params.n_ctx > 0 ? params.n_ctx : 4096u;
    llm_cfg.n_batch = params.n_batch > 0 ? params.n_batch : 512u;
    llm_cfg.n_threads = cfg.n_threads;
    llm_cfg.n_gpu_layers = params.n_gpu_layers;
    llm_cfg.device = cfg.device_name;
    auto implementation = provider->load(config, llm_cfg);
    if (!implementation) return nullptr;
    auto model = std::make_unique<llm_model>();
    model->provider_name = provider->name();
    model->implementation = std::move(implementation);
    return model.release();
}

void apply_generation(llm::GenerationRequest& request, const llm_generation_params& params) {
    request.max_tokens = std::max(0, params.max_tokens);
    request.temperature = params.temperature;
    request.top_k = params.top_k;
    request.top_p = params.top_p;
    request.seed = params.seed;
}

} // namespace

llm_model_ptr llm_load_model(ggml_runtime_ptr rt, const char* path) {
    llm_model_params params = llm_model_default_params();
    params.model = path;
    return load_model(rt, params);
}

llm_model_params llm_model_default_params(void) {
    return {nullptr, nullptr, 4096u, 512u, 0};
}

llm_model_ptr llm_load_model_with_params(ggml_runtime_ptr rt, const llm_model_params* params) {
    return params ? load_model(rt, *params) : nullptr;
}

void llm_free_model(llm_model_ptr model) {
    delete model;
}

const char* llm_model_get_provider(llm_model_ptr model) {
    return model ? model->provider_name.c_str() : nullptr;
}

llm_capabilities llm_model_get_capabilities(llm_model_ptr model) {
    if (!model || !model->implementation) return {};
    const auto capabilities = model->implementation->capabilities();
    return {capabilities.vision, capabilities.audio};
}

llm_session_ptr llm_create_session(llm_model_ptr model) {
    if (!model || !model->implementation) return nullptr;
    auto session = std::make_unique<llm_session>();
    session->model = model->implementation;
    session->implementation = session->model->create_session();
    return session->implementation ? session.release() : nullptr;
}

void llm_free_session(llm_session_ptr session) {
    delete session;
}

bool llm_session_reset(llm_session_ptr session) {
    return session && session->implementation && session->implementation->reset();
}

struct llm_generation_params llm_generation_default_params(void) {
    return {128, 0.8f, 40, 0.95f, 0xFFFFFFFFu};
}

bool llm_generate(
    llm_session_ptr session,
    const char* prompt,
    struct llm_generation_params params,
    llm_text_callback callback,
    void* user_data
) {
    if (!session || !session->implementation || !prompt || !callback) return false;
    llm::GenerationRequest request;
    request.prompt = prompt;
    apply_generation(request, params);
    return session->implementation->generate(request, [callback, user_data](const char* text, size_t size) {
        return callback(text, size, user_data);
    });
}

bool llm_generate_content(
    llm_session_ptr session,
    const llm_content_part* parts,
    size_t part_count,
    llm_generation_params params,
    llm_text_callback callback,
    void* user_data
) {
    if (!session || !session->implementation || !parts || part_count == 0 || !callback) return false;
    llm::GenerationRequest request;
    request.content.reserve(part_count);
    for (size_t i = 0; i < part_count; ++i) {
        if (!parts[i].data || parts[i].size == 0) return false;
        llm::ContentPart::Type type;
        switch (parts[i].type) {
            case LLM_CONTENT_TEXT: type = llm::ContentPart::Type::Text; break;
            case LLM_CONTENT_IMAGE: type = llm::ContentPart::Type::Image; break;
            case LLM_CONTENT_AUDIO: type = llm::ContentPart::Type::Audio; break;
            default: return false;
        }
        request.content.push_back({type, parts[i].data, parts[i].size});
    }
    apply_generation(request, params);
    return session->implementation->generate(request, [callback, user_data](const char* text, size_t size) {
        return callback(text, size, user_data);
    });
}

bool llm_generate_chat(
    llm_session_ptr session,
    const struct llm_chat_message* messages,
    size_t message_count,
    struct llm_generation_params params,
    llm_text_callback callback,
    void* user_data
) {
    if (!session || !session->implementation || !messages || message_count == 0 || !callback) return false;
    std::vector<llm::ChatMessage> owned;
    owned.reserve(message_count);
    for (size_t i = 0; i < message_count; ++i) {
        if (!messages[i].role || !messages[i].content) return false;
        owned.push_back({messages[i].role, messages[i].content, {}});
    }
    llm::GenerationRequest request;
    apply_generation(request, params);
    return session->implementation->generate_chat(owned, request, [&](const char* text, size_t length) {
        return callback(text, length, user_data);
    });
}

bool llm_generate_chat_content(
    llm_session_ptr session,
    const struct llm_chat_content_message* messages,
    size_t message_count,
    struct llm_generation_params params,
    llm_text_callback callback,
    void* user_data
) {
    if (!session || !session->implementation || !messages || message_count == 0 || !callback) return false;
    std::vector<llm::ChatMessage> owned;
    owned.reserve(message_count);
    for (size_t i = 0; i < message_count; ++i) {
        if (!messages[i].role || !messages[i].parts || messages[i].part_count == 0) return false;
        llm::ChatMessage message;
        message.role = messages[i].role;
        message.parts.reserve(messages[i].part_count);
        for (size_t part_index = 0; part_index < messages[i].part_count; ++part_index) {
            const llm_content_part& part = messages[i].parts[part_index];
            if (!part.data || part.size == 0) return false;
            llm::ContentPart converted;
            if (part.type == LLM_CONTENT_TEXT) converted.type = llm::ContentPart::Type::Text;
            else if (part.type == LLM_CONTENT_IMAGE) converted.type = llm::ContentPart::Type::Image;
            else if (part.type == LLM_CONTENT_AUDIO) converted.type = llm::ContentPart::Type::Audio;
            else return false;
            converted.data = part.data;
            converted.size = part.size;
            message.parts.push_back(converted);
        }
        owned.push_back(std::move(message));
    }
    llm::GenerationRequest request;
    apply_generation(request, params);
    return session->implementation->generate_chat(owned, request, [&](const char* text, size_t length) {
        return callback(text, length, user_data);
    });
}

bool llm_generate_chat_oaicompat(
    llm_session_ptr session,
    const llm_chat_oaicompat_request* chat,
    llm_generation_params params,
    llm_text_callback callback,
    void* user_data
) {
    if (!session || !session->implementation || !chat || !chat->messages_json || !callback) return false;
    llm::OAICompatChatRequest owned;
    owned.messages_json = chat->messages_json;
    owned.tools_json = chat->tools_json ? chat->tools_json : "[]";
    owned.tool_choice = chat->tool_choice ? chat->tool_choice : "auto";
    owned.parallel_tool_calls = chat->parallel_tool_calls;
    owned.enable_thinking = chat->enable_thinking;
    llm::GenerationRequest request;
    apply_generation(request, params);
    return session->implementation->generate_chat_oaicompat(
        owned, request, [callback, user_data](const char* text, size_t length) {
            return callback(text, length, user_data);
        });
}
