#include "provider.h"

#include <filesystem>
#include <memory>
#include <string>

namespace tts {
namespace {

class Qwen3TTSProvider final : public ITTSProvider {
public:
    const char* name() const override { return "qwen3-tts"; }

    bool validate(const ModelConfig& config, std::string& error) const override {
        if (!config.adapters.empty()) {
            error = "adapters are declared but are not supported by qwen3-tts";
            return false;
        }
        for (const char* component : {"tokenizer", "talker", "speech_tokenizer"}) {
            const auto it = config.models.find(component);
            if (it == config.models.end() || it->second.empty()) {
                error = std::string("missing required component '") + component + "'";
                return false;
            }
            const auto path = config.resolve_path(it->second);
            if (!std::filesystem::exists(path)) {
                error = std::string("component '") + component + "' does not exist: " + path.string();
                return false;
            }
        }
        return true;
    }

    std::shared_ptr<ITTSModel> load(
        const ModelConfig& config,
        const RuntimeContext& runtime
    ) const override {
        return qwen3_tts_provider::load_model(config, runtime);
    }
};

[[maybe_unused]] const bool qwen3_tts_registered = [] {
    TTSProviderRegistry::get().register_provider("qwen3-tts", [] {
        return std::make_unique<Qwen3TTSProvider>();
    });
    return true;
}();

} // namespace
} // namespace tts
