#include "provider.h"

#include <filesystem>
#include <memory>
#include <string>

namespace tts {
namespace {

class FishSpeechProvider final : public ITTSProvider {
public:
    const char* name() const override { return "fish_speech"; }

    bool validate(const ModelConfig& config, std::string& error) const override {
        if (!config.adapters.empty()) {
            error = "adapters are declared but are not supported by fish_speech";
            return false;
        }
        for (const char* component : {"tokenizer", "lm", "dac"}) {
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
        return fish_speech_provider::load_model(config, runtime);
    }
};

[[maybe_unused]] const bool fish_speech_registered = [] {
    TTSProviderRegistry::get().register_provider("fish_speech", [] {
        return std::make_unique<FishSpeechProvider>();
    });
    return true;
}();

} // namespace
} // namespace tts
