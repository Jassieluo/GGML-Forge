#include "provider.h"

#include <filesystem>
#include <memory>
#include <string>

namespace tts {
namespace {

class VoxCPM2Provider final : public ITTSProvider {
public:
    const char* name() const override { return "voxcpm2"; }

    bool validate(const ModelConfig& config, std::string& error) const override {
        if (!config.adapters.empty()) {
            error = "adapters are declared but are not supported by voxcpm2";
            return false;
        }
        for (const char* component : {"tokenizer", "lm", "audio_vae"}) {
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
        return voxcpm2_provider::load_model(config, runtime);
    }
};

[[maybe_unused]] const bool voxcpm2_registered = [] {
    TTSProviderRegistry::get().register_provider("voxcpm2", [] {
        return std::make_unique<VoxCPM2Provider>();
    });
    return true;
}();

} // namespace
} // namespace tts
