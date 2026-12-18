#include "provider.h"

#include <filesystem>
#include <memory>
#include <string>

namespace tts {
namespace {

class KokoroProvider final : public ITTSProvider {
public:
    const char* name() const override { return "kokoro"; }

    bool validate(const ModelConfig& config, std::string& error) const override {
        if (!config.adapters.empty()) {
            error = "adapters are declared but are not supported by kokoro";
            return false;
        }
        for (const char* component : {"model", "voices"}) {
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
        const runtime::RuntimeConfig& rt
    ) const override {
        return kokoro_provider::load_model(config, rt);
    }
};

[[maybe_unused]] const bool kokoro_registered = [] {
    TTSProviderRegistry::get().register_provider("kokoro", [] {
        return std::make_unique<KokoroProvider>();
    });
    return true;
}();

} // namespace
} // namespace tts
