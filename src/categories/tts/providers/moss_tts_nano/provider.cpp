#include "provider.h"

#include <filesystem>
#include <memory>
#include <string>

namespace tts {
namespace {

class MossTTSNanoProvider final : public ITTSProvider {
public:
    const char* name() const override { return "moss_tts_nano"; }

    bool validate(const ModelConfig& config, std::string& error) const override {
        if (!config.adapters.empty()) {
            error = "adapters are declared but are not supported by moss_tts_nano";
            return false;
        }
        for (const char* component : {"tokenizer", "lm", "audio_tokenizer"}) {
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
        return moss_tts_nano_provider::load_model(config, rt);
    }
};

[[maybe_unused]] const bool moss_tts_nano_registered = [] {
    TTSProviderRegistry::get().register_provider("moss_tts_nano", [] {
        return std::make_unique<MossTTSNanoProvider>();
    });
    return true;
}();

} // namespace
} // namespace tts
