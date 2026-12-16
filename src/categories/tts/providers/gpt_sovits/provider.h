#pragma once

#include "providers/tts_provider.h"

namespace tts::gpt_sovits_provider {

std::shared_ptr<ITTSModel> load_model(
    const ModelConfig& config,
    const runtime::RuntimeConfig& rt
);

} // namespace tts::gpt_sovits_provider
