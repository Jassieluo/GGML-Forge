#pragma once

#include "nn/core/module.h"
#include "nn/core/state_dict.h"
#include "nn/io/source.h"

#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace nn::io {

using BackendSelector = std::function<ggml_backend_t(std::string_view)>;

struct LoadResult {
    std::shared_ptr<const StateDict> state;
    std::string error;

    explicit operator bool() const noexcept { return static_cast<bool>(state); }
};

LoadResult load_into(ModuleBase& module, Source& source, ggml_backend_t backend);
LoadResult load_into(ModuleBase& module, Source& source, BackendSelector selector);

} // namespace nn::io
