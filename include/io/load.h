#pragma once

#include "ggml-backend.h"
#include "io/source.h"
#include "io/state_dict.h"
#include "ops/contracts/quantization.h"
#include "tensor/types.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace io {

using BackendSelector = std::function<ggml_backend_t(std::string_view)>;

struct LoadOptions {
    bool strict = true;
};

struct LoadResult {
    std::shared_ptr<const StateDict> state;
    std::string error;
    std::vector<std::string> missing_keys;
    std::vector<std::string> unexpected_keys;
    std::vector<std::string> shape_mismatches;

    explicit operator bool() const noexcept { return static_cast<bool>(state); }
};

namespace detail {

struct ParameterBinding {
    std::string path;
    bool is_tied = false;
    bool is_bound = false;
    bool is_required = true;
    std::optional<tensor::Shape> expected_shape;
    ggml_ops_ext::ops_storage_capability capability{};
    std::function<void(ggml_tensor*, tensor::Shape, tensor::Layout, std::shared_ptr<const void>)> bind_fn;
    std::function<void()> resolve_tie_fn;
};

LoadResult load_bindings(
    const std::vector<ParameterBinding>& bindings,
    Source& source,
    BackendSelector selector,
    LoadOptions options);

} // namespace detail

template <typename Mod>
LoadResult load_into(
    Mod& module,
    Source& source,
    BackendSelector selector,
    LoadOptions options = {}) {
    std::vector<detail::ParameterBinding> bindings;
    module.for_each_parameter([&](std::string_view path, auto& parameter) {
        detail::ParameterBinding binding;
        binding.path = std::string(path);
        binding.is_tied = parameter.is_tied();
        binding.is_bound = parameter.is_bound();
        binding.is_required = parameter.is_required();
        binding.expected_shape = parameter.spec().logical_shape;
        binding.capability = parameter.storage_capability();
        binding.bind_fn = [&parameter](
                              ggml_tensor* tensor,
                              tensor::Shape logical_shape,
                              tensor::Layout layout,
                              std::shared_ptr<const void> owner) {
            parameter.bind(tensor, std::move(logical_shape), std::move(layout), std::move(owner));
        };
        binding.resolve_tie_fn = [&parameter]() { parameter.resolve_tie(); };
        bindings.push_back(std::move(binding));
    });

    LoadResult result = detail::load_bindings(bindings, source, std::move(selector), options);
    if (result) {
        module.attach_state_dict(result.state);
    }
    return result;
}

template <typename Mod>
LoadResult load_into(
    Mod& module,
    Source& source,
    ggml_backend_t backend,
    LoadOptions options = {}) {
    if (!backend) {
        LoadResult res;
        res.error = "backend cannot be null";
        return res;
    }
    return load_into(
        module,
        source,
        BackendSelector([backend](std::string_view) -> ggml_backend_t { return backend; }),
        options);
}

} // namespace io
