#pragma once

#include "ggml-backend.h"
#include "nn/core/context.h"
#include "nn/core/layout.h"

#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nn {

class StateDict {
public:
    struct Entry {
        std::string parameter_path;
        std::string source_name;
        ggml_tensor* tensor = nullptr;
        Shape logical_shape;
        Layout layout = Layout::identity();
    };

    ~StateDict();
    StateDict(const StateDict&) = delete;
    StateDict& operator=(const StateDict&) = delete;

    struct Allocation {
        std::unique_ptr<Context> context;
        ggml_backend_buffer_t buffer = nullptr;
    };

    const Entry* find(std::string_view parameter_path) const;
    size_t size() const noexcept { return entries_.size(); }
    size_t allocation_count() const noexcept { return allocations_.size(); }

private:
    friend class StateDictBuilder;

    StateDict() = default;

    std::vector<Allocation> allocations_;
    std::unordered_map<std::string, Entry> entries_;
};

} // namespace nn
