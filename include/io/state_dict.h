#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "tensor/types.h"

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace io {

namespace detail {
class StateDictBuilder;
}

class StateDict {
public:
    struct Entry {
        std::string parameter_path;
        std::string source_name;
        ggml_tensor* tensor = nullptr;
        tensor::Shape logical_shape;
        tensor::Layout layout = tensor::Layout::identity();
    };

    struct Allocation {
        ggml_context* context = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
    };

    ~StateDict();
    StateDict(const StateDict&) = delete;
    StateDict& operator=(const StateDict&) = delete;

    const Entry* find(std::string_view parameter_path) const;
    size_t size() const noexcept { return entries_.size(); }
    size_t allocation_count() const noexcept { return allocations_.size(); }

private:
    friend class detail::StateDictBuilder;

    StateDict() = default;

    std::vector<Allocation> allocations_;
    std::unordered_map<std::string, Entry> entries_;
};

} // namespace io
