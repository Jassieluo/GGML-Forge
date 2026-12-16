#include "nn/core/state_dict.h"

namespace nn {

StateDict::~StateDict() {
    for (Allocation& alloc : allocations_) {
        if (alloc.buffer) {
            ggml_backend_buffer_free(alloc.buffer);
            alloc.buffer = nullptr;
        }
    }
    allocations_.clear();
}

const StateDict::Entry* StateDict::find(std::string_view parameter_path) const {
    auto it = entries_.find(std::string(parameter_path));
    return it == entries_.end() ? nullptr : &it->second;
}

} // namespace nn
