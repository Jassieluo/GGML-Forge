#include "io/state_dict.h"

namespace io {

StateDict::~StateDict() {
    for (Allocation& alloc : allocations_) {
        if (alloc.buffer) {
            ggml_backend_buffer_free(alloc.buffer);
            alloc.buffer = nullptr;
        }
        if (alloc.context) {
            ggml_free(alloc.context);
            alloc.context = nullptr;
        }
    }
    allocations_.clear();
}

const StateDict::Entry* StateDict::find(std::string_view parameter_path) const {
    const std::unordered_map<std::string, Entry>::const_iterator it =
        entries_.find(std::string(parameter_path));
    return it == entries_.end() ? nullptr : &it->second;
}

} // namespace io
