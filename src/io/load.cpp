#include "io/load.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace io {
namespace detail {

class StateDictBuilder {
public:
    static std::shared_ptr<StateDict> create() {
        return std::shared_ptr<StateDict>(new StateDict());
    }
    static StateDict::Allocation& add_allocation(StateDict& state, size_t context_size) {
        StateDict::Allocation alloc;
        alloc.context = ggml_init({context_size, nullptr, true});
        if (!alloc.context) {
            throw std::runtime_error("failed to allocate ggml context for StateDict");
        }
        state.allocations_.push_back(std::move(alloc));
        return state.allocations_.back();
    }
    static std::unordered_map<std::string, StateDict::Entry>& entries(StateDict& state) {
        return state.entries_;
    }
};

} // namespace detail

namespace {

constexpr size_t kReadChunkSize = 16 * 1024 * 1024;

struct PendingBinding {
    std::string path;
    const detail::ParameterBinding* param = nullptr;
    size_t source_index = 0;
    ggml_type destination_type = GGML_TYPE_COUNT;
    ggml_backend_t target_backend = nullptr;
};

bool upload_native(
    Source& source,
    const PendingBinding& binding,
    const TensorInfo& info,
    ggml_tensor* destination) {
    if (ggml_nbytes(destination) != info.bytes) return false;
    std::vector<uint8_t> bytes(std::min(info.bytes, kReadChunkSize));
    for (size_t offset = 0; offset < info.bytes;) {
        const size_t chunk = std::min(bytes.size(), info.bytes - offset);
        if (!source.read(binding.source_index, offset, bytes.data(), chunk)) return false;
        ggml_backend_tensor_set(destination, bytes.data(), offset, chunk);
        offset += chunk;
    }
    return true;
}

ggml_tensor* create_ggml_tensor_native(
    ggml_context* ctx,
    const std::string& name,
    const tensor::Shape& storage_shape,
    ggml_type type) {
    if (storage_shape.empty() || storage_shape.size() > GGML_MAX_DIMS) {
        throw std::invalid_argument("invalid parameter tensor rank for: " + name);
    }
    int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    for (size_t dim = 0; dim < storage_shape.size(); ++dim) {
        if (storage_shape[dim] <= 0) {
            throw std::invalid_argument("parameter tensor dimension must be positive for: " + name);
        }
        ne[dim] = storage_shape[dim];
    }
    ggml_tensor* t = ggml_new_tensor(ctx, type, static_cast<int>(storage_shape.size()), ne);
    if (!t) {
        throw std::runtime_error("failed to create parameter ggml tensor: " + name);
    }
    ggml_set_name(t, name.c_str());
    return t;
}

} // namespace

namespace detail {

LoadResult load_bindings(
    const std::vector<ParameterBinding>& bindings,
    Source& source,
    BackendSelector selector,
    LoadOptions options) {
    LoadResult result;
    if (!selector) {
        result.error = "backend selector cannot be null";
        return result;
    }

    std::unordered_set<std::string> source_names;
    for (size_t i = 0; i < source.size(); ++i) {
        const TensorInfo& info = source.info(i);
        if (info.name.empty() || !source_names.insert(info.name).second) {
            result.error = "source contains an empty or duplicate tensor name";
            return result;
        }
    }

    std::vector<PendingBinding> pending;
    std::unordered_set<size_t> used;
    std::string validation_error;
    for (const ParameterBinding& param : bindings) {
        if (param.is_tied) continue;
        if (param.is_bound) {
            if (validation_error.empty()) {
                validation_error = "parameter is already bound: " + param.path;
            }
            continue;
        }
        const std::optional<size_t> index = source.find(param.path);
        if (!index) {
            if (param.is_required) {
                result.missing_keys.push_back(param.path);
                if (options.strict && validation_error.empty()) {
                    validation_error = "required parameter is missing: " + param.path;
                }
            }
            continue;
        }
        if (!used.insert(*index).second) {
            if (validation_error.empty()) {
                validation_error = "source tensor is bound more than once: " + param.path;
            }
            continue;
        }
        const TensorInfo& info = source.info(*index);
        if (info.storage_type < 0 || info.storage_type >= GGML_TYPE_COUNT) {
            validation_error = "invalid source tensor type: " + info.name;
            continue;
        }
        if (!param.capability.supports(info.storage_type)) {
            validation_error = "parameter storage is not directly executable: " +
                               param.path + " (" + ggml_type_name(info.storage_type) + ")";
            continue;
        }
        const bool quantized = ggml_is_quantized(info.storage_type);
        if (quantized) {
            if (info.storage_shape.empty() || info.storage_shape[0] <= 0 ||
                info.storage_shape[0] % ggml_blck_size(info.storage_type) != 0) {
                validation_error = "quantized parameter row is incompatible with its block size: " +
                                   param.path;
                continue;
            }
            if (param.capability.quantized_layout == ggml_ops_ext::ops_weight_layout::channel_rows &&
                info.layout.axes() != std::vector<int>({1, 0, 2})) {
                validation_error = "quantized convolution parameter requires channel-row storage: " +
                                   param.path;
                continue;
            }
            if (param.capability.quantized_layout == ggml_ops_ext::ops_weight_layout::flattened_rows &&
                (info.storage_shape.size() != 2 || info.logical_shape.size() < 4 ||
                 info.storage_shape[0] != std::accumulate(info.logical_shape.begin(),
                                                          info.logical_shape.end() - 1,
                                                          int64_t{1}, std::multiplies<int64_t>()) ||
                 info.storage_shape[1] != info.logical_shape.back())) {
                validation_error = "quantized convolution requires flattened-row storage: " +
                                   param.path;
                continue;
            }
            if (param.capability.quantized_layout == ggml_ops_ext::ops_weight_layout::flexible_rows) {
                const bool channel_rows = info.storage_shape.size() == 3 && info.logical_shape.size() == 4 &&
                    info.storage_shape[0] == info.logical_shape[2] &&
                    info.storage_shape[1] == info.logical_shape[0] * info.logical_shape[1] &&
                    info.storage_shape[2] == info.logical_shape[3];
                const bool flattened_rows = info.storage_shape.size() == 2 && info.logical_shape.size() == 4 &&
                    info.storage_shape[0] == info.logical_shape[0] * info.logical_shape[1] * info.logical_shape[2] &&
                    info.storage_shape[1] == info.logical_shape[3];
                if (!channel_rows && !flattened_rows) {
                    validation_error = "quantized 2D convolution requires channel-row or flattened-row storage: " +
                                       param.path;
                    continue;
                }
            }
        }
        const tensor::Shape logical = info.logical_shape.empty()
            ? info.layout.logical_shape(info.storage_shape)
            : info.logical_shape;
        if (param.expected_shape && *param.expected_shape != logical) {
            result.shape_mismatches.push_back(param.path);
            if (validation_error.empty()) {
                validation_error = "parameter shape mismatch: " + param.path;
            }
            continue;
        }
        ggml_backend_t chosen_backend = selector(param.path);
        if (!chosen_backend) {
            if (validation_error.empty()) {
                validation_error = "backend cannot be null for parameter: " + param.path;
            }
            continue;
        }
        pending.push_back({param.path, &param, *index, info.storage_type, chosen_backend});
    }

    if (used.size() != source.size()) {
        std::string unexpected;
        for (size_t index = 0; index < source.size(); ++index) {
            if (used.find(index) != used.end()) continue;
            result.unexpected_keys.push_back(source.info(index).name);
            if (!unexpected.empty()) unexpected += ", ";
            unexpected += source.info(index).name;
        }
        if (options.strict && validation_error.empty()) {
            validation_error = "source contains unexpected parameters: " + unexpected;
        }
    }
    if (!validation_error.empty()) {
        result.error = std::move(validation_error);
        return result;
    }

    std::shared_ptr<StateDict> state = StateDictBuilder::create();
    StateDict& writable = *state;

    std::vector<ggml_backend_t> unique_backends;
    std::unordered_map<ggml_backend_t, std::vector<size_t>> grouped;
    for (size_t i = 0; i < pending.size(); ++i) {
        ggml_backend_t b = pending[i].target_backend;
        const std::unordered_map<ggml_backend_t, std::vector<size_t>>::iterator it = grouped.find(b);
        if (it == grouped.end()) {
            unique_backends.push_back(b);
            grouped.emplace(b, std::vector<size_t>{i});
        } else {
            it->second.push_back(i);
        }
    }

    for (ggml_backend_t b : unique_backends) {
        const std::vector<size_t>& indices = grouped.at(b);
        size_t context_size = 1024 * 1024;
        if (indices.size() > (std::numeric_limits<size_t>::max() - context_size) / ggml_tensor_overhead()) {
            return {{}, "parameter context size overflow"};
        }
        context_size += indices.size() * ggml_tensor_overhead();
        StateDict::Allocation& alloc = StateDictBuilder::add_allocation(writable, context_size);

        for (size_t bi : indices) {
            const PendingBinding& binding = pending[bi];
            const TensorInfo& info = source.info(binding.source_index);
            ggml_tensor* tensor = create_ggml_tensor_native(
                alloc.context, binding.path, info.storage_shape, binding.destination_type);
            StateDict::Entry entry;
            entry.parameter_path = binding.path;
            entry.source_name = info.name;
            entry.tensor = tensor;
            entry.layout = info.layout;
            entry.logical_shape = info.logical_shape.empty()
                ? info.layout.logical_shape(info.storage_shape)
                : info.logical_shape;
            StateDictBuilder::entries(writable).emplace(binding.path, std::move(entry));
        }
        alloc.buffer = ggml_backend_alloc_ctx_tensors(alloc.context, b);
        if (!alloc.buffer) return {{}, "failed to allocate parameter storage on backend"};
    }

    for (const PendingBinding& binding : pending) {
        const TensorInfo& info = source.info(binding.source_index);
        const StateDict::Entry* entry = writable.find(binding.path);
        if (!entry) return {{}, "missing destination tensor: " + binding.path};
        const bool uploaded = upload_native(source, binding, info, entry->tensor);
        if (!uploaded) return {{}, "failed to upload source tensor: " + info.name};
    }

    const std::shared_ptr<const void> owner = state;
    for (const PendingBinding& binding : pending) {
        const StateDict::Entry* entry = writable.find(binding.path);
        binding.param->bind_fn(entry->tensor, entry->logical_shape, entry->layout, owner);
    }
    for (const ParameterBinding& param : bindings) {
        if (param.is_tied && param.resolve_tie_fn) {
            param.resolve_tie_fn();
        }
    }

    result.state = std::move(state);
    return result;
}

} // namespace detail
} // namespace io
