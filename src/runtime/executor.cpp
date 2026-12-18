#include "runtime/executor.h"
#include "ops/kernel.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace runtime {

namespace {

ggml_backend_buffer_t allocate_tensors_on_backend(
    ggml_backend_t target_backend,
    const std::vector<ggml_tensor*>& tensors
) {
    if (target_backend == nullptr || tensors.empty()) {
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(target_backend);
    if (buft == nullptr) {
        throw std::runtime_error("runtime::Executor::build: backend has no default buffer type");
    }
    const size_t alignment = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 1);

    std::vector<std::pair<ggml_tensor*, size_t>> placements;
    placements.reserve(tensors.size());
    size_t offset = 0;
    for (ggml_tensor* t : tensors) {
        if (t == nullptr || t->buffer != nullptr || t->data != nullptr) {
            continue;
        }
        offset = ((offset + alignment - 1) / alignment) * alignment;
        const size_t alloc_bytes = ggml_backend_buft_get_alloc_size(buft, t);
        placements.emplace_back(t, offset);
        offset += alloc_bytes;
    }
    if (placements.empty() || offset == 0) {
        return nullptr;
    }

    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, offset);
    if (buf == nullptr) {
        throw std::runtime_error("runtime::Executor::build: failed to allocate persistent device buffer");
    }
    uint8_t* base = static_cast<uint8_t*>(ggml_backend_buffer_get_base(buf));
    for (const std::pair<ggml_tensor*, size_t>& entry : placements) {
        const ggml_status st = ggml_backend_tensor_alloc(buf, entry.first, base + entry.second);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buf);
            throw std::runtime_error("runtime::Executor::build: ggml_backend_tensor_alloc failed");
        }
    }
    return buf;
}

std::unordered_set<const ggml_tensor*> collect_graph_tensors(const std::vector<ggml_tensor*>& outputs) {
    std::unordered_set<const ggml_tensor*> set;
    std::vector<const ggml_tensor*> stack;
    for (ggml_tensor* out : outputs) {
        if (out != nullptr && set.insert(out).second) {
            stack.push_back(out);
        }
    }
    while (!stack.empty()) {
        const ggml_tensor* cur = stack.back();
        stack.pop_back();
        if (cur->view_src != nullptr && set.insert(cur->view_src).second) {
            stack.push_back(cur->view_src);
        }
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const ggml_tensor* src = cur->src[i];
            if (src != nullptr && set.insert(src).second) {
                stack.push_back(src);
            }
        }
    }
    return set;
}

} // namespace

Executor::Executor(ggml_backend_t backend, Workspace* workspace, ComputePolicy policy)
    : backend_(backend), policy_(policy) {
    if (backend_ == nullptr) {
        throw std::invalid_argument("runtime::Executor backend cannot be null");
    }
    backends_.push_back(backend_);
    if (workspace != nullptr) {
        if (!*workspace) {
            throw std::invalid_argument("runtime::Executor workspace cannot be empty");
        }
        active_workspace_ = workspace;
    } else {
        owned_workspace_ = std::make_shared<Workspace>(backend_);
        active_workspace_ = owned_workspace_.get();
    }
}

Executor::Executor(std::vector<ggml_backend_t> backends, ComputePolicy policy)
    : backends_(std::move(backends)), policy_(policy) {
    if (backends_.empty()) {
        throw std::invalid_argument("runtime::Executor backends cannot be empty");
    }
    for (ggml_backend_t b : backends_) {
        if (b == nullptr) {
            throw std::invalid_argument("runtime::Executor backend entry cannot be null");
        }
    }
    backend_ = backends_.front();
    if (backends_.size() == 1) {
        owned_workspace_ = std::make_shared<Workspace>(backend_);
        active_workspace_ = owned_workspace_.get();
        return;
    }
    sched_holder_ = std::make_shared<detail::SchedHolder>(backends_);
}

const char* Executor::name() const noexcept {
    if (sched_holder_ != nullptr) {
        return "sched";
    }
    return backend_ != nullptr ? ggml_backend_name(backend_) : "<moved-from>";
}

Graph Executor::build(
    const tensor::Context& ctx,
    const tensor::Tensor& output,
    BuildOptions options
) {
    if (!output.defined()) {
        throw std::invalid_argument("runtime::Executor::build: output tensor cannot be undefined");
    }
    return build(ctx, std::vector<tensor::Tensor>{output}, options);
}

Graph Executor::build(
    const tensor::Context& ctx,
    const std::vector<tensor::Tensor>& outputs,
    BuildOptions options
) {
    if (backend_ == nullptr) {
        throw std::logic_error("runtime::Executor::build: executor was moved-from");
    }
    if (outputs.empty()) {
        throw std::invalid_argument("runtime::Executor::build: outputs cannot be empty");
    }

    std::shared_ptr<tensor::detail::ContextStorage> storage = ctx.storage();
    if (!storage) {
        throw std::logic_error("runtime::Executor::build: context is moved-from");
    }

    std::vector<ggml_tensor*> raw_outputs;
    raw_outputs.reserve(outputs.size());
    for (const tensor::Tensor& out : outputs) {
        if (!out.defined()) {
            throw std::invalid_argument("runtime::Executor::build: output tensor cannot be undefined");
        }
        raw_outputs.push_back(out.raw());
    }

    std::pair<ggml_context*, ggml_cgraph*> built =
        tensor::Context::build_cgraph_exact(raw_outputs);

    Graph result;
    result.storage_ = storage;
    result.primary_backend_ = backend_;
    result.backends_ = backends_;
    result.graph_ctx_ = built.first;
    result.cgraph_ = built.second;
    result.outputs_ = outputs;
    result.persistent_ = options.persistent;

    if (sched_holder_ != nullptr) {
        if (options.persistent) {
            result.sched_holder_ = std::make_shared<detail::SchedHolder>(backends_);
        } else {
            result.sched_holder_ = sched_holder_;
        }
    } else {
        if (options.persistent) {
            // Persistent graph gets its own Workspace so subsequent 1-shot builds
            // on the Executor's workspace never overwrite persistent graph intermediates.
            result.shared_workspace_ = std::make_shared<Workspace>(backend_);
            result.active_workspace_ = result.shared_workspace_.get();
        } else {
            result.shared_workspace_ = owned_workspace_;
            result.active_workspace_ = active_workspace_;
        }
    }

    const std::unordered_set<const ggml_tensor*> reachable = collect_graph_tensors(raw_outputs);

    std::unordered_map<const ggml_tensor*, ggml_backend_t> pinned_map;
    for (const std::pair<ggml_tensor*, ggml_backend_t>& p : storage->pinned_backends) {
        if (p.first != nullptr && p.second != nullptr) {
            pinned_map[p.first] = p.second;
        }
    }

    if (options.persistent) {
        std::unordered_map<ggml_backend_t, std::vector<ggml_tensor*>> per_backend_static;
        std::unordered_set<const ggml_tensor*> queued;

        auto enqueue_static = [&](ggml_tensor* t) {
            if (t == nullptr || !reachable.contains(t) || !queued.insert(t).second) {
                return;
            }
            ggml_backend_t target = backend_;
            const std::unordered_map<const ggml_tensor*, ggml_backend_t>::const_iterator it =
                pinned_map.find(t);
            if (it != pinned_map.end()) {
                target = it->second;
            }
            per_backend_static[target].push_back(t);
        };

        for (ggml_tensor* in_t : storage->inputs) {
            enqueue_static(in_t);
        }
        for (const tensor::detail::ConstantEntry& centry : storage->constants) {
            enqueue_static(centry.tensor);
        }

        for (const std::pair<const ggml_backend_t, std::vector<ggml_tensor*>>& kv : per_backend_static) {
            ggml_backend_buffer_t buf = allocate_tensors_on_backend(kv.first, kv.second);
            if (buf != nullptr) {
                result.persistent_dev_bufs_.push_back(buf);
            }
        }
    }

    if (result.sched_holder_ != nullptr) {
        ggml_backend_sched_t sched = result.sched_holder_->sched;
        ggml_backend_sched_reset(sched);
        auto assign_leaf_backend = [&](ggml_tensor* t) {
            if (t == nullptr || !reachable.contains(t)) {
                return;
            }
            ggml_backend_t target = backend_;
            const std::unordered_map<const ggml_tensor*, ggml_backend_t>::const_iterator it =
                pinned_map.find(t);
            if (it != pinned_map.end()) {
                target = it->second;
            }
            ggml_backend_sched_set_tensor_backend(sched, t, target);
        };
        for (ggml_tensor* in_t : storage->inputs) {
            assign_leaf_backend(in_t);
        }
        for (const tensor::detail::ConstantEntry& centry : storage->constants) {
            assign_leaf_backend(centry.tensor);
        }
        for (const std::pair<ggml_tensor*, ggml_backend_t>& p : storage->pinned_backends) {
            if (p.first != nullptr && p.second != nullptr) {
                ggml_backend_sched_set_tensor_backend(sched, p.first, p.second);
            }
        }
        if (!ggml_backend_sched_alloc_graph(sched, result.cgraph_)) {
            throw std::runtime_error("runtime::Executor::build: failed multi-backend graph allocation");
        }
    } else {
        if (result.active_workspace_ == nullptr || !result.active_workspace_->alloc(result.cgraph_)) {
            throw std::runtime_error(
                std::string("runtime::Executor::build: failed to allocate graph on backend ") + name());
        }
    }

    // Upload compile-time constants once after buffer allocation.
    for (const tensor::detail::ConstantEntry& entry : storage->constants) {
        ggml_tensor* t = entry.tensor;
        if (t == nullptr || entry.bytes.empty()) {
            continue;
        }
        if (t->buffer != nullptr) {
            ggml_backend_tensor_set(t, entry.bytes.data(), 0, entry.bytes.size());
        } else if (t->data != nullptr) {
            std::memcpy(t->data, entry.bytes.data(), entry.bytes.size());
        }
    }

    if (options.persistent) {
        result.graph_uid_ = ggml_ops_ext::assign_graph_uid(result.cgraph_);

        if (options.enable_pinned_staging && result.sched_holder_ == nullptr) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
            ggml_backend_buffer_type_t host_buft =
                dev != nullptr ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
            if (host_buft != nullptr) {
                std::vector<ggml_tensor*> active_inputs;
                for (ggml_tensor* in_t : storage->inputs) {
                    if (in_t != nullptr && reachable.contains(in_t) && in_t->buffer != nullptr) {
                        active_inputs.push_back(in_t);
                    }
                }
                const size_t n_staging = active_inputs.size() + raw_outputs.size();
                if (n_staging > 0) {
                    ggml_init_params h_init{
                        ggml_tensor_overhead() * (n_staging + 4), nullptr, true};
                    result.host_ctx_ = ggml_init(h_init);
                    if (result.host_ctx_ != nullptr) {
                        std::vector<std::pair<ggml_tensor*, ggml_tensor*>> in_pairs;
                        in_pairs.reserve(active_inputs.size());
                        for (ggml_tensor* in_t : active_inputs) {
                            ggml_tensor* h_t = ggml_new_tensor(
                                result.host_ctx_, in_t->type, ggml_n_dims(in_t), in_t->ne);
                            in_pairs.emplace_back(in_t, h_t);
                        }
                        std::vector<std::pair<ggml_tensor*, ggml_tensor*>> out_pairs;
                        out_pairs.reserve(raw_outputs.size());
                        for (ggml_tensor* out_t : raw_outputs) {
                            ggml_tensor* h_out = ggml_new_tensor(
                                result.host_ctx_, out_t->type, ggml_n_dims(out_t), out_t->ne);
                            out_pairs.emplace_back(out_t, h_out);
                        }
                        result.host_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(
                            result.host_ctx_, host_buft);
                        if (result.host_buf_ != nullptr) {
                            for (const std::pair<ggml_tensor*, ggml_tensor*>& p : in_pairs) {
                                result.host_in_ptrs_[p.first] = p.second->data;
                            }
                            for (const std::pair<ggml_tensor*, ggml_tensor*>& p : out_pairs) {
                                result.host_out_ptrs_[p.first] = p.second->data;
                            }
                        } else {
                            ggml_free(result.host_ctx_);
                            result.host_ctx_ = nullptr;
                        }
                    }
                }
            }
        }
    }

    return result;
}

} // namespace runtime
