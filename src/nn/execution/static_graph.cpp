#include "nn/execution/static_graph.h"
#include "ops/ops.h"

#include <cstring>
#include <utility>

namespace nn {

StaticGraph::StaticGraph(ggml_backend_t backend, ComputePolicy policy, size_t graph_mem_bytes) {
    if (!init(backend, policy, graph_mem_bytes)) {
        throw std::runtime_error("failed to initialize nn::StaticGraph");
    }
}

StaticGraph::~StaticGraph() {
    reset();
}

StaticGraph::StaticGraph(StaticGraph&& other) noexcept
    : backend_(std::exchange(other.backend_, nullptr)),
      policy_(other.policy_),
      dev_ctx_(std::exchange(other.dev_ctx_, nullptr)),
      dev_buf_(std::exchange(other.dev_buf_, nullptr)),
      inputs_(std::move(other.inputs_)),
      host_ctx_(std::exchange(other.host_ctx_, nullptr)),
      host_buf_(std::exchange(other.host_buf_, nullptr)),
      host_ptrs_(std::move(other.host_ptrs_)),
      host_out_ptrs_(std::move(other.host_out_ptrs_)),
      graph_ctx_(std::move(other.graph_ctx_)),
      graph_(std::exchange(other.graph_, nullptr)),
      graph_uid_(std::exchange(other.graph_uid_, 0)),
      outputs_(std::move(other.outputs_)),
      executor_(std::move(other.executor_)) {}

StaticGraph& StaticGraph::operator=(StaticGraph&& other) noexcept {
    if (this == &other) return *this;
    reset();
    backend_ = std::exchange(other.backend_, nullptr);
    policy_ = other.policy_;
    dev_ctx_ = std::exchange(other.dev_ctx_, nullptr);
    dev_buf_ = std::exchange(other.dev_buf_, nullptr);
    inputs_ = std::move(other.inputs_);
    host_ctx_ = std::exchange(other.host_ctx_, nullptr);
    host_buf_ = std::exchange(other.host_buf_, nullptr);
    host_ptrs_ = std::move(other.host_ptrs_);
    host_out_ptrs_ = std::move(other.host_out_ptrs_);
    graph_ctx_ = std::move(other.graph_ctx_);
    graph_ = std::exchange(other.graph_, nullptr);
    graph_uid_ = std::exchange(other.graph_uid_, 0);
    outputs_ = std::move(other.outputs_);
    executor_ = std::move(other.executor_);
    return *this;
}

void StaticGraph::reset() noexcept {
    executor_.reset();
    graph_ = nullptr;
    graph_uid_ = 0;
    outputs_.clear();
    graph_ctx_.reset();
    host_ptrs_.clear();
    host_out_ptrs_.clear();
    if (host_buf_) {
        ggml_backend_buffer_free(host_buf_);
        host_buf_ = nullptr;
    }
    if (host_ctx_) {
        ggml_free(host_ctx_);
        host_ctx_ = nullptr;
    }
    inputs_.clear();
    if (dev_buf_) {
        ggml_backend_buffer_free(dev_buf_);
        dev_buf_ = nullptr;
    }
    if (dev_ctx_) {
        ggml_free(dev_ctx_);
        dev_ctx_ = nullptr;
    }
    backend_ = nullptr;
}

bool StaticGraph::init(ggml_backend_t backend, ComputePolicy policy, size_t graph_mem_bytes) {
    reset();
    if (!backend) return false;
    backend_ = backend;
    policy_ = policy;

    ggml_init_params d_init{ggml_tensor_overhead() * 32, nullptr, true};
    dev_ctx_ = ggml_init(d_init);
    if (!dev_ctx_) {
        reset();
        return false;
    }
    graph_ctx_ = std::make_unique<Context>(graph_mem_bytes, backend_, true);
    graph_ctx_->set_compute_policy(policy_);
    return true;
}

ggml_tensor* StaticGraph::add_input(const std::string& name, const Shape& shape, ggml_type type) {
    if (!dev_ctx_ || dev_buf_) {
        throw std::logic_error("cannot add_input after allocate_inputs() or before init()");
    }
    Shape normalized = shape.empty() ? Shape{1} : shape;
    if (normalized.size() > GGML_MAX_DIMS) {
        throw std::invalid_argument("StaticGraph input shape exceeds GGML_MAX_DIMS");
    }
    ggml_tensor* t = ggml_new_tensor(dev_ctx_, type, static_cast<int>(normalized.size()), normalized.data());
    if (!t) {
        throw std::runtime_error("failed to create StaticGraph input tensor");
    }
    if (!name.empty()) {
        ggml_set_name(t, name.c_str());
    }
    inputs_.push_back(t);
    return t;
}

bool StaticGraph::allocate_inputs() {
    if (!dev_ctx_ || !backend_) return false;
    if (dev_buf_) return true;
    if (inputs_.empty()) return true;
    dev_buf_ = ggml_backend_alloc_ctx_tensors(dev_ctx_, backend_);
    return dev_buf_ != nullptr;
}

Context& StaticGraph::context() {
    if (!graph_ctx_) throw std::logic_error("StaticGraph is not initialized");
    return *graph_ctx_;
}

const Context& StaticGraph::context() const {
    if (!graph_ctx_) throw std::logic_error("StaticGraph is not initialized");
    return *graph_ctx_;
}

bool StaticGraph::compile(
    ggml_tensor* output,
    size_t max_nodes,
    Workspace* shared_workspace,
    bool enable_pinned_staging
) {
    if (!output) return false;
    return compile(std::vector<ggml_tensor*>{output}, max_nodes, shared_workspace, enable_pinned_staging);
}

bool StaticGraph::compile(
    const std::vector<ggml_tensor*>& outputs,
    size_t max_nodes,
    Workspace* shared_workspace,
    bool enable_pinned_staging
) {
    if (!graph_ctx_ || !backend_ || outputs.empty()) return false;
    for (ggml_tensor* o : outputs) {
        if (!o) return false;
    }
    if (!inputs_.empty() && !dev_buf_ && !allocate_inputs()) return false;

    outputs_ = outputs;
    graph_ = graph_ctx_->create_graph(max_nodes);
    if (!graph_) return false;
    for (ggml_tensor* out_t : outputs_) {
        ggml_set_output(out_t);
        graph_ctx_->expand(graph_, out_t);
    }
    graph_uid_ = ggml_ops_ext::assign_graph_uid(graph_);

    executor_ = std::make_unique<Executor>(backend_, shared_workspace, policy_);
    executor_->prepare(*graph_ctx_, graph_);
    graph_ctx_->materialize();

    if (enable_pinned_staging) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
        ggml_backend_buffer_type_t host_buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (host_buft) {
            const size_t n_tensors = inputs_.size() + outputs_.size();
            ggml_init_params h_init{ggml_tensor_overhead() * (n_tensors + 4), nullptr, true};
            host_ctx_ = ggml_init(h_init);
            if (host_ctx_) {
                std::vector<std::pair<ggml_tensor*, ggml_tensor*>> in_pairs;
                in_pairs.reserve(inputs_.size());
                for (ggml_tensor* in_t : inputs_) {
                    ggml_tensor* h_t = ggml_new_tensor(
                        host_ctx_, in_t->type, ggml_n_dims(in_t), in_t->ne);
                    in_pairs.emplace_back(in_t, h_t);
                }
                std::vector<std::pair<ggml_tensor*, ggml_tensor*>> out_pairs;
                out_pairs.reserve(outputs_.size());
                for (ggml_tensor* out_t : outputs_) {
                    ggml_tensor* h_out = ggml_new_tensor(
                        host_ctx_, out_t->type, ggml_n_dims(out_t), out_t->ne);
                    out_pairs.emplace_back(out_t, h_out);
                }
                host_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(host_ctx_, host_buft);
                if (host_buf_) {
                    for (const auto& p : in_pairs) {
                        host_ptrs_[p.first] = p.second->data;
                    }
                    for (const auto& p : out_pairs) {
                        host_out_ptrs_[p.first] = p.second->data;
                    }
                } else {
                    ggml_free(host_ctx_);
                    host_ctx_ = nullptr;
                }
            }
        }
    }
    return true;
}

void StaticGraph::set_input(ggml_tensor* input, const void* data, size_t nbytes) {
    if (!input || !data || nbytes == 0) return;
    if (auto it = host_ptrs_.find(input); it != host_ptrs_.end() && it->second != nullptr) {
        std::memcpy(it->second, data, nbytes);
        ggml_backend_tensor_set(input, it->second, 0, nbytes);
    } else {
        ggml_backend_tensor_set(input, data, 0, nbytes);
    }
}

void StaticGraph::compute() {
    if (!executor_ || !graph_ctx_ || !graph_) {
        throw std::logic_error("StaticGraph must be compiled before compute()");
    }
    executor_->compute(*graph_ctx_, graph_);
}

void StaticGraph::synchronize() {
    if (!executor_) {
        throw std::logic_error("StaticGraph must be compiled before synchronize()");
    }
    executor_->synchronize();
}

void StaticGraph::read_output(ggml_tensor* target, void* dst, size_t nbytes) {
    if (!target || !dst || nbytes == 0) return;
    if (auto it = host_out_ptrs_.find(target); it != host_out_ptrs_.end() && it->second != nullptr) {
        ggml_backend_tensor_get(target, it->second, 0, nbytes);
        std::memcpy(dst, it->second, nbytes);
    } else {
        ggml_backend_tensor_get(target, dst, 0, nbytes);
    }
}

void StaticGraph::read_output_at(size_t index, void* dst, size_t nbytes) {
    if (index >= outputs_.size()) {
        throw std::out_of_range("StaticGraph::read_output_at: output index out of range");
    }
    read_output(outputs_[index], dst, nbytes);
}

void StaticGraph::read_output(void* dst, size_t nbytes) {
    if (outputs_.empty()) return;
    read_output(outputs_.front(), dst, nbytes);
}

void StaticGraph::compute_and_read(void* dst, size_t nbytes) {
    compute();
    synchronize();
    read_output(dst, nbytes);
}

} // namespace nn
