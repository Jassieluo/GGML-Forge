#include "runtime/graph.h"
#include "ops/kernel.h"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace runtime {

namespace detail {

SchedHolder::SchedHolder(std::vector<ggml_backend_t> backend_list)
    : backends(std::move(backend_list)) {
    sched = ggml_backend_sched_new(
        backends.data(), nullptr, static_cast<int>(backends.size()),
        GGML_DEFAULT_GRAPH_SIZE, false, true);
    if (sched == nullptr) {
        throw std::runtime_error("failed to create multi-backend ggml_backend_sched");
    }
}

SchedHolder::~SchedHolder() {
    if (sched != nullptr) {
        ggml_backend_sched_free(sched);
        sched = nullptr;
    }
}

} // namespace detail

Graph::~Graph() {
    reset();
}

Graph::Graph(Graph&& other) noexcept
    : storage_(std::move(other.storage_)),
      primary_backend_(std::exchange(other.primary_backend_, nullptr)),
      backends_(std::move(other.backends_)),
      shared_workspace_(std::move(other.shared_workspace_)),
      active_workspace_(std::exchange(other.active_workspace_, nullptr)),
      sched_holder_(std::move(other.sched_holder_)),
      graph_ctx_(std::exchange(other.graph_ctx_, nullptr)),
      cgraph_(std::exchange(other.cgraph_, nullptr)),
      outputs_(std::move(other.outputs_)),
      persistent_(std::exchange(other.persistent_, false)),
      graph_uid_(std::exchange(other.graph_uid_, 0)),
      persistent_dev_bufs_(std::move(other.persistent_dev_bufs_)),
      host_ctx_(std::exchange(other.host_ctx_, nullptr)),
      host_buf_(std::exchange(other.host_buf_, nullptr)),
      host_in_ptrs_(std::move(other.host_in_ptrs_)),
      host_out_ptrs_(std::move(other.host_out_ptrs_)) {}

Graph& Graph::operator=(Graph&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    reset();
    storage_ = std::move(other.storage_);
    primary_backend_ = std::exchange(other.primary_backend_, nullptr);
    backends_ = std::move(other.backends_);
    shared_workspace_ = std::move(other.shared_workspace_);
    active_workspace_ = std::exchange(other.active_workspace_, nullptr);
    sched_holder_ = std::move(other.sched_holder_);
    graph_ctx_ = std::exchange(other.graph_ctx_, nullptr);
    cgraph_ = std::exchange(other.cgraph_, nullptr);
    outputs_ = std::move(other.outputs_);
    persistent_ = std::exchange(other.persistent_, false);
    graph_uid_ = std::exchange(other.graph_uid_, 0);
    persistent_dev_bufs_ = std::move(other.persistent_dev_bufs_);
    host_ctx_ = std::exchange(other.host_ctx_, nullptr);
    host_buf_ = std::exchange(other.host_buf_, nullptr);
    host_in_ptrs_ = std::move(other.host_in_ptrs_);
    host_out_ptrs_ = std::move(other.host_out_ptrs_);
    return *this;
}

void Graph::reset() noexcept {
    host_in_ptrs_.clear();
    host_out_ptrs_.clear();
    if (host_buf_ != nullptr) {
        ggml_backend_buffer_free(host_buf_);
        host_buf_ = nullptr;
    }
    if (host_ctx_ != nullptr) {
        ggml_free(host_ctx_);
        host_ctx_ = nullptr;
    }
    for (ggml_backend_buffer_t buf : persistent_dev_bufs_) {
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
        }
    }
    persistent_dev_bufs_.clear();
    cgraph_ = nullptr;
    if (graph_ctx_ != nullptr) {
        ggml_free(graph_ctx_);
        graph_ctx_ = nullptr;
    }
    outputs_.clear();
    persistent_ = false;
    graph_uid_ = 0;
    sched_holder_.reset();
    active_workspace_ = nullptr;
    shared_workspace_.reset();
    backends_.clear();
    primary_backend_ = nullptr;
    storage_.reset();
}

const tensor::Tensor& Graph::single_output() const {
    if (outputs_.empty()) {
        throw std::logic_error("runtime::Graph has no outputs");
    }
    if (outputs_.size() != 1) {
        throw std::logic_error(
            "runtime::Graph has multiple outputs; specify target tensor explicitly");
    }
    return outputs_.front();
}

void Graph::set_input(const tensor::Tensor& input, const void* data, size_t nbytes) {
    if (!is_valid()) {
        throw std::logic_error("runtime::Graph::set_input: graph is not initialized");
    }
    if (!input.defined()) {
        throw std::invalid_argument("runtime::Graph::set_input: input tensor is undefined");
    }
    ggml_tensor* raw = input.raw();
    if (nbytes != ggml_nbytes(raw)) {
        throw std::invalid_argument(
            "runtime::Graph::set_input: byte count mismatch (expected " +
            std::to_string(ggml_nbytes(raw)) + ", got " + std::to_string(nbytes) + ")");
    }
    if (nbytes == 0) {
        return;
    }
    if (data == nullptr) {
        throw std::invalid_argument("runtime::Graph::set_input: data pointer cannot be null");
    }

    const std::unordered_map<const ggml_tensor*, void*>::const_iterator it =
        host_in_ptrs_.find(raw);
    if (it != host_in_ptrs_.end() && it->second != nullptr && raw->buffer != nullptr) {
        std::memcpy(it->second, data, nbytes);
        ggml_backend_tensor_set(raw, it->second, 0, nbytes);
    } else if (raw->buffer != nullptr) {
        ggml_backend_tensor_set(raw, data, 0, nbytes);
    } else if (raw->data != nullptr) {
        std::memcpy(raw->data, data, nbytes);
    } else {
        throw std::logic_error("runtime::Graph::set_input: input tensor is not allocated");
    }
}

void Graph::run() {
    if (!is_valid()) {
        throw std::logic_error("runtime::Graph::run: graph is not initialized");
    }
    if (sched_holder_ != nullptr) {
        const ggml_status status = ggml_ops_ext::ops_backend_sched_graph_compute(
            sched_holder_->sched, cgraph_);
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error(
                "backend sched graph compute failed with ggml status " +
                std::to_string(static_cast<int>(status)));
        }
        for (ggml_backend_t b : sched_holder_->backends) {
            if (b != nullptr) {
                ggml_backend_synchronize(b);
            }
        }
    } else {
        const ggml_status status = ggml_ops_ext::ops_backend_graph_compute(
            primary_backend_, cgraph_);
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error(
                "backend graph compute failed with ggml status " +
                std::to_string(static_cast<int>(status)));
        }
        ggml_backend_synchronize(primary_backend_);
    }
}

void Graph::read_output(const tensor::Tensor& output, void* dst, size_t nbytes) const {
    if (!is_valid()) {
        throw std::logic_error("runtime::Graph::read_output: graph is not initialized");
    }
    if (!output.defined()) {
        throw std::invalid_argument("runtime::Graph::read_output: output tensor is undefined");
    }
    const ggml_tensor* raw = output.raw();
    if (nbytes != ggml_nbytes(raw)) {
        throw std::invalid_argument(
            "runtime::Graph::read_output: byte count mismatch (expected " +
            std::to_string(ggml_nbytes(raw)) + ", got " + std::to_string(nbytes) + ")");
    }
    if (nbytes == 0) {
        return;
    }
    if (dst == nullptr) {
        throw std::invalid_argument("runtime::Graph::read_output: destination pointer cannot be null");
    }

    const std::unordered_map<const ggml_tensor*, void*>::const_iterator it =
        host_out_ptrs_.find(raw);
    if (it != host_out_ptrs_.end() && it->second != nullptr && raw->buffer != nullptr) {
        ggml_backend_tensor_get(raw, it->second, 0, nbytes);
        std::memcpy(dst, it->second, nbytes);
    } else if (raw->buffer != nullptr) {
        ggml_backend_tensor_get(raw, dst, 0, nbytes);
    } else if (raw->data != nullptr) {
        std::memcpy(dst, raw->data, nbytes);
    } else {
        throw std::logic_error("runtime::Graph::read_output: output tensor is not allocated");
    }
}

} // namespace runtime
