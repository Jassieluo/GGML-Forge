#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "runtime/policy.h"
#include "runtime/workspace.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace runtime {

struct BuildOptions {
    bool persistent = false;
    bool enable_pinned_staging = true;
};

namespace detail {

struct SchedHolder {
    std::vector<ggml_backend_t> backends;
    ggml_backend_sched_t sched = nullptr;

    explicit SchedHolder(std::vector<ggml_backend_t> backend_list);
    ~SchedHolder();

    SchedHolder(const SchedHolder&) = delete;
    SchedHolder& operator=(const SchedHolder&) = delete;
};

} // namespace detail

class Graph {
public:
    Graph() = default;
    ~Graph();

    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    Graph(Graph&& other) noexcept;
    Graph& operator=(Graph&& other) noexcept;

    bool is_valid() const noexcept { return cgraph_ != nullptr; }
    explicit operator bool() const noexcept { return is_valid(); }

    bool is_persistent() const noexcept { return persistent_; }
    ggml_cgraph* raw_graph() const noexcept { return cgraph_; }
    int node_count() const noexcept { return cgraph_ != nullptr ? ggml_graph_n_nodes(cgraph_) : 0; }
    uint64_t graph_uid() const noexcept { return graph_uid_; }
    const std::vector<tensor::Tensor>& outputs() const noexcept { return outputs_; }

    void set_input(const tensor::Tensor& input, const void* data, size_t nbytes);

    template <typename T>
    void set_input(const tensor::Tensor& input, std::span<const T> data) {
        check_typed_tensor<T>(input, data.size(), "runtime::Graph::set_input");
        set_input(input, static_cast<const void*>(data.data()), data.size() * sizeof(T));
    }

    template <typename T>
    void set_input(const tensor::Tensor& input, const std::vector<T>& data) {
        check_typed_tensor<T>(input, data.size(), "runtime::Graph::set_input");
        set_input(input, static_cast<const void*>(data.data()), data.size() * sizeof(T));
    }

    template <typename T>
    void set_input(const tensor::Tensor& input, const T* data, size_t count) {
        check_typed_tensor<T>(input, count, "runtime::Graph::set_input");
        set_input(input, static_cast<const void*>(data), count * sizeof(T));
    }

    void run();

    void read_output(const tensor::Tensor& output, void* dst, size_t nbytes) const;

    template <typename T>
    void read_output(const tensor::Tensor& output, T* dst, size_t count) const {
        check_typed_tensor<T>(output, count, "runtime::Graph::read_output");
        read_output(output, static_cast<void*>(dst), count * sizeof(T));
    }

    template <typename T>
    void read_output(const tensor::Tensor& output, std::span<T> dst) const {
        check_typed_tensor<T>(output, dst.size(), "runtime::Graph::read_output");
        read_output(output, static_cast<void*>(dst.data()), dst.size() * sizeof(T));
    }

    template <typename T>
    std::vector<T> read_output(const tensor::Tensor& output) const {
        if (!output.defined()) {
            throw std::invalid_argument("runtime::Graph::read_output: undefined output tensor");
        }
        const int64_t numel = output.numel();
        const size_t count = static_cast<size_t>(numel);
        check_typed_tensor<T>(output, count, "runtime::Graph::read_output");
        std::vector<T> out(count);
        if (count > 0) {
            read_output(output, static_cast<void*>(out.data()), count * sizeof(T));
        }
        return out;
    }

    template <typename T>
    std::vector<T> read_output() const {
        return read_output<T>(single_output());
    }

    template <typename T>
    void read_output(T* dst, size_t count) const {
        read_output<T>(single_output(), dst, count);
    }

    template <typename T>
    void read_output(std::span<T> dst) const {
        read_output<T>(single_output(), dst);
    }

    void reset() noexcept;

private:
    friend class Executor;

    std::shared_ptr<tensor::detail::ContextStorage> storage_;
    ggml_backend_t primary_backend_ = nullptr;
    std::vector<ggml_backend_t> backends_;
    std::shared_ptr<Workspace> shared_workspace_;
    Workspace* active_workspace_ = nullptr;
    std::shared_ptr<detail::SchedHolder> sched_holder_;

    ggml_context* graph_ctx_ = nullptr;
    ggml_cgraph* cgraph_ = nullptr;
    std::vector<tensor::Tensor> outputs_;
    bool persistent_ = false;
    uint64_t graph_uid_ = 0;

    std::vector<ggml_backend_buffer_t> persistent_dev_bufs_;
    ggml_context* host_ctx_ = nullptr;
    ggml_backend_buffer_t host_buf_ = nullptr;
    std::unordered_map<const ggml_tensor*, void*> host_in_ptrs_;
    std::unordered_map<const ggml_tensor*, void*> host_out_ptrs_;

    const tensor::Tensor& single_output() const;

    template <typename T>
    static void check_typed_tensor(
        const tensor::Tensor& t, size_t count, const char* op_name
    ) {
        if (!t.defined()) {
            throw std::invalid_argument(std::string(op_name) + ": tensor is undefined");
        }
        if (t.dtype() != tensor::Context::type_of<T>()) {
            throw std::invalid_argument(
                std::string(op_name) + ": tensor dtype does not match requested C++ type");
        }
        const size_t expected_count = static_cast<size_t>(t.numel());
        if (count != expected_count) {
            throw std::invalid_argument(
                std::string(op_name) + ": element count mismatch (expected " +
                std::to_string(expected_count) + ", got " + std::to_string(count) + ")");
        }
    }
};

} // namespace runtime
