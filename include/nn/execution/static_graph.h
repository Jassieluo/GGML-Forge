#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "nn/core/context.h"
#include "nn/core/executor.h"
#include "nn/core/types.h"
#include "nn/core/workspace.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace nn {

// Owns dedicated device input buffers (immune to gallocr buffer reuse across
// iterations), optional pinned host staging buffers, compiled graph UID for
// Persistent CUDA Graph reuse, and a bound Executor.
class StaticGraph {
public:
    StaticGraph() = default;
    explicit StaticGraph(
        ggml_backend_t backend,
        ComputePolicy policy = ComputePolicy::default_policy(),
        size_t graph_mem_bytes = 32 * 1024 * 1024);
    ~StaticGraph();

    StaticGraph(const StaticGraph&) = delete;
    StaticGraph& operator=(const StaticGraph&) = delete;
    StaticGraph(StaticGraph&& other) noexcept;
    StaticGraph& operator=(StaticGraph&& other) noexcept;

    bool init(
        ggml_backend_t backend,
        ComputePolicy policy = ComputePolicy::default_policy(),
        size_t graph_mem_bytes = 32 * 1024 * 1024);

    ggml_tensor* add_input(const std::string& name, const Shape& shape, ggml_type type);

    template <typename T>
    ggml_tensor* add_input(const std::string& name, const Shape& shape) {
        return add_input(name, shape, cpp_type<T>());
    }

    bool allocate_inputs();

    Context& context();
    const Context& context() const;

    bool compile(
        ggml_tensor* output,
        size_t max_nodes = 8192,
        Workspace* shared_workspace = nullptr,
        bool enable_pinned_staging = true);

    bool compile(
        const std::vector<ggml_tensor*>& outputs,
        size_t max_nodes = 8192,
        Workspace* shared_workspace = nullptr,
        bool enable_pinned_staging = true);

    void set_input(ggml_tensor* input, const void* data, size_t nbytes);

    template <typename T>
    void set_input(ggml_tensor* input, const T* data, size_t count) {
        set_input(input, static_cast<const void*>(data), count * sizeof(T));
    }

    void compute();
    void synchronize();
    void read_output(void* dst, size_t nbytes);
    void read_output_at(size_t index, void* dst, size_t nbytes);
    void read_output(ggml_tensor* target, void* dst, size_t nbytes);

    template <typename T>
    void read_output(T* dst, size_t count) {
        read_output(static_cast<void*>(dst), count * sizeof(T));
    }

    template <typename T>
    void read_output_at(size_t index, T* dst, size_t count) {
        read_output_at(index, static_cast<void*>(dst), count * sizeof(T));
    }

    template <typename T>
    void read_output(ggml_tensor* target, T* dst, size_t count) {
        read_output(target, static_cast<void*>(dst), count * sizeof(T));
    }

    void compute_and_read(void* dst, size_t nbytes);

    template <typename T>
    void compute_and_read(T* dst, size_t count) {
        compute_and_read(static_cast<void*>(dst), count * sizeof(T));
    }

    bool is_compiled() const noexcept { return executor_ != nullptr && graph_ != nullptr; }
    ggml_backend_t backend() const noexcept { return backend_; }
    ggml_tensor* output() const noexcept { return outputs_.empty() ? nullptr : outputs_.front(); }
    const std::vector<ggml_tensor*>& outputs() const noexcept { return outputs_; }
    ggml_cgraph* graph() const noexcept { return graph_; }
    uint64_t graph_uid() const noexcept { return graph_uid_; }
    void reset() noexcept;

private:
    template <typename T>
    static constexpr ggml_type cpp_type() {
        if constexpr (std::is_same_v<T, float>) return GGML_TYPE_F32;
        else if constexpr (std::is_same_v<T, ggml_fp16_t>) return GGML_TYPE_F16;
        else if constexpr (std::is_same_v<T, int8_t>) return GGML_TYPE_I8;
        else if constexpr (std::is_same_v<T, int16_t>) return GGML_TYPE_I16;
        else if constexpr (std::is_same_v<T, int32_t>) return GGML_TYPE_I32;
        else if constexpr (std::is_same_v<T, int64_t>) return GGML_TYPE_I64;
        else static_assert(!std::is_same_v<T, T>, "unsupported nn::StaticGraph input type");
    }

    ggml_backend_t backend_ = nullptr;
    ComputePolicy policy_{};
    ggml_context* dev_ctx_ = nullptr;
    ggml_backend_buffer_t dev_buf_ = nullptr;
    std::vector<ggml_tensor*> inputs_;

    ggml_context* host_ctx_ = nullptr;
    ggml_backend_buffer_t host_buf_ = nullptr;
    std::unordered_map<ggml_tensor*, void*> host_ptrs_;
    std::unordered_map<ggml_tensor*, void*> host_out_ptrs_;

    std::unique_ptr<Context> graph_ctx_;
    ggml_cgraph* graph_ = nullptr;
    uint64_t graph_uid_ = 0;
    std::vector<ggml_tensor*> outputs_;
    std::unique_ptr<Executor> executor_;
};

} // namespace nn
