#pragma once

#include "ggml-backend.h"
#include "io/source.h"
#include "nn/nn.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/workspace.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace testing {

class MemorySource final : public io::Source {
public:
    void add(io::TensorInfo info, std::vector<uint8_t> bytes) {
        if (info.bytes != bytes.size()) {
            throw std::invalid_argument("MemorySource: byte count mismatch");
        }
        indices_[info.name] = infos_.size();
        infos_.push_back(std::move(info));
        bytes_.push_back(std::move(bytes));
    }

    void add(
        const std::string& name,
        ggml_type st,
        const tensor::Shape& shape,
        std::vector<uint8_t> bytes) {
        io::TensorInfo info;
        info.name = name;
        info.storage_type = st;
        info.storage_shape = shape;
        info.logical_shape = shape;
        info.bytes = bytes.size();
        add(std::move(info), std::move(bytes));
    }

    size_t size() const override { return infos_.size(); }
    const io::TensorInfo& info(size_t index) const override { return infos_.at(index); }
    std::optional<size_t> find(std::string_view name) const override {
        const std::unordered_map<std::string, size_t>::const_iterator it =
            indices_.find(std::string(name));
        return it == indices_.end() ? std::nullopt : std::optional<size_t>(it->second);
    }
    bool read(size_t index, size_t offset, void* destination, size_t bytes) override {
        if (index >= bytes_.size() || offset > bytes_[index].size() ||
            bytes > bytes_[index].size() - offset) {
            return false;
        }
        if (bytes > 0) {
            std::memcpy(destination, bytes_[index].data() + offset, bytes);
        }
        return true;
    }

private:
    std::vector<io::TensorInfo> infos_;
    std::vector<std::vector<uint8_t>> bytes_;
    std::unordered_map<std::string, size_t> indices_;
};

inline std::vector<float> run_single_tensor_graph(
    ggml_backend_t backend,
    tensor::Context& ctx,
    const tensor::Tensor& out) {
    runtime::Workspace ws(backend);
    runtime::Executor exec(backend, &ws, ctx.compute_policy());
    runtime::Graph graph = exec.build(ctx, out);
    graph.run();
    return graph.read_output<float>(out);
}

} // namespace testing
