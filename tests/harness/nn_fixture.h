#pragma once

#include "ggml-backend.h"
#include "nn/io/source.h"
#include "nn/nn.h"

#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace testing {

class MemorySource final : public nn::io::Source {
public:
    void add(nn::io::TensorInfo info, std::vector<uint8_t> bytes) {
        if (info.bytes != bytes.size()) {
            throw std::invalid_argument("MemorySource: byte count mismatch");
        }
        indices_[info.name] = infos_.size();
        infos_.push_back(std::move(info));
        bytes_.push_back(std::move(bytes));
    }

    void add(
        const std::string& name, ggml_type st, const nn::Shape& shape, std::vector<uint8_t> bytes
    ) {
        nn::io::TensorInfo info;
        info.name = name;
        info.storage_type = st;
        info.storage_shape = shape;
        info.logical_shape = shape;
        info.bytes = bytes.size();
        add(std::move(info), std::move(bytes));
    }

    size_t size() const override { return infos_.size(); }
    const nn::io::TensorInfo& info(size_t index) const override { return infos_.at(index); }
    std::optional<size_t> find(std::string_view name) const override {
        const auto it = indices_.find(std::string(name));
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
    std::vector<nn::io::TensorInfo> infos_;
    std::vector<std::vector<uint8_t>> bytes_;
    std::unordered_map<std::string, size_t> indices_;
};

inline std::vector<float> run_single_tensor_graph(
    ggml_backend_t backend, nn::Context& ctx, ggml_tensor* out
) {
    ggml_cgraph* gf = ctx.build(out);
    nn::Workspace ws(backend);
    nn::Executor exec(backend, &ws, ctx.compute_policy());
    exec.prepare(ctx, gf);
    ctx.materialize();
    exec.compute(ctx, gf);
    exec.synchronize();

    std::vector<float> host(static_cast<size_t>(ggml_nelements(out)), 0.0f);
    ggml_backend_tensor_get(out, host.data(), 0, host.size() * sizeof(float));
    return host;
}

} // namespace testing
