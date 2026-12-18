#include "providers/depth_provider.h"
#include "providers/fastdepth/model.h"
#include "domains/vision/transforms/preprocess.h"

#include "runtime/runtime_internal.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "io/gguf.h"
#include "io/load.h"
#include "ops/ops.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "tensor/context.h"
#include "tensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace visual_perception::depth::fastdepth_provider {
namespace {

bool read_string(const gguf_context* metadata, const char* name, std::string& value) {
    const int64_t key = gguf_find_key(metadata, name);
    if (key < 0 || gguf_get_kv_type(metadata, key) != GGUF_TYPE_STRING) return false;
    const char* text = gguf_get_val_str(metadata, key);
    if (!text) return false;
    value = text;
    return true;
}

bool read_uint32(const gguf_context* metadata, const char* name, uint32_t& value) {
    const int64_t key = gguf_find_key(metadata, name);
    if (key < 0 || gguf_get_kv_type(metadata, key) != GGUF_TYPE_UINT32) return false;
    value = gguf_get_val_u32(metadata, key);
    return true;
}

struct Config { uint32_t width = 0; uint32_t height = 0; };

bool read_config(const gguf_context* metadata, Config& config) {
    std::string architecture, normalization, kind;
    return read_string(metadata, "general.architecture", architecture) &&
        architecture == "fastdepth_mobilenet_v1" &&
        read_uint32(metadata, "depth.input.width", config.width) &&
        read_uint32(metadata, "depth.input.height", config.height) &&
        config.width > 0 && config.height > 0 &&
        read_string(metadata, "depth.input.normalization", normalization) &&
        normalization == "zero_to_one" && read_string(metadata, "depth.output.kind", kind) &&
        kind == "metric";
}

std::vector<float> resize_depth(const std::vector<float>& source, uint32_t source_width,
                                uint32_t source_height, uint32_t width, uint32_t height) {
    std::vector<float> output(static_cast<size_t>(width) * height);
    for (uint32_t y = 0; y < height; ++y) {
        const double fy = std::clamp((y + 0.5) * static_cast<double>(source_height) / height - 0.5,
                                     0.0, static_cast<double>(source_height - 1));
        const uint32_t y0 = static_cast<uint32_t>(fy), y1 = std::min(y0 + 1, source_height - 1);
        const float wy = static_cast<float>(fy - y0);
        for (uint32_t x = 0; x < width; ++x) {
            const double fx = std::clamp((x + 0.5) * static_cast<double>(source_width) / width - 0.5,
                                         0.0, static_cast<double>(source_width - 1));
            const uint32_t x0 = static_cast<uint32_t>(fx), x1 = std::min(x0 + 1, source_width - 1);
            const float wx = static_cast<float>(fx - x0);
            auto at = [&](uint32_t sx, uint32_t sy) { return source[static_cast<size_t>(sy) * source_width + sx]; };
            const float top = at(x0, y0) + wx * (at(x1, y0) - at(x0, y0));
            const float bottom = at(x0, y1) + wx * (at(x1, y1) - at(x0, y1));
            output[static_cast<size_t>(y) * width + x] = std::max(0.0f, top + wy * (bottom - top));
        }
    }
    return output;
}

class Model;
class Session final : public ::depth::IDepthSession {
public:
    explicit Session(std::shared_ptr<Model> model) : model_(std::move(model)) {}
    bool estimate(const ::depth::Request& request, ::depth::Result& result) override;
private:
    std::shared_ptr<Model> model_;
};

class Model final : public ::depth::IDepthModel, public std::enable_shared_from_this<Model> {
public:
    Model(ggml_backend_t backend, Config config,
          std::unique_ptr<visual_perception::depth::fastdepth::Model> network)
        : backend_(backend), config_(config), network_(std::move(network)) {}
    ~Model() override {
        network_.reset();
        if (backend_) ggml_backend_free(backend_);
    }
    std::unique_ptr<::depth::IDepthSession> create_session() override {
        return std::make_unique<Session>(shared_from_this());
    }
    depth_capabilities capabilities() const override { return {true, false, true}; }
    bool run(const ::depth::Request& request, ::depth::Result& result) {
        if (!request.image || request.task != DEPTH_TASK_MONOCULAR || request.right) return false;
        std::vector<float> pixels;
        if (!domains::vision::resize_rgb8_planar(request.image->data, request.image->width,
                request.image->height, request.image->channels, config_.width, config_.height,
                pixels)) return false;
        try {
            tensor::Context context(backend_);
            tensor::Tensor input = context.input<float>(
                "depth.input",
                {1, 3, static_cast<int64_t>(config_.height), static_cast<int64_t>(config_.width)});
            tensor::Tensor output = network_->forward(context, input);
            if (!output.defined() || output.ndim() != 4 || output.size(1) != 1 ||
                output.size(2) != static_cast<int64_t>(config_.height) ||
                output.size(3) != static_cast<int64_t>(config_.width)) {
                return false;
            }
            runtime::Executor executor(backend_);
            runtime::Graph graph = executor.build(context, output);
            graph.set_input(input, pixels);
            graph.run();
            std::vector<float> values = graph.read_output<float>(output);
            result.width = request.image->width;
            result.height = request.image->height;
            result.kind = DEPTH_MAP_METRIC;
            result.values = resize_depth(values, config_.width, config_.height,
                                         result.width, result.height);
            return true;
        } catch (const std::exception& exception) {
            std::cerr << "[FastDepth] inference failed: " << exception.what() << '\n';
            return false;
        }
    }
private:
    ggml_backend_t backend_ = nullptr;
    Config config_;
    std::unique_ptr<visual_perception::depth::fastdepth::Model> network_;
};

bool Session::estimate(const ::depth::Request& request, ::depth::Result& result) {
    return model_ && model_->run(request, result);
}

class Provider final : public ::depth::IDepthProvider {
public:
    const char* name() const override { return "fastdepth"; }
    std::shared_ptr<::depth::IDepthModel> load(
        const std::string& path, const ::depth::RuntimeConfig& runtime) const override {
        ggml_backend_t backend = runtime::create_backend(runtime.device, runtime.n_threads);
        if (!backend) return nullptr;
        try {
            io::GGUFSource source(path);
            Config config;
            if (!read_config(source.metadata_context(), config)) {
                std::cerr << "[FastDepth] invalid metadata\n";
                ggml_backend_free(backend); return nullptr;
            }
            auto network = std::make_unique<visual_perception::depth::fastdepth::Model>();
            io::LoadResult loaded = io::load_into(*network, source, backend);
            if (!loaded) {
                std::cerr << "[FastDepth] " << loaded.error << '\n';
                ggml_backend_free(backend); return nullptr;
            }
            network->to(backend);
            return std::make_shared<Model>(backend, config, std::move(network));
        } catch (const std::exception& exception) {
            std::cerr << "[FastDepth] model load failed: " << exception.what() << '\n';
            ggml_backend_free(backend); return nullptr;
        }
    }
};

[[maybe_unused]] const bool registered = [] {
    ::depth::ProviderRegistry::get().register_architecture(
        "fastdepth_mobilenet_v1", [] { return std::make_unique<Provider>(); });
    return true;
}();

} // namespace
} // namespace visual_perception::depth::fastdepth_provider
