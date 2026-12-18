#include "providers/classification_provider.h"
#include "providers/yolo/v8/classification_model.h"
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
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace visual_perception::classification::yolo {
namespace {

namespace model_v8 = visual_perception::yolo::v8::classification;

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

bool read_labels(const gguf_context* metadata, uint32_t class_count,
                 std::vector<std::string>& labels) {
    const int64_t key = gguf_find_key(metadata, "classification.labels");
    if (key < 0 || gguf_get_kv_type(metadata, key) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(metadata, key) != GGUF_TYPE_STRING ||
        gguf_get_arr_n(metadata, key) != class_count) return false;
    labels.clear();
    labels.reserve(class_count);
    for (uint32_t index = 0; index < class_count; ++index) {
        const char* label = gguf_get_arr_str(metadata, key, index);
        if (!label) return false;
        labels.emplace_back(label);
    }
    return true;
}

struct ModelConfig {
    uint32_t input_width = 0;
    uint32_t input_height = 0;
    uint32_t class_count = 0;
    std::vector<std::string> labels;
};

bool read_model_config(const gguf_context* metadata, ModelConfig& config,
                       std::string& error) {
    config = {};
    std::string architecture;
    std::string resize;
    std::string normalization;
    if (!read_string(metadata, "general.architecture", architecture) ||
        architecture != "yolo_v8_cls" ||
        !read_uint32(metadata, "classification.input.width", config.input_width) ||
        !read_uint32(metadata, "classification.input.height", config.input_height) ||
        !read_uint32(metadata, "classification.class_count", config.class_count) ||
        !read_string(metadata, "classification.input.resize", resize) ||
        resize != "shortest_center_crop" ||
        !read_string(metadata, "classification.input.normalization", normalization) ||
        normalization != "zero_to_one" ||
        !read_labels(metadata, config.class_count, config.labels) ||
        config.input_width == 0 || config.input_height == 0 ||
        config.input_width != config.input_height || config.class_count == 0) {
        error = "invalid YOLOv8 classification metadata";
        return false;
    }
    return true;
}

class YoloModel;

class YoloSession final : public IClassificationSession {
public:
    explicit YoloSession(std::shared_ptr<YoloModel> model) : model_(std::move(model)) {}
    bool classify(const Request& request, Result& result) override;
private:
    std::shared_ptr<YoloModel> model_;
};

class YoloModel final : public IClassificationModel,
                        public std::enable_shared_from_this<YoloModel> {
public:
    YoloModel(ggml_backend_t backend, ModelConfig config,
              std::unique_ptr<model_v8::Model> network)
        : backend_(backend), config_(std::move(config)), network_(std::move(network)) {}
    ~YoloModel() override {
        network_.reset();
        if (backend_) ggml_backend_free(backend_);
    }

    std::unique_ptr<IClassificationSession> create_session() override {
        return std::make_unique<YoloSession>(shared_from_this());
    }
    classification_capabilities capabilities() const override {
        return {config_.class_count};
    }
    const char* label(int32_t class_id) const override {
        return class_id >= 0 && static_cast<size_t>(class_id) < config_.labels.size()
            ? config_.labels[static_cast<size_t>(class_id)].c_str() : nullptr;
    }

    bool run(const Request& request, Result& result) {
        std::vector<float> pixels;
        if (!request.image || !domains::vision::resize_shortest_center_crop_rgb8(
                request.image->data, request.image->width, request.image->height,
                request.image->channels, config_.input_width, pixels)) return false;
        try {
            tensor::Context context(backend_);
            tensor::Tensor input = context.input<float>(
                "classification.input",
                {1, 3, static_cast<int64_t>(config_.input_height),
                 static_cast<int64_t>(config_.input_width)});
            tensor::Tensor logits = network_->forward(context, input);
            if (!logits.defined() ||
                logits.numel() != static_cast<int64_t>(config_.class_count)) {
                return false;
            }
            runtime::Executor executor(backend_);
            runtime::Graph graph = executor.build(context, logits);
            graph.set_input(input, pixels);
            graph.run();
            std::vector<float> values = graph.read_output<float>(logits);
            const float maximum = *std::max_element(values.begin(), values.end());
            float denominator = 0.0f;
            for (float& value : values) {
                value = std::exp(value - maximum);
                denominator += value;
            }
            if (!(denominator > 0.0f)) return false;
            std::vector<uint32_t> order(config_.class_count);
            std::iota(order.begin(), order.end(), 0u);
            const size_t count = std::min<size_t>(request.top_k, order.size());
            std::partial_sort(order.begin(), order.begin() + count, order.end(),
                [&](uint32_t left, uint32_t right) { return values[left] > values[right]; });
            result.scores.clear();
            result.scores.reserve(count);
            for (size_t index = 0; index < count; ++index) {
                result.scores.push_back({static_cast<int32_t>(order[index]),
                                         values[order[index]] / denominator});
            }
            return true;
        } catch (const std::exception& exception) {
            std::cerr << "[YOLO Classify] inference failed: " << exception.what() << '\n';
            return false;
        }
    }

private:
    ggml_backend_t backend_ = nullptr;
    ModelConfig config_;
    std::unique_ptr<model_v8::Model> network_;
};

bool YoloSession::classify(const Request& request, Result& result) {
    return model_ && model_->run(request, result);
}

class YoloProvider final : public IClassificationProvider {
public:
    const char* name() const override { return "yolo"; }

    std::shared_ptr<IClassificationModel> load(
        const std::string& path, const RuntimeConfig& runtime) const override {
        ggml_backend_t backend = runtime::create_backend(runtime.device, runtime.n_threads);
        if (!backend) return nullptr;
        try {
            io::GGUFSource source(path);
            ModelConfig common_config;
            std::string error;
            if (!read_model_config(source.metadata_context(), common_config, error)) {
                std::cerr << "[YOLO Classify] " << error << '\n';
                ggml_backend_free(backend);
                return nullptr;
            }
            model_v8::Config version_config = model_v8::Config::from_source(
                source, static_cast<int>(common_config.class_count), error);
            if (!error.empty()) {
                std::cerr << "[YOLO Classify] " << error << '\n';
                ggml_backend_free(backend);
                return nullptr;
            }
            auto network = std::make_unique<model_v8::Model>(version_config);
            io::LoadResult loaded = io::load_into(*network, source, backend);
            if (!loaded) {
                std::cerr << "[YOLO Classify] " << loaded.error << '\n';
                ggml_backend_free(backend);
                return nullptr;
            }
            network->to(backend);
            return std::make_shared<YoloModel>(
                backend, std::move(common_config), std::move(network));
        } catch (const std::exception& exception) {
            std::cerr << "[YOLO Classify] model load failed: " << exception.what() << '\n';
            ggml_backend_free(backend);
            return nullptr;
        }
    }
};

[[maybe_unused]] const bool registered = [] {
    ProviderRegistry::get().register_architecture("yolo_v8_cls", [] {
        return std::make_unique<YoloProvider>();
    });
    return true;
}();

} // namespace
} // namespace visual_perception::classification::yolo
