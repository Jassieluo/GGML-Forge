#include "io/fs.h"
#include "io/gguf.h"
#include "io/load.h"
#include "io/model_schema.h"
#include "nn/nn.h"

#include "ggml-backend.h"
#include "gguf.h"

#include "harness/nn_fixture.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using testing::MemorySource;

struct Layer final : public nn::Module {
    nn::Parameter weight = nn::Parameter::required(tensor::Shape{2, 3});
    nn::Parameter bias = nn::Parameter::optional(tensor::Shape{2});
};
static_assert(std::is_aggregate_v<Layer>, "Layer with nn::Parameter members must be a C++23 aggregate");

struct Model final : public nn::Module {
    Layer layer;
    nn::Parameter tied = nn::Parameter::required(tensor::Shape{2, 3});

    Model() { tied.tie(layer.weight); }
    NN_MODULE(layer, tied)
};

struct EmbeddingModel final : public nn::Module {
    nn::Embedding embedding;
};
static_assert(std::is_aggregate_v<EmbeddingModel>, "EmbeddingModel must be an aggregate");

struct CallableLeaf final : public nn::Module {
    int forward(int value) const { return value + 1; }
};

struct OwnedModel final : public nn::Module {
    CallableLeaf leaf;
    nn::Parameter scale = nn::Parameter::required(tensor::Shape{1});
};
static_assert(std::is_aggregate_v<OwnedModel>, "OwnedModel must be an aggregate");

struct CapabilityModel final : public nn::Module {
    nn::Linear linear;
    nn::Embedding embedding;
    nn::Conv1d conv;
    nn::LayerNorm norm;
};
static_assert(std::is_aggregate_v<CapabilityModel>, "CapabilityModel must be an aggregate");

struct SplitBackendModel final : public nn::Module {
    Layer layer;
    nn::Parameter extra = nn::Parameter::required(tensor::Shape{2});
};
static_assert(std::is_aggregate_v<SplitBackendModel>, "SplitBackendModel must be an aggregate");

std::vector<uint8_t> bytes(const std::vector<float>& values) {
    std::vector<uint8_t> result(values.size() * sizeof(float));
    std::memcpy(result.data(), values.data(), result.size());
    return result;
}

std::vector<uint8_t> quantize_q4_0(const std::vector<float>& values, int64_t rows, int64_t row_elements) {
    std::vector<uint8_t> result(ggml_row_size(GGML_TYPE_Q4_0, row_elements) * static_cast<size_t>(rows));
    const size_t written = ggml_quantize_chunk(
        GGML_TYPE_Q4_0, values.data(), result.data(), 0, rows, row_elements, nullptr);
    if (written != result.size()) throw std::runtime_error("Q4_0 test quantization size mismatch");
    return result;
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct TemporaryFile {
    std::filesystem::path path;

    explicit TemporaryFile(std::filesystem::path value) : path(std::move(value)) {}
    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;
    TemporaryFile(TemporaryFile&& other) noexcept : path(std::move(other.path)) { other.path.clear(); }
    TemporaryFile& operator=(TemporaryFile&&) = delete;

    ~TemporaryFile() {
        if (path.empty()) return;
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

TemporaryFile write_test_gguf() {
    const auto unique = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    TemporaryFile file(std::filesystem::temp_directory_path() /
                       io::utf8_to_path("nn-gguf-测试-" + std::to_string(unique) + ".gguf"));

    ggml_init_params params = {/*.mem_size =*/ 1024 * 1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(ggml_init(params), ggml_free);
    require(tensors != nullptr, "failed to create GGUF test tensor context");
    ggml_tensor* weight = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F32, 3, 2);
    ggml_set_name(weight, "layer.weight");
    const std::vector<float> values{1, 2, 3, 4, 5, 6};
    std::memcpy(weight->data, values.data(), values.size() * sizeof(float));

    std::unique_ptr<gguf_context, decltype(&gguf_free)> output(gguf_init_empty(), gguf_free);
    require(output != nullptr, "failed to create GGUF test metadata");
    gguf_set_val_str(output.get(), "general.architecture", "nn_test");
    const char* names[] = {"layer.weight"};
    const int32_t offsets[] = {0, 2};
    const int32_t axes[] = {1, 0};
    gguf_set_arr_str(output.get(), "nn.storage_layout.names", names, 1);
    gguf_set_arr_data(output.get(), "nn.storage_layout.offsets", GGUF_TYPE_INT32, offsets, 2);
    gguf_set_arr_data(output.get(), "nn.storage_layout.axes", GGUF_TYPE_INT32, axes, 2);
    gguf_add_tensor(output.get(), weight);
    require(gguf_write_to_file(output.get(), io::path_to_utf8(file.path).c_str(), false),
            "failed to write GGUF test file");
    return file;
}

TemporaryFile write_single_row_quantized_gguf() {
    const auto unique = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    TemporaryFile file(std::filesystem::temp_directory_path() /
                       ("nn-gguf-single-row-" + std::to_string(unique) + ".gguf"));
    ggml_init_params params = {/*.mem_size =*/ 1024 * 1024, /*.mem_buffer =*/ nullptr,
                               /*.no_alloc =*/ false};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(ggml_init(params), ggml_free);
    require(tensors != nullptr, "failed to create singleton-row tensor context");
    ggml_tensor* weight = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_Q4_0, 64, 1);
    ggml_set_name(weight, "conv.weight");
    ggml_tensor* native = ggml_new_tensor_4d(tensors.get(), GGML_TYPE_F16, 1, 1, 64, 1);
    ggml_set_name(native, "native.weight");
    std::vector<float> values(64);
    for (size_t i = 0; i < values.size(); ++i) values[i] = std::sin(static_cast<float>(i) * 0.1f);
    const std::vector<uint8_t> quantized = quantize_q4_0(values, 1, 64);
    std::memcpy(weight->data, quantized.data(), quantized.size());

    std::unique_ptr<gguf_context, decltype(&gguf_free)> output(gguf_init_empty(), gguf_free);
    require(output != nullptr, "failed to create singleton-row GGUF metadata");
    gguf_set_val_str(output.get(), "general.architecture", "nn_test");
    const char* names[] = {"conv.weight", "native.weight"};
    const int32_t offsets[] = {0, 4, 8};
    const int32_t dimensions[] = {1, 1, 64, 1, 1, 1, 64, 1};
    gguf_set_arr_str(output.get(), "nn.logical_shape.names", names, 2);
    gguf_set_arr_data(output.get(), "nn.logical_shape.offsets", GGUF_TYPE_INT32, offsets, 3);
    gguf_set_arr_data(output.get(), "nn.logical_shape.dimensions", GGUF_TYPE_INT32,
                      dimensions, 8);
    gguf_add_tensor(output.get(), weight);
    gguf_add_tensor(output.get(), native);
    require(gguf_write_to_file(output.get(), file.path.string().c_str(), false),
            "failed to write singleton-row GGUF");
    return file;
}

} // namespace

int main() {
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    require(backend != nullptr, "failed to create CPU backend");

    try {
        OwnedModel owned;
        require(owned.leaf(41) == 42, "deducing-this module call did not forward to forward()");
        require(owned.parameter_count() == 1, "owned parameter was not registered");

        CapabilityModel capability_model;
        const io::ModelSchema schema = capability_model.schema();
        require(schema.to_json().find("\"path\":\"embedding.weight\"") != std::string::npos,
                "model schema JSON omitted a canonical parameter path");
        require(schema.to_json().find("\"Q4_0\"") != std::string::npos,
                "model schema JSON did not use canonical storage type names");
        const io::ParameterSchema* linear_weight = schema.find("linear.weight");
        const io::ParameterSchema* embedding_weight = schema.find("embedding.weight");
        const io::ParameterSchema* conv_weight = schema.find("conv.weight");
        const io::ParameterSchema* norm_weight = schema.find("norm.weight");
        require(linear_weight && linear_weight->supports_direct_storage(GGML_TYPE_Q4_K),
                "linear schema omitted direct Q4_K storage");
        require(embedding_weight && embedding_weight->supports_direct_storage(GGML_TYPE_Q4_0) &&
                    embedding_weight->supports_direct_storage(GGML_TYPE_Q4_K) &&
                    !embedding_weight->supports_direct_storage(GGML_TYPE_MXFP4),
                "embedding schema does not reflect portable direct storage support");
        require(conv_weight && conv_weight->quantized_layout ==
                    ggml_ops_ext::ops_weight_layout::channel_rows,
                "convolution schema omitted channel-row quantized layout");
        require(norm_weight && norm_weight->direct_storage_types == std::vector<ggml_type>({GGML_TYPE_F32}),
                "normalization schema exposed unsupported storage types");

        Model model;
        MemorySource source;
        source.add({"layer.weight", GGML_TYPE_F32, {3, 2}, {}, tensor::Layout::permuted({1, 0}), 6 * sizeof(float)},
                   bytes({1, 2, 3, 4, 5, 6}));

        io::LoadResult result = io::load_into(model, source, backend);
        require(static_cast<bool>(result), result.error.c_str());
        require(model.parameter_count() == 3, "recursive parameter count mismatch");
        require(model.layer.weight.is_bound(), "required parameter was not bound");
        require(!model.layer.bias.is_bound(), "missing optional parameter was unexpectedly bound");
        require(model.tied.local_tensor() == model.layer.weight.local_tensor(), "tied parameter did not share storage");
        require(result.state->size() == 1, "state dict should contain one physical tensor");
        require(model.layer.weight.logical_shape() == tensor::Shape({2, 3}), "logical layout was not applied");

        // Verify dropping LoadResult & moving a loaded aggregate keeps weights alive via Parameter::storage_owner_
        Layer movable_layer;
        MemorySource layer_src;
        layer_src.add({"weight", GGML_TYPE_F32, {3, 2}, {}, tensor::Layout::permuted({1, 0}), 6 * sizeof(float)},
                      bytes({10, 20, 30, 40, 50, 60}));
        {
            io::LoadResult layer_res = io::load_into(movable_layer, layer_src, backend);
            require(static_cast<bool>(layer_res), layer_res.error.c_str());
        }
        Layer moved_layer = std::move(movable_layer);
        std::vector<float> moved_vals(6);
        ggml_backend_tensor_get(moved_layer.weight.local_tensor(), moved_vals.data(), 0, 6 * sizeof(float));
        require(moved_vals == std::vector<float>({10, 20, 30, 40, 50, 60}),
                "moved layer weights did not remain valid after LoadResult destruction");

        Model strict_model;
        MemorySource source_with_extra;
        source_with_extra.add(
            {"layer.weight", GGML_TYPE_F32, {3, 2}, {}, tensor::Layout::permuted({1, 0}), 6 * sizeof(float)},
            bytes({1, 2, 3, 4, 5, 6}));
        source_with_extra.add(
            {"unused.weight", GGML_TYPE_F32, {1}, {}, tensor::Layout::identity(), sizeof(float)},
            bytes({1}));
        io::LoadResult strict_result = io::load_into(strict_model, source_with_extra, backend);
        require(!strict_result && strict_result.error.find("unexpected parameters") != std::string::npos,
                "strict loading accepted an unexpected source tensor");

        TemporaryFile file = write_test_gguf();
        io::GGUFSource gguf_source(io::path_to_utf8(file.path));
        require(gguf_source.size() == 1, "GGUF source tensor count mismatch");
        require(gguf_source.info(0).storage_shape == tensor::Shape({3, 2}), "GGUF storage shape mismatch");
        require(gguf_source.info(0).logical_shape == tensor::Shape({2, 3}), "GGUF logical shape mismatch");
        const int64_t architecture = gguf_find_key(gguf_source.metadata_context(), "general.architecture");
        require(architecture >= 0, "GGUF metadata context is unavailable");

        TemporaryFile singleton_file = write_single_row_quantized_gguf();
        io::GGUFSource singleton_source(singleton_file.path.string());
        require(singleton_source.info(0).storage_shape == tensor::Shape({64, 1}),
                "GGUF source dropped a quantized singleton output row");
        require(singleton_source.info(0).logical_shape == tensor::Shape({1, 1, 64, 1}),
                "GGUF singleton-row logical shape mismatch");
        const std::optional<size_t> native_index = singleton_source.find("native.weight");
        require(native_index && singleton_source.info(*native_index).storage_shape ==
                    tensor::Shape({1, 1, 64, 1}),
                "GGUF source dropped native singleton convolution dimensions");

        Model gguf_model;
        io::LoadResult gguf_result = io::load_into(gguf_model, gguf_source, backend);
        require(static_cast<bool>(gguf_result), gguf_result.error.c_str());
        std::vector<float> loaded(6);
        ggml_backend_tensor_get(gguf_model.layer.weight.local_tensor(), loaded.data(), 0, loaded.size() * sizeof(float));
        require(loaded == std::vector<float>({1, 2, 3, 4, 5, 6}), "GGUF tensor contents mismatch");

        std::vector<float> embedding_values(64);
        for (size_t i = 0; i < embedding_values.size(); ++i) {
            embedding_values[i] = std::sin(static_cast<float>(i) * 0.1f);
        }
        std::vector<uint8_t> quantized = quantize_q4_0(embedding_values, 2, 32);
        const size_t quantized_bytes = quantized.size();
        MemorySource quantized_source;
        quantized_source.add({"embedding.weight", GGML_TYPE_Q4_0, {32, 2}, {32, 2},
                              tensor::Layout::identity(), quantized_bytes}, std::move(quantized));
        EmbeddingModel embedding_model;
        io::LoadResult embedding_result = io::load_into(embedding_model, quantized_source, backend);
        require(static_cast<bool>(embedding_result), embedding_result.error.c_str());
        require(embedding_model.embedding.weight.storage_type() == GGML_TYPE_Q4_0,
                "quantized embedding was not preserved for direct execution");

        ggml_backend_t backend2 = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        require(backend2 != nullptr, "failed to create second CPU backend");
        {
            struct BackendGuard {
                ggml_backend_t b;
                ~BackendGuard() { if (b) ggml_backend_free(b); }
            } g2{backend2};

            SplitBackendModel split_model;
            MemorySource split_src;
            split_src.add({"layer.weight", GGML_TYPE_F32, {2, 3}, {2, 3}, tensor::Layout::identity(), 6 * sizeof(float)},
                          bytes({10, 20, 30, 40, 50, 60}));
            split_src.add({"extra", GGML_TYPE_F32, {2}, {2}, tensor::Layout::identity(), 2 * sizeof(float)},
                          bytes({7, 8}));
            io::LoadResult split_res = io::load_into(
                split_model, split_src, [&](std::string_view path) {
                    return path.rfind("layer.", 0) == 0 ? backend : backend2;
                });
            require(static_cast<bool>(split_res), split_res.error.c_str());
            require(split_res.state->allocation_count() == 2,
                    "multi-backend selector should allocate two backend buffers");
            require(split_model.layer.weight.local_tensor()->buffer !=
                        split_model.extra.local_tensor()->buffer,
                    "split parameters should live in distinct backend buffers");
            std::vector<float> got_w(6), got_e(2);
            ggml_backend_tensor_get(split_model.layer.weight.local_tensor(), got_w.data(), 0, 6 * sizeof(float));
            ggml_backend_tensor_get(split_model.extra.local_tensor(), got_e.data(), 0, 2 * sizeof(float));
            require(got_w == std::vector<float>({10, 20, 30, 40, 50, 60}), "split primary tensor mismatch");
            require(got_e == std::vector<float>({7, 8}), "split secondary tensor mismatch");
        }

    } catch (const std::exception& error) {
        std::cerr << "nn loading test failed: " << error.what() << "\n";
        ggml_backend_free(backend);
        return 1;
    }

    ggml_backend_free(backend);
    std::cout << "nn loading tests passed\n";
    return 0;
}
