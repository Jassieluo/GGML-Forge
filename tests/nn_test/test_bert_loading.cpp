#include "providers/gpt_sovits/models/bert/bert.h"

#include "ggml-backend.h"
#include "gguf.h"
#include "ops/ops.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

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

void add_f32(ggml_context* context, gguf_context* output, const std::string& name,
             const std::vector<int64_t>& shape) {
    ggml_tensor* tensor = ggml_new_tensor(context, GGML_TYPE_F32, static_cast<int>(shape.size()), shape.data());
    ggml_set_name(tensor, name.c_str());
    std::memset(tensor->data, 0, ggml_nbytes(tensor));
    gguf_add_tensor(output, tensor);
}

void add_q4_embedding(ggml_context* context, gguf_context* output, const char* name, int64_t rows) {
    constexpr int64_t width = 32;
    ggml_tensor* tensor = ggml_new_tensor_2d(context, GGML_TYPE_Q4_0, width, rows);
    ggml_set_name(tensor, name);
    std::vector<float> values(static_cast<size_t>(width * rows));
    for (size_t i = 0; i < values.size(); ++i) values[i] = std::sin(static_cast<float>(i) * 0.03f);
    const size_t written = ggml_quantize_chunk(GGML_TYPE_Q4_0, values.data(), tensor->data, 0, rows, width, nullptr);
    require(written == ggml_nbytes(tensor), "BERT fixture quantization size mismatch");
    gguf_add_tensor(output, tensor);
}

TemporaryFile write_bert_fixture() {
    const auto unique = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    TemporaryFile file(std::filesystem::temp_directory_path() /
                       ("nn-bert-load-" + std::to_string(unique) + ".gguf"));
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(
        ggml_init({16 * 1024 * 1024, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> output(gguf_init_empty(), gguf_free);
    require(tensors != nullptr && output != nullptr, "failed to create BERT fixture contexts");

    gguf_set_val_str(output.get(), "general.architecture", "gpt_sovits_bert");
    gguf_set_val_str(output.get(), "gpt_sovits.version", "v2");
    gguf_set_val_u32(output.get(), "attention.head_count", 4);
    add_q4_embedding(tensors.get(), output.get(), "word_embeddings.weight", 8);
    add_q4_embedding(tensors.get(), output.get(), "position_embeddings.weight", 16);
    add_q4_embedding(tensors.get(), output.get(), "token_type_embeddings.weight", 2);

    for (int layer = 0; layer < 22; ++layer) {
        const std::string prefix = "encoder.layers." + std::to_string(layer) + ".";
        add_f32(tensors.get(), output.get(), prefix + "self_attn.q_proj.weight", {32, 32});
        add_f32(tensors.get(), output.get(), prefix + "self_attn.k_proj.weight", {32, 32});
        add_f32(tensors.get(), output.get(), prefix + "self_attn.v_proj.weight", {32, 32});
        add_f32(tensors.get(), output.get(), prefix + "self_attn.out_proj.weight", {32, 32});
        add_f32(tensors.get(), output.get(), prefix + "ffn.w1.weight", {32, 64});
        add_f32(tensors.get(), output.get(), prefix + "ffn.w2.weight", {64, 32});
    }

    require(gguf_write_to_file(output.get(), file.path.string().c_str(), false), "failed to write BERT fixture");
    return file;
}

#ifdef _WIN32
#define BERT_OPS_IMPORT extern "C" __declspec(dllimport)
#else
#define BERT_OPS_IMPORT extern "C"
#endif
BERT_OPS_IMPORT void ggml_ops_ext_cpu_init();
#ifdef BERT_TEST_CUDA
BERT_OPS_IMPORT void ggml_ops_ext_cuda_init();
#endif
#ifdef BERT_TEST_SYCL
BERT_OPS_IMPORT void ggml_ops_ext_sycl_init();
#endif

template<class T>
std::vector<T> read_binary_vec(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0 || static_cast<size_t>(file.tellg()) % sizeof(T)) {
        throw std::runtime_error("invalid fixture: " + path);
    }
    std::vector<T> value(static_cast<size_t>(file.tellg()) / sizeof(T));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(value.data()), value.size() * sizeof(T));
    return value;
}

int eval_bert_parity(const std::string& model_path,
                     const std::string& ids_path,
                     const std::string& expected_path,
                     const std::string& device) {
    ggml_ops_ext_cpu_init();
#ifdef BERT_TEST_CUDA
    ggml_ops_ext_cuda_init();
#endif
#ifdef BERT_TEST_SYCL
    ggml_ops_ext_sycl_init();
#endif
    ggml_ops_ext::acquire_ops_hook();
    ggml_backend_t eval_backend = ggml_backend_init_by_name(device.c_str(), nullptr);
    require(eval_backend != nullptr, "failed to initialize eval backend");
    int rc = 0;
    try {
        gpt_sovits::BertModel model;
        require(model.load(model_path, eval_backend), "BERT failed to load");
        auto ids = read_binary_vec<int32_t>(ids_path);
        auto expected = read_binary_vec<float>(expected_path);
        require(expected.size() == ids.size() * 1024, "BERT expected tensor size mismatch");
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_out(
            ggml_init({16 * 1024 * 1024, nullptr, false}), ggml_free);
        nn::Workspace ws(eval_backend);
        gpt_sovits::BertRunner runner(model, eval_backend, &ws);
        ggml_tensor* out = runner.forward(ctx_out.get(), ids);
        require(out != nullptr && out->data != nullptr, "BERT forward failed");
        const float* actual = reinterpret_cast<const float*>(out->data);
        double dot = 0.0, act_norm = 0.0, exp_norm = 0.0, sq_err = 0.0;
        for (size_t i = 0; i < expected.size(); ++i) {
            dot += actual[i] * expected[i];
            act_norm += actual[i] * actual[i];
            exp_norm += expected[i] * expected[i];
            const double d = actual[i] - expected[i];
            sq_err += d * d;
        }
        const double cosine = dot / std::sqrt(act_norm * exp_norm);
        const double rmse = std::sqrt(sq_err / expected.size());
        std::cout << "BERT parity (" << model_path << " on " << device << "): cosine="
                  << cosine << " rmse=" << rmse << '\n';
        if (cosine < 0.98) rc = 1;
    } catch (const std::exception& e) {
        std::cerr << "BERT eval failed: " << e.what() << '\n';
        rc = 1;
    }
    ggml_backend_free(eval_backend);
    ggml_ops_ext::release_ops_hook();
    return rc;
}

} // namespace

int main(int argc, char** argv) {
    ggml_backend_load_all();
    if (argc == 6 && std::string(argv[1]) == "--eval") {
        return eval_bert_parity(argv[2], argv[3], argv[4], argv[5]);
    }
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    require(backend != nullptr, "failed to initialize CPU backend");

    try {
        if (argc == 1) {
            TemporaryFile file = write_bert_fixture();
            gpt_sovits::BertModel model;
            require(model.load(file.path.string(), backend), "BERT failed to load through nn::io");
            require(model.state_dict() != nullptr, "BERT did not retain StateDict ownership");
            require(model.n_heads == 4, "BERT attention metadata mismatch");
            require(model.word_embeddings.weight.storage_type() == GGML_TYPE_Q4_0,
                    "BERT Q4 embedding was not preserved for direct execution");
            require(model.encoder.layers[0].self_attn.q_proj.weight.storage_type() == GGML_TYPE_F32,
                    "BERT linear weight did not preserve native storage");
            require(model.encoder.layers[0].self_attn.head_dim == 8, "BERT head dimension mismatch");
            require(model.encoder.layers[0].ffn.act_type == nn::ActivationType::GELU_ERF,
                    "BERT FFN activation must match PyTorch exact GELU_ERF");
        } else {
            for (int index = 1; index < argc; ++index) {
                gpt_sovits::BertModel model;
                require(model.load(argv[index], backend), "real BERT artifact failed to load through nn::io");
                require(model.state_dict() != nullptr, "real BERT artifact did not retain StateDict ownership");
                require(model.n_heads > 0 && !model.encoder.layers.empty(), "real BERT topology is invalid");
                std::cout << "BERT artifact passed: " << argv[index]
                          << ", heads=" << model.n_heads << '\n';
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "BERT loading test failed: " << error.what() << "\n";
        ggml_backend_free(backend);
        return 1;
    }

    ggml_backend_free(backend);
    std::cout << "BERT loading test passed\n";
    return 0;
}
