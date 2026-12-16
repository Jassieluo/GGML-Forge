// Opt-in real-model parity probe. Inputs and expected logits are produced by
// the original implementation, not by the native graph being checked.
#include "providers/gpt_sovits/models/t2s/gpt_t2s.h"
#include "ggml-backend.h"
#include "ops/ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#define OPS_IMPORT extern "C" __declspec(dllimport)
#else
#define OPS_IMPORT extern "C"
#endif
OPS_IMPORT void ggml_ops_ext_cpu_init();
#ifdef T2S_TEST_CUDA
OPS_IMPORT void ggml_ops_ext_cuda_init();
#endif
#ifdef T2S_TEST_SYCL
OPS_IMPORT void ggml_ops_ext_sycl_init();
#endif

template<class T> std::vector<T> read(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0 || static_cast<size_t>(file.tellg()) % sizeof(T)) throw std::runtime_error("invalid fixture");
    std::vector<T> value(static_cast<size_t>(file.tellg()) / sizeof(T));
    file.seekg(0); file.read(reinterpret_cast<char*>(value.data()), value.size()*sizeof(T));
    return value;
}
int main(int argc, char** argv) {
    if (argc != 5) { std::cerr << "usage: test_t2s_reference model.gguf fixture-directory prompt-phone-count device\n"; return 2; }
    try {
        ggml_backend_load_all();
        ggml_ops_ext_cpu_init();
#ifdef T2S_TEST_CUDA
        ggml_ops_ext_cuda_init();
#endif
#ifdef T2S_TEST_SYCL
        ggml_ops_ext_sycl_init();
#endif
        ggml_ops_ext::acquire_ops_hook();
        ggml_backend_t backend = ggml_backend_init_by_name(argv[4], nullptr);
        if (!backend) throw std::runtime_error("backend unavailable");
        {
            gpt_sovits::T2SModel model;
            if (!model.load(argv[1], backend)) throw std::runtime_error("model unavailable");
            const std::string root = argv[2];
            auto phones = read<int32_t>(root + "/all-phones.bin");
            auto semantic = read<int32_t>(root + "/prompt-semantic.bin");
            auto bert = read<float>(root + "/bert.bin");
            auto expected = read<float>(root + "/prefill-logits.bin");
            const int split = std::stoi(argv[3]);
            if (split <= 0 || static_cast<size_t>(split) >= phones.size() || bert.size() != phones.size()*1024 || expected.size() != 1025)
                throw std::runtime_error("fixture dimensions disagree");
            nn::Context inputs_context(4*1024*1024);
            ggml_tensor* bert_tensor = inputs_context.empty<float>("source.bert", {1024, static_cast<int64_t>(phones.size())});
            // Host-owned input for the public prefill helper.
            bert_tensor->data = bert.data();
            nn::Context graph_context(8*1024*1024);
            gpt_sovits::T2SInputs inputs(backend);
            nn::KVCache cache;
            if (!cache.allocate(backend, model.head_dim, 512, model.n_heads, model.n_layers, model.attention_cache_config)) throw std::runtime_error("cache allocation failed");
            auto* graph = graph_context.create_graph();
            std::vector<float> temp, text_pe, audio_pe, mask;
            auto* logits = model.prefill(graph_context, inputs, cache, graph, static_cast<int>(phones.size()), static_cast<int>(semantic.size()),
                                        phones, semantic, temp, text_pe, audio_pe, mask, bert_tensor, backend);
            nn::Executor executor(backend); executor.prepare(graph_context, graph); executor.compute(graph_context, graph);
            std::vector<float> actual(1025);
            ggml_backend_tensor_get(logits, actual.data(), 0, actual.size()*sizeof(float));
            double dot=0, actual_norm=0, expected_norm=0, squared_error=0, maximum=0;
            for (size_t i=0;i<actual.size();++i) {
                if (!std::isfinite(actual[i])) throw std::runtime_error("non-finite logits");
                dot += actual[i]*expected[i]; actual_norm += actual[i]*actual[i]; expected_norm += expected[i]*expected[i];
                squared_error += std::pow(actual[i]-expected[i],2); maximum = std::max(maximum, static_cast<double>(std::abs(actual[i]-expected[i])));
            }
            auto top = [](const std::vector<float>& values) {
                std::vector<int> indices(values.size()); std::iota(indices.begin(), indices.end(), 0);
                std::partial_sort(indices.begin(), indices.begin()+10, indices.end(), [&](int a,int b){return values[a]>values[b];});
                for(int i=0;i<10;++i) std::cout << indices[i] << ':' << values[indices[i]] << ' ';
                std::cout << '\n';
            };
            const double cosine = dot/std::sqrt(actual_norm*expected_norm);
            std::cout << "cosine=" << cosine << " rmse=" << std::sqrt(squared_error/actual.size()) << " max_abs=" << maximum << '\n';
            std::cout << "expected "; top(expected); std::cout << "native "; top(actual);
            std::ofstream output(root+"/native-prefill-logits.bin", std::ios::binary);
            output.write(reinterpret_cast<const char*>(actual.data()), actual.size()*sizeof(float));
            if (cosine < .95) throw std::runtime_error("real-model prefill differs materially from source");
        }
        ggml_backend_free(backend);
        ggml_ops_ext::release_ops_hook();
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
