#include "providers/gpt_sovits/models/bert/bert.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "io/gguf.h"
#include "io/load.h"
#include "nn/nn.h"
#include "ops/ops.h"
#include "runtime/executor.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <cctype>
#include <exception>
#include <memory>

namespace gpt_sovits {

bool BertModel::read_metadata(const struct gguf_context* ctx_gguf) {
    int kid = gguf_find_key(ctx_gguf, "attention.head_count");
    n_heads = kid >= 0 && gguf_get_kv_type(ctx_gguf, kid) == GGUF_TYPE_UINT32
        ? static_cast<int>(gguf_get_val_u32(ctx_gguf, kid)) : 0;
    return n_heads > 0;
}

bool BertModel::load(const std::string& path, ggml_backend_t backend) {
    if (!backend) return false;

    std::unique_ptr<io::GGUFSource> source;
    try {
        source = std::make_unique<io::GGUFSource>(path);
    } catch (const std::exception& error) {
        std::cerr << "[BERT] " << error.what() << "\n";
        return false;
    }

    const gguf_context* metadata = source->metadata_context();
    const int64_t architecture_key = gguf_find_key(metadata, "general.architecture");
    const int64_t version_key = gguf_find_key(metadata, "gpt_sovits.version");
    if (architecture_key < 0 || gguf_get_kv_type(metadata, architecture_key) != GGUF_TYPE_STRING ||
        std::string(gguf_get_val_str(metadata, architecture_key)) != "gpt_sovits_bert" ||
        version_key < 0 || gguf_get_kv_type(metadata, version_key) != GGUF_TYPE_STRING ||
        coarse_version_from_string(gguf_get_val_str(metadata, version_key)) == 0 || !read_metadata(metadata)) {
        std::cerr << "[BERT] Invalid architecture, version, or attention metadata.\n";
        return false;
    }

    const std::optional<size_t> embedding_index = source->find("word_embeddings.weight");
    if (!embedding_index) {
        std::cerr << "[BERT] Word embedding tensor is missing.\n";
        return false;
    }
    const tensor::Shape& embedding_shape = source->info(*embedding_index).logical_shape;
    if (embedding_shape.empty() || embedding_shape[0] <= 0 || embedding_shape[0] % n_heads != 0) {
        std::cerr << "[BERT] Invalid embedding shape or attention head count.\n";
        return false;
    }
    hidden_dim = static_cast<int>(embedding_shape[0]);
    const int head_dim = hidden_dim / n_heads;
    for (nn::TransformerEncoderLayer& layer : encoder.layers) {
        layer.self_attn.n_heads = n_heads;
        layer.self_attn.head_dim = head_dim;
    }

    io::LoadResult loaded = io::load_into(*this, *source, backend);
    if (!loaded) {
        std::cerr << "[BERT] " << loaded.error << "\n";
        return false;
    }
    this->to(backend);

    return true;
}

tensor::Tensor BertModel::forward(
    tensor::Context& context,
    const tensor::Tensor& input_ids,
    const tensor::Tensor& position_ids,
    const tensor::Tensor& token_type_ids
) {
    tensor::Tensor x = word_embeddings(context, input_ids)
        + position_embeddings(context, position_ids)
        + token_type_embeddings(context, token_type_ids);
    if (x.dtype() != GGML_TYPE_F32) {
        x = x.cast(GGML_TYPE_F32).contiguous();
    }
    x = embeddings_ln(context, x);
    return encoder(context, x);
}

struct ggml_tensor* BertRunner::forward(struct ggml_context* ctx_graph, const std::vector<int32_t>& input_ids) {
    const int seq_len = static_cast<int>(input_ids.size());
    const int hidden_dim = model_.hidden_dim > 0 ? model_.hidden_dim : 1024;
    if (seq_len == 0) {
        ggml_tensor* out = ggml_new_tensor_2d(ctx_graph, GGML_TYPE_F32, hidden_dim, 0);
        ggml_set_name(out, "bert.output");
        return out;
    }

    const runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(backend_);
    tensor::Context execution_context(backend_, policy);

    std::vector<int32_t> position_ids(seq_len);
    for (int i = 0; i < seq_len; ++i) {
        position_ids[i] = i;
    }
    std::vector<int32_t> token_type_ids(seq_len, 0);
    tensor::Tensor input_ids_tensor = execution_context.input<int32_t>("bert.input_ids", {seq_len});
    tensor::Tensor position_ids_tensor = execution_context.input<int32_t>("bert.position_ids", {seq_len});
    tensor::Tensor token_type_ids_tensor = execution_context.input<int32_t>("bert.token_type_ids", {seq_len});

    tensor::Tensor x = model_.forward(
        execution_context, input_ids_tensor, position_ids_tensor, token_type_ids_tensor);

    try {
        runtime::Executor executor(backend_, workspace_, policy);
        runtime::Graph graph = executor.build(execution_context, x);
        graph.set_input<int32_t>(input_ids_tensor, input_ids);
        graph.set_input<int32_t>(position_ids_tensor, position_ids);
        graph.set_input<int32_t>(token_type_ids_tensor, token_type_ids);
        graph.run();

        const int64_t out_elements = static_cast<int64_t>(hidden_dim) * seq_len;
        ggml_tensor* out_tensor = ggml_new_tensor_2d(ctx_graph, GGML_TYPE_F32, hidden_dim, seq_len);
        ggml_set_name(out_tensor, "bert.output");
        graph.read_output<float>(
            x, static_cast<float*>(out_tensor->data), static_cast<size_t>(out_elements));
        return out_tensor;
    } catch (const std::exception& error) {
        std::cerr << "[BERT] Error: " << error.what() << "\n";
        return nullptr;
    }
}

} // namespace gpt_sovits
