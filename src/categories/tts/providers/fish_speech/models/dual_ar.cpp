#include "providers/fish_speech/models/dual_ar.h"

#include "ggml-alloc.h"
#include "ggml-impl.h"
#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace fish_speech {
namespace {

std::atomic<uint64_t> g_next_fish_graph_uid{40000};

class FilteredSource final : public nn::io::Source {
public:
    FilteredSource(nn::io::Source& inner, const std::unordered_set<size_t>& excluded)
        : inner_(inner) {
        const size_t n = inner_.size();
        map_.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (excluded.count(i)) continue;
            const size_t out_idx = map_.size();
            map_.push_back(i);
            by_name_.emplace(inner_.info(i).name, out_idx);
        }
    }

    size_t size() const override { return map_.size(); }
    const nn::io::TensorInfo& info(size_t index) const override {
        return inner_.info(map_.at(index));
    }
    std::optional<size_t> find(std::string_view name) const override {
        const auto it = by_name_.find(std::string(name));
        if (it == by_name_.end()) return std::nullopt;
        return it->second;
    }
    bool read(size_t index, size_t offset, void* destination, size_t bytes) override {
        return inner_.read(map_.at(index), offset, destination, bytes);
    }

private:
    nn::io::Source& inner_;
    std::vector<size_t> map_;
    std::unordered_map<std::string, size_t> by_name_;
};

bool read_gguf_u32(const gguf_context* ctx, const char* key, int& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_UINT32) { out = static_cast<int>(gguf_get_val_u32(ctx, idx)); return true; }
    if (t == GGUF_TYPE_INT32) { out = gguf_get_val_i32(ctx, idx); return true; }
    return false;
}

bool read_gguf_f32(const gguf_context* ctx, const char* key, float& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_FLOAT32) { out = gguf_get_val_f32(ctx, idx); return true; }
    if (t == GGUF_TYPE_FLOAT64) { out = static_cast<float>(gguf_get_val_f64(ctx, idx)); return true; }
    return false;
}

bool read_gguf_bool(const gguf_context* ctx, const char* key, bool& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_BOOL) return false;
    out = gguf_get_val_bool(ctx, idx);
    return true;
}

void dump_f32(const std::string& dir, const std::string& name, const float* data, size_t n) {
    if (dir.empty() || !data || n == 0) return;
    std::filesystem::create_directories(std::filesystem::u8path(dir));
    std::ofstream f(std::filesystem::u8path(dir) / name, std::ios::binary);
    if (f) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

} // namespace

struct DualARModel::HostEmbeddingTable {
    std::vector<uint8_t> data;
    ggml_type storage_type = GGML_TYPE_COUNT;
    int64_t dim = 0;
    int64_t vocab = 0;
    size_t row_bytes = 0;

    bool load_from_source(nn::io::Source& src, const char* name, std::optional<size_t>& out_idx) {
        out_idx = src.find(name);
        if (!out_idx.has_value()) {
            std::cerr << "[FishSpeech DualAR] missing embedding tensor: " << name << std::endl;
            return false;
        }
        const auto& info = src.info(*out_idx);
        if (info.storage_shape.size() < 2) return false;
        storage_type = info.storage_type;
        const auto* traits = ggml_get_type_traits(storage_type);
        const size_t blk = static_cast<size_t>(ggml_blck_size(storage_type));
        if (!traits || blk == 0 || (static_cast<size_t>(info.storage_shape[0]) % blk) != 0) {
            std::cerr << "[FishSpeech DualAR] unsupported embedding type for " << name << std::endl;
            return false;
        }
        dim = info.storage_shape[0];
        vocab = info.storage_shape[1];
        row_bytes = ggml_row_size(storage_type, dim);
        const size_t total = row_bytes * static_cast<size_t>(vocab);
        data.resize(total);
        constexpr size_t kChunk = 16 * 1024 * 1024;
        for (size_t off = 0; off < total;) {
            const size_t n = std::min(kChunk, total - off);
            if (!src.read(*out_idx, off, data.data() + off, n)) return false;
            off += n;
        }
        return true;
    }

    const uint8_t* row_ptr(int64_t row) const {
        const int64_t clamped = std::clamp<int64_t>(row, 0, vocab - 1);
        return data.data() + static_cast<size_t>(clamped) * row_bytes;
    }

    void decode_row_f32(int64_t row, float* dst) const {
        const uint8_t* src_row = row_ptr(row);
        if (storage_type == GGML_TYPE_F32) {
            std::memcpy(dst, src_row, static_cast<size_t>(dim) * sizeof(float));
        } else {
            ggml_get_type_traits(storage_type)->to_float(src_row, dst, dim);
        }
    }

    void add_row_f32(int64_t row, float* dst, std::vector<float>& scratch) const {
        if (storage_type == GGML_TYPE_F32) {
            const auto* src_f = reinterpret_cast<const float*>(row_ptr(row));
            for (int64_t d = 0; d < dim; ++d) dst[d] += src_f[d];
        } else {
            scratch.resize(static_cast<size_t>(dim));
            decode_row_f32(row, scratch.data());
            for (int64_t d = 0; d < dim; ++d) dst[d] += scratch[static_cast<size_t>(d)];
        }
    }
};

struct DualARModel::DecodeScratch {
    ggml_backend_t backend = nullptr;
    bool is_cpu = true;
    int slow_cap = 0;
    int fast_cap = 16;
    int dim = 2560;
    int fast_dim = 2560;
    int active_vocab = 4097;
    int codebook_size = 4096;

    std::unique_ptr<nn::KVCache> slow_kv;
    std::unique_ptr<nn::KVCache> fast_kv;

    ggml_context* dev_ctx = nullptr;
    ggml_backend_buffer_t dev_buf = nullptr;
    ggml_tensor* slow_in = nullptr;   // F32 [dim, 1]
    ggml_tensor* slow_ctrl = nullptr; // I32 [2]: pos_id, valid_len
    ggml_tensor* fast_in = nullptr;   // F32 [fast_dim, 1]
    ggml_tensor* fast_ctrl = nullptr; // I32 [2]: pos_id, valid_len

    ggml_context* host_ctx = nullptr;
    ggml_backend_buffer_t host_buf = nullptr;
    float* slow_in_host = nullptr;
    int32_t* slow_ctrl_host = nullptr;
    float* slow_packed_out_host = nullptr; // [dim + active_vocab]
    float* fast_in_host = nullptr;
    int32_t* fast_ctrl_host = nullptr;
    float* fast_out_host = nullptr;        // [codebook_size]

    std::vector<float> fallback_slow_out;
    std::vector<float> fallback_fast_out;

    struct GraphHolder {
        std::unique_ptr<nn::Context> ctx;
        ggml_cgraph* graph = nullptr;
        ggml_tensor* out = nullptr;
        std::unique_ptr<nn::Executor> executor;
    };
    GraphHolder slow_graph;
    GraphHolder fast_graph;

    ~DecodeScratch() {
        slow_graph.executor.reset();
        slow_graph.ctx.reset();
        fast_graph.executor.reset();
        fast_graph.ctx.reset();
        slow_kv.reset();
        fast_kv.reset();
        if (host_buf) ggml_backend_buffer_free(host_buf);
        if (host_ctx) ggml_free(host_ctx);
        if (dev_buf) ggml_backend_buffer_free(dev_buf);
        if (dev_ctx) ggml_free(dev_ctx);
    }

    bool init(DualARModel& owner, ggml_backend_t b, int needed_cap) {
        backend = b;
        const char* bname = ggml_backend_name(b);
        is_cpu = (!bname || std::strcmp(bname, "CPU") == 0);
        dim = owner.config.dim;
        fast_dim = owner.config.fast_dim;
        codebook_size = owner.config.codebook_size;
        active_vocab = static_cast<int>(owner.active_token_ids_.size());
        slow_cap = std::min(owner.config.max_seq_len, std::max(1024, needed_cap));
        fast_cap = std::max(16, owner.config.num_codebooks + 4);

        nn::KVCacheConfig kv_cfg;
        kv_cfg.key_type = GGML_TYPE_F16;
        kv_cfg.value_type = GGML_TYPE_F16;
        slow_kv = std::make_unique<nn::KVCache>();
        if (!slow_kv->allocate(
                b, owner.config.head_dim, slow_cap, owner.config.n_kv_heads, owner.config.n_layer, kv_cfg)) {
            return false;
        }
        fast_kv = std::make_unique<nn::KVCache>();
        if (!fast_kv->allocate(
                b, owner.config.fast_head_dim, fast_cap, owner.config.fast_n_kv_heads, owner.config.n_fast_layer, kv_cfg)) {
            return false;
        }

        ggml_init_params d_init{ggml_tensor_overhead() * 16, nullptr, true};
        dev_ctx = ggml_init(d_init);
        if (!dev_ctx) return false;
        slow_in = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_F32, dim, 1);
        slow_ctrl = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_I32, 2);
        fast_in = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_F32, fast_dim, 1);
        fast_ctrl = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_I32, 2);
        dev_buf = ggml_backend_alloc_ctx_tensors(dev_ctx, b);
        if (!dev_buf) return false;

        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        ggml_backend_buffer_type_t host_buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (host_buft) {
            ggml_init_params h_init{ggml_tensor_overhead() * 16, nullptr, true};
            host_ctx = ggml_init(h_init);
            if (host_ctx) {
                ggml_tensor* h_si = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, dim);
                ggml_tensor* h_sc = ggml_new_tensor_1d(host_ctx, GGML_TYPE_I32, 2);
                ggml_tensor* h_so = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, fast_dim + active_vocab);
                ggml_tensor* h_fi = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, fast_dim);
                ggml_tensor* h_fc = ggml_new_tensor_1d(host_ctx, GGML_TYPE_I32, 2);
                ggml_tensor* h_fo = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, codebook_size);
                host_buf = ggml_backend_alloc_ctx_tensors_from_buft(host_ctx, host_buft);
                if (host_buf) {
                    slow_in_host = static_cast<float*>(h_si->data);
                    slow_ctrl_host = static_cast<int32_t*>(h_sc->data);
                    slow_packed_out_host = static_cast<float*>(h_so->data);
                    fast_in_host = static_cast<float*>(h_fi->data);
                    fast_ctrl_host = static_cast<int32_t*>(h_fc->data);
                    fast_out_host = static_cast<float*>(h_fo->data);
                } else {
                    ggml_free(host_ctx);
                    host_ctx = nullptr;
                }
            }
        }
        fallback_slow_out.resize(static_cast<size_t>(fast_dim + active_vocab));
        fallback_fast_out.resize(static_cast<size_t>(codebook_size));

        return build_slow_graph(owner) && build_fast_graph(owner);
    }

    bool build_slow_graph(DualARModel& owner) {
        const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(backend);
        slow_graph.ctx = std::make_unique<nn::Context>(32 * 1024 * 1024);
        slow_graph.ctx->set_compute_policy(policy);
        ggml_context* gctx = slow_graph.ctx->native_handle();

        ggml_tensor* pos_view = ggml_view_1d(gctx, slow_ctrl, 1, 0);
        ggml_tensor* len_view = ggml_view_1d(gctx, slow_ctrl, 1, sizeof(int32_t));

        ggml_tensor* h = slow_in;
        for (size_t i = 0; i < owner.layers->size(); ++i) {
            h = (*owner.layers)[i].forward_decode(
                *slow_graph.ctx, h, *slow_kv, static_cast<int>(i), pos_view, len_view, backend);
        }
        ggml_tensor* slow_norm_out = owner.norm->forward(*slow_graph.ctx, h); // [dim, 1]
        ggml_tensor* active_logits = nn::functional::linear(
            gctx, slow_norm_out, owner.active_lm_head_, nullptr, backend, policy); // [active_vocab, 1]

        ggml_tensor* fast_hid = owner.config.norm_fastlayer_input ? slow_norm_out : h;
        if (owner.fast_project_in) {
            fast_hid = owner.fast_project_in->forward(*slow_graph.ctx, fast_hid);
        }

        slow_graph.out = ggml_concat(gctx, fast_hid, active_logits, 0); // [fast_dim + active_vocab, 1]
        slow_graph.graph = slow_graph.ctx->build(slow_graph.out, 8192);
        slow_graph.graph->uid = g_next_fish_graph_uid.fetch_add(1, std::memory_order_relaxed);
        slow_graph.executor = std::make_unique<nn::Executor>(backend, nullptr, policy);
        slow_graph.executor->prepare(*slow_graph.ctx, slow_graph.graph);
        slow_graph.ctx->materialize();
        return true;
    }

    bool build_fast_graph(DualARModel& owner) {
        const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(backend);
        fast_graph.ctx = std::make_unique<nn::Context>(8 * 1024 * 1024);
        fast_graph.ctx->set_compute_policy(policy);
        ggml_context* gctx = fast_graph.ctx->native_handle();

        ggml_tensor* pos_view = ggml_view_1d(gctx, fast_ctrl, 1, 0);
        ggml_tensor* len_view = ggml_view_1d(gctx, fast_ctrl, 1, sizeof(int32_t));

        ggml_tensor* h = fast_in;
        for (size_t i = 0; i < owner.fast_layers->size(); ++i) {
            h = (*owner.fast_layers)[i].forward_decode(
                *fast_graph.ctx, h, *fast_kv, static_cast<int>(i), pos_view, len_view, backend);
        }
        h = owner.fast_norm->forward(*fast_graph.ctx, h);
        fast_graph.out = owner.fast_output->forward(*fast_graph.ctx, h); // [codebook_size, 1]
        fast_graph.graph = fast_graph.ctx->build(fast_graph.out, 2048);
        fast_graph.graph->uid = g_next_fish_graph_uid.fetch_add(1, std::memory_order_relaxed);
        fast_graph.executor = std::make_unique<nn::Executor>(backend, nullptr, policy);
        fast_graph.executor->prepare(*fast_graph.ctx, fast_graph.graph);
        fast_graph.ctx->materialize();
        return true;
    }
};

DualARModel::DualARModel() {
    configure(config);
}

DualARModel::DualARModel(const DualARConfig& cfg) {
    configure(cfg);
}

DualARModel::~DualARModel() {
    scratch_.reset();
    free_active_head();
}

void DualARModel::free_active_head() {
    active_lm_head_ = nullptr;
    if (active_head_buf_) {
        ggml_backend_buffer_free(active_head_buf_);
        active_head_buf_ = nullptr;
    }
    if (active_head_ctx_) {
        ggml_free(active_head_ctx_);
        active_head_ctx_ = nullptr;
    }
    active_token_ids_.clear();
}

void DualARModel::configure(const DualARConfig& cfg) {
    config = cfg;
    clear_submodules();

    embeddings = &submodule<FishOptionalEmbedding>("embeddings");
    codebook_embeddings = &submodule<FishOptionalEmbedding>("codebook_embeddings");

    layers = &submodule<nn::ModuleList<FishTransformerBlock>>("layers");
    layers->clear();
    for (int i = 0; i < cfg.n_layer; ++i) {
        auto& layer = layers->emplace_back();
        layer.configure(
            cfg.n_head, cfg.n_kv_heads, cfg.head_dim,
            cfg.rope_base, cfg.norm_eps, cfg.attention_qk_norm, false);
    }
    norm = &submodule<FishRMSNorm>("norm", cfg.norm_eps);

    fast_embeddings = &submodule<FishOptionalEmbedding>("fast_embeddings");
    if (cfg.fast_dim != cfg.dim) {
        fast_project_in = &submodule<nn::Linear>("fast_project_in");
    } else {
        fast_project_in = nullptr;
    }
    fast_layers = &submodule<nn::ModuleList<FishTransformerBlock>>("fast_layers");
    fast_layers->clear();
    for (int i = 0; i < cfg.n_fast_layer; ++i) {
        auto& fl = fast_layers->emplace_back();
        fl.configure(
            cfg.fast_n_head, cfg.fast_n_kv_heads, cfg.fast_head_dim,
            cfg.rope_base, cfg.norm_eps, cfg.fast_attention_qk_norm, false);
    }
    fast_norm = &submodule<FishRMSNorm>("fast_norm", cfg.norm_eps);
    fast_output = &submodule<nn::Linear>("fast_output");
}

bool DualARModel::load(const std::string& path, ggml_backend_t target_backend) {
    if (!target_backend) return false;
    scratch_.reset();
    free_active_head();
    slow_emb_store_.reset();
    codebook_emb_store_.reset();
    fast_emb_store_.reset();

    try {
        nn::io::GGUFSource source(path);
        const gguf_context* gctx = source.metadata_context();
        if (gctx) {
            DualARConfig cfg = config;
            read_gguf_u32(gctx, "fish.lm.vocab_size", cfg.vocab_size);
            read_gguf_u32(gctx, "fish.lm.dim", cfg.dim);
            read_gguf_u32(gctx, "fish.lm.intermediate_size", cfg.intermediate_size);
            read_gguf_u32(gctx, "fish.lm.n_layer", cfg.n_layer);
            read_gguf_u32(gctx, "fish.lm.n_head", cfg.n_head);
            read_gguf_u32(gctx, "fish.lm.n_kv_heads", cfg.n_kv_heads);
            read_gguf_u32(gctx, "fish.lm.head_dim", cfg.head_dim);
            read_gguf_f32(gctx, "fish.lm.rope_base", cfg.rope_base);
            read_gguf_f32(gctx, "fish.lm.norm_eps", cfg.norm_eps);
            read_gguf_u32(gctx, "fish.lm.max_seq_len", cfg.max_seq_len);
            read_gguf_bool(gctx, "fish.lm.attention_qk_norm", cfg.attention_qk_norm);
            read_gguf_bool(gctx, "fish.lm.scale_codebook_embeddings", cfg.scale_codebook_embeddings);
            read_gguf_bool(gctx, "fish.lm.norm_fastlayer_input", cfg.norm_fastlayer_input);
            read_gguf_u32(gctx, "fish.lm.semantic_begin_id", cfg.semantic_begin_id);
            read_gguf_u32(gctx, "fish.lm.semantic_end_id", cfg.semantic_end_id);
            read_gguf_u32(gctx, "fish.lm.im_end_id", cfg.im_end_id);
            read_gguf_u32(gctx, "fish.lm.codebook_size", cfg.codebook_size);
            read_gguf_u32(gctx, "fish.lm.num_codebooks", cfg.num_codebooks);
            read_gguf_u32(gctx, "fish.lm.n_fast_layer", cfg.n_fast_layer);
            read_gguf_u32(gctx, "fish.lm.fast_dim", cfg.fast_dim);
            read_gguf_u32(gctx, "fish.lm.fast_intermediate_size", cfg.fast_intermediate_size);
            read_gguf_u32(gctx, "fish.lm.fast_n_head", cfg.fast_n_head);
            read_gguf_u32(gctx, "fish.lm.fast_n_kv_heads", cfg.fast_n_kv_heads);
            read_gguf_u32(gctx, "fish.lm.fast_head_dim", cfg.fast_head_dim);
            read_gguf_bool(gctx, "fish.lm.fast_attention_qk_norm", cfg.fast_attention_qk_norm);
            configure(cfg);
        }

        auto s_emb = std::make_unique<HostEmbeddingTable>();
        auto cb_emb = std::make_unique<HostEmbeddingTable>();
        auto f_emb = std::make_unique<HostEmbeddingTable>();
        std::optional<size_t> s_idx, cb_idx, f_idx;
        if (!s_emb->load_from_source(source, "embeddings.weight", s_idx) ||
            !cb_emb->load_from_source(source, "codebook_embeddings.weight", cb_idx) ||
            !f_emb->load_from_source(source, "fast_embeddings.weight", f_idx)) {
            return false;
        }
        if (s_emb->dim != config.dim || cb_emb->dim != config.dim || f_emb->dim != config.fast_dim) {
            std::cerr << "[FishSpeech DualAR] embedding dimension mismatch\n";
            return false;
        }
        slow_emb_store_ = std::move(s_emb);
        codebook_emb_store_ = std::move(cb_emb);
        fast_emb_store_ = std::move(f_emb);

        std::unordered_set<size_t> excluded{*s_idx, *cb_idx, *f_idx};
        FilteredSource filtered(source, excluded);
        nn::io::LoadResult loaded = nn::io::load_into(*this, filtered, target_backend);
        if (!loaded) {
            std::cerr << "[FishSpeech DualAR] failed to load weights: " << loaded.error << std::endl;
            return false;
        }
        this->to(target_backend);

        // Extract active LM head rows: [im_end_id] + [semantic_begin_id .. semantic_end_id]
        const int sem_count = config.semantic_end_id - config.semantic_begin_id + 1;
        if (sem_count <= 0) {
            std::cerr << "[FishSpeech DualAR] invalid semantic token range\n";
            return false;
        }
        active_token_ids_.reserve(1 + static_cast<size_t>(sem_count));
        active_token_ids_.push_back(config.im_end_id);
        for (int sid = config.semantic_begin_id; sid <= config.semantic_end_id; ++sid) {
            active_token_ids_.push_back(sid);
        }

        const int64_t active_vocab = static_cast<int64_t>(active_token_ids_.size());
        const size_t rb = slow_emb_store_->row_bytes;
        std::vector<uint8_t> head_bytes(rb * static_cast<size_t>(active_vocab));
        for (size_t i = 0; i < active_token_ids_.size(); ++i) {
            std::memcpy(
                head_bytes.data() + i * rb,
                slow_emb_store_->row_ptr(active_token_ids_[i]),
                rb);
        }

        ggml_init_params h_init{ggml_tensor_overhead() * 4, nullptr, true};
        active_head_ctx_ = ggml_init(h_init);
        if (!active_head_ctx_) return false;
        active_lm_head_ = ggml_new_tensor_2d(
            active_head_ctx_, slow_emb_store_->storage_type, config.dim, active_vocab);
        active_head_buf_ = ggml_backend_alloc_ctx_tensors(active_head_ctx_, target_backend);
        if (!active_head_buf_) return false;
        ggml_backend_tensor_set(active_lm_head_, head_bytes.data(), 0, head_bytes.size());

        return true;
    } catch (const std::exception& e) {
        std::cerr << "[FishSpeech DualAR] load exception: " << e.what() << std::endl;
        return false;
    }
}

bool DualARModel::build_input_embeddings_f32(
    const int32_t* cols, int T, std::vector<float>& out
) const {
    if (!slow_emb_store_ || !codebook_emb_store_ || !cols || T <= 0) return false;
    const int C = config.num_codebooks;
    const int D = config.dim;
    const int stride = C + 1;
    const float inv_scale = config.scale_codebook_embeddings
        ? (1.0f / std::sqrt(static_cast<float>(C + 1)))
        : 1.0f;

    out.assign(static_cast<size_t>(T) * D, 0.0f);
    std::vector<float> tmp_row;

    for (int t = 0; t < T; ++t) {
        const int32_t* col = cols + static_cast<size_t>(t) * stride;
        const int32_t tok = col[0];
        float* dst = out.data() + static_cast<size_t>(t) * D;
        slow_emb_store_->decode_row_f32(tok, dst);

        if (tok >= config.semantic_begin_id && tok <= config.semantic_end_id) {
            for (int c = 0; c < C; ++c) {
                const int64_t cb_idx = static_cast<int64_t>(col[1 + c]) +
                                       static_cast<int64_t>(c) * config.codebook_size;
                codebook_emb_store_->add_row_f32(cb_idx, dst, tmp_row);
            }
            if (inv_scale != 1.0f) {
                for (int d = 0; d < D; ++d) dst[d] *= inv_scale;
            }
        }
    }
    return true;
}

int DualARModel::sample_top_k_top_p(
    const float* logits,
    int vocab,
    float temperature,
    float top_p,
    int top_k,
    std::mt19937_64& rng,
    std::vector<std::pair<float, int32_t>>& work_buf
) {
    if (!logits || vocab <= 0) return 0;
    const int k = std::clamp(top_k, 1, vocab);
    work_buf.resize(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) {
        work_buf[static_cast<size_t>(i)] = {logits[i], i};
    }

    // Top-k partial sort (descending by logit)
    std::partial_sort(
        work_buf.begin(), work_buf.begin() + k, work_buf.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    // Reference softmax over ALL sorted logits in PyTorch, then top-p / top-k mask!
    // Matches logits_to_probs(logits, temp, top_p, top_k):
    // cum_probs is computed on raw logits softmax BEFORE temperature scaling.
    // Outside top_k are masked regardless, so we only need softmax sum of ALL logits to know cum_probs scale!
    float max_logit = work_buf[0].first;
    double total_exp = 0.0;
    for (int i = 0; i < vocab; ++i) {
        const double v = work_buf[static_cast<size_t>(i)].first;
        if (std::isfinite(v)) total_exp += std::exp(v - static_cast<double>(max_logit));
    }
    if (total_exp <= 0.0) return work_buf[0].second;

    const float clamped_temp = std::max(1e-5f, temperature);
    double cum_prob = 0.0;
    int keep = 0;
    for (int i = 0; i < k; ++i) {
        const double p_raw = std::exp(static_cast<double>(work_buf[static_cast<size_t>(i)].first) - max_logit) / total_exp;
        cum_prob += p_raw;
        ++keep;
        if (cum_prob > static_cast<double>(top_p) && i >= 0) {
            // Note in inference.py: sorted_indices_to_remove = (cum_probs > top_p) | top_k_mask; [0] = False.
            // The first token that pushes cum_prob > top_p IS removed unless it is index 0!
            if (i > 0) {
                --keep;
            }
            break;
        }
    }
    keep = std::max(1, keep);

    double sum_w = 0.0;
    const double max_kept = work_buf[0].first / static_cast<double>(clamped_temp);
    std::vector<double> probs(static_cast<size_t>(keep));
    for (int i = 0; i < keep; ++i) {
        const double w = std::exp(static_cast<double>(work_buf[static_cast<size_t>(i)].first) / clamped_temp - max_kept);
        probs[static_cast<size_t>(i)] = w;
        sum_w += w;
    }
    if (sum_w <= 0.0) return work_buf[0].second;

    std::uniform_real_distribution<double> u01(0.0, sum_w);
    double r = u01(rng);
    for (int i = 0; i < keep; ++i) {
        r -= probs[static_cast<size_t>(i)];
        if (r <= 0.0) return work_buf[static_cast<size_t>(i)].second;
    }
    return work_buf[static_cast<size_t>(keep - 1)].second;
}

DualARGenerateResult DualARModel::generate(
    const std::vector<int32_t>& prompt_matrix,
    int prompt_len,
    const DualARGenerationParams& params,
    ggml_backend_t target_backend,
    std::mt19937_64& rng,
    nn::Workspace* workspace,
    const std::function<void(const int32_t*, int, int)>& on_frame
) {
    DualARGenerateResult res;
    ggml_backend_t b = target_backend ? target_backend : backend;
    if (!b || prompt_len <= 0 || !active_lm_head_ || !fast_emb_store_) return res;

    try {
        const int T = prompt_len;
        const int C = config.num_codebooks;
        const int D = config.dim;
        const int FD = config.fast_dim;
        const int active_V = static_cast<int>(active_token_ids_.size());
        const int cb_vocab = config.codebook_size;
        const int max_steps = std::max(1, params.max_new_tokens);
        const int needed_cap = std::min(config.max_seq_len, T + max_steps + 16);

        if (!scratch_ || scratch_->backend != b || scratch_->slow_cap < needed_cap) {
            scratch_ = std::make_unique<DecodeScratch>();
            if (!scratch_->init(*this, b, needed_cap)) {
                scratch_.reset();
                return res;
            }
        }

        // 1. Build prompt input embeddings on CPU & run causal prefill graph
        std::vector<float> prefill_emb;
        if (!build_input_embeddings_f32(prompt_matrix.data(), T, prefill_emb)) {
            return res;
        }

        std::vector<float> slow_packed(static_cast<size_t>(FD + active_V), 0.0f);
        {
            const nn::ComputePolicy policy = nn::ComputePolicy::for_backend(b);
            nn::Context ctx(32 * 1024 * 1024);
            ctx.set_compute_policy(policy);
            ggml_context* gctx = ctx.native_handle();

            ggml_tensor* x = ctx.constant<float>(
                "prefill.x", {D, T}, nn::data::copy(prefill_emb.data(), prefill_emb.size()));
            std::vector<int32_t> pos_vals(static_cast<size_t>(T));
            std::iota(pos_vals.begin(), pos_vals.end(), 0);
            ggml_tensor* pos_t = ctx.constant<int32_t>(
                "prefill.pos", {T}, nn::data::copy(pos_vals.data(), pos_vals.size()));
            const auto mask_vec = build_causal_window_mask(T, config.n_head, -1);
            ggml_tensor* mask_t = ctx.constant<float>(
                "prefill.mask", {T, T, config.n_head}, nn::data::copy(mask_vec.data(), mask_vec.size()));

            for (size_t i = 0; i < layers->size(); ++i) {
                x = (*layers)[i].forward_full(
                    ctx, x, pos_t, mask_t, scratch_->slow_kv.get(), static_cast<int>(i), b);
            }

            const size_t last_off = static_cast<size_t>(T - 1) * x->nb[1];
            ggml_tensor* last_x = ggml_cont(gctx, ggml_view_2d(gctx, x, D, 1, x->nb[1], last_off));
            ggml_tensor* slow_norm_out = norm->forward(ctx, last_x);
            ggml_tensor* active_logits = nn::functional::linear(
                gctx, slow_norm_out, active_lm_head_, nullptr, b, policy);
            ggml_tensor* fast_hid = config.norm_fastlayer_input ? slow_norm_out : last_x;
            if (fast_project_in) {
                fast_hid = fast_project_in->forward(ctx, fast_hid);
            }
            ggml_tensor* packed = ggml_concat(gctx, fast_hid, active_logits, 0);
            ggml_cgraph* graph = ctx.build(packed, 8192);

            nn::Executor executor(b, workspace, policy);
            executor.prepare(ctx, graph);
            ctx.materialize();
            executor.compute(ctx, graph);
            executor.synchronize();

            ggml_backend_tensor_get(packed, slow_packed.data(), 0, slow_packed.size() * sizeof(float));
        }

        if (!params.dump_dir.empty()) {
            dump_f32(params.dump_dir, "prefill_slow_out.bin", slow_packed.data(), static_cast<size_t>(FD));
            dump_f32(params.dump_dir, "prefill_active_logits.bin", slow_packed.data() + FD, static_cast<size_t>(active_V));
        }

        // Rolling RAS window for main tokens
        const int ras_win = std::max(1, params.ras_win_size);
        std::vector<int32_t> ras_window(static_cast<size_t>(ras_win), 0);
        int ras_cursor = 0;

        std::vector<std::pair<float, int32_t>> sort_buf;
        std::vector<float> cb_logits(static_cast<size_t>(cb_vocab), 0.0f);
        std::vector<float> next_slow_in(static_cast<size_t>(D), 0.0f);
        std::vector<float> next_fast_in(static_cast<size_t>(FD), 0.0f);
        std::vector<int32_t> cur_frame(static_cast<size_t>(C + 1), 0);

        for (int step_idx = 0; step_idx < max_steps; ++step_idx) {
            const float* fast_hid_cur = slow_packed.data();
            const float* active_logits = slow_packed.data() + FD;

            // Sample main token (normal + high-temp RAS fallback)
            const int normal_idx = sample_top_k_top_p(
                active_logits, active_V, params.temperature, params.top_p, params.top_k, rng, sort_buf);
            const int high_idx = sample_top_k_top_p(
                active_logits, active_V, params.ras_high_temp, params.ras_high_top_p, params.top_k, rng, sort_buf);

            int32_t main_tok = active_token_ids_[static_cast<size_t>(normal_idx)];
            const bool is_sem = (main_tok >= config.semantic_begin_id && main_tok <= config.semantic_end_id);
            bool in_win = false;
            if (is_sem) {
                for (int32_t prev : ras_window) {
                    if (prev == main_tok) { in_win = true; break; }
                }
            }
            if (in_win && is_sem) {
                main_tok = active_token_ids_[static_cast<size_t>(high_idx)];
            }

            cur_frame[0] = main_tok;
            ras_window[static_cast<size_t>(ras_cursor)] = main_tok;
            ras_cursor = (ras_cursor + 1) % ras_win;

            if (main_tok == config.im_end_id) {
                res.hit_im_end = true;
                break;
            }

            // Fast transformer step 0: feed slow hidden state at pos=0, len=1
            if (scratch_->fast_in_host && scratch_->fast_ctrl_host) {
                std::memcpy(scratch_->fast_in_host, fast_hid_cur, static_cast<size_t>(FD) * sizeof(float));
                scratch_->fast_ctrl_host[0] = 0;
                scratch_->fast_ctrl_host[1] = 1;
                ggml_backend_tensor_set(scratch_->fast_in, scratch_->fast_in_host, 0, static_cast<size_t>(FD) * sizeof(float));
                ggml_backend_tensor_set(scratch_->fast_ctrl, scratch_->fast_ctrl_host, 0, 2 * sizeof(int32_t));
            } else {
                const int32_t fctrl[2] = {0, 1};
                ggml_backend_tensor_set(scratch_->fast_in, fast_hid_cur, 0, static_cast<size_t>(FD) * sizeof(float));
                ggml_backend_tensor_set(scratch_->fast_ctrl, fctrl, 0, sizeof(fctrl));
            }
            scratch_->fast_graph.executor->compute(*scratch_->fast_graph.ctx, scratch_->fast_graph.graph);
            if (!scratch_->is_cpu) scratch_->fast_graph.executor->synchronize();

            int32_t prev_code = std::clamp(main_tok - config.semantic_begin_id, 0, cb_vocab - 1);
            cur_frame[1] = prev_code;

            for (int cb = 1; cb < C; ++cb) {
                fast_emb_store_->decode_row_f32(prev_code, next_fast_in.data());
                if (scratch_->fast_in_host && scratch_->fast_ctrl_host) {
                    std::memcpy(scratch_->fast_in_host, next_fast_in.data(), static_cast<size_t>(FD) * sizeof(float));
                    scratch_->fast_ctrl_host[0] = cb;
                    scratch_->fast_ctrl_host[1] = cb + 1;
                    ggml_backend_tensor_set(scratch_->fast_in, scratch_->fast_in_host, 0, static_cast<size_t>(FD) * sizeof(float));
                    ggml_backend_tensor_set(scratch_->fast_ctrl, scratch_->fast_ctrl_host, 0, 2 * sizeof(int32_t));
                } else {
                    const int32_t fctrl[2] = {cb, cb + 1};
                    ggml_backend_tensor_set(scratch_->fast_in, next_fast_in.data(), 0, static_cast<size_t>(FD) * sizeof(float));
                    ggml_backend_tensor_set(scratch_->fast_ctrl, fctrl, 0, sizeof(fctrl));
                }
                scratch_->fast_graph.executor->compute(*scratch_->fast_graph.ctx, scratch_->fast_graph.graph);
                if (!scratch_->is_cpu) scratch_->fast_graph.executor->synchronize();

                float* fout = scratch_->fast_out_host ? scratch_->fast_out_host : scratch_->fallback_fast_out.data();
                ggml_backend_tensor_get(scratch_->fast_graph.out, fout, 0, static_cast<size_t>(cb_vocab) * sizeof(float));
                if (step_idx == 0 && cb == 1 && !params.dump_dir.empty()) {
                    dump_f32(params.dump_dir, "step0_fast_cb1_logits.bin", fout, static_cast<size_t>(cb_vocab));
                }
                prev_code = sample_top_k_top_p(
                    fout, cb_vocab, params.temperature, params.top_p, params.top_k, rng, sort_buf);
                cur_frame[static_cast<size_t>(1 + cb)] = prev_code;
            }

            // Append generated frame [C] codes
            res.codes.insert(res.codes.end(), cur_frame.begin() + 1, cur_frame.end());
            res.generated_frames = step_idx + 1;
            if (on_frame) {
                on_frame(cur_frame.data() + 1, C, step_idx);
            }

            if (step_idx + 1 >= max_steps || T + step_idx >= scratch_->slow_cap) {
                break;
            }

            // Advance slow transformer with cur_frame
            if (!build_input_embeddings_f32(cur_frame.data(), 1, next_slow_in)) {
                break;
            }
            const int32_t pos_id = T + step_idx;
            const int32_t valid_len = pos_id + 1;
            if (scratch_->slow_in_host && scratch_->slow_ctrl_host) {
                std::memcpy(scratch_->slow_in_host, next_slow_in.data(), static_cast<size_t>(D) * sizeof(float));
                scratch_->slow_ctrl_host[0] = pos_id;
                scratch_->slow_ctrl_host[1] = valid_len;
                ggml_backend_tensor_set(scratch_->slow_in, scratch_->slow_in_host, 0, static_cast<size_t>(D) * sizeof(float));
                ggml_backend_tensor_set(scratch_->slow_ctrl, scratch_->slow_ctrl_host, 0, 2 * sizeof(int32_t));
            } else {
                const int32_t sctrl[2] = {pos_id, valid_len};
                ggml_backend_tensor_set(scratch_->slow_in, next_slow_in.data(), 0, static_cast<size_t>(D) * sizeof(float));
                ggml_backend_tensor_set(scratch_->slow_ctrl, sctrl, 0, sizeof(sctrl));
            }
            scratch_->slow_graph.executor->compute(*scratch_->slow_graph.ctx, scratch_->slow_graph.graph);
            if (!scratch_->is_cpu) scratch_->slow_graph.executor->synchronize();

            float* sout = scratch_->slow_packed_out_host ? scratch_->slow_packed_out_host : scratch_->fallback_slow_out.data();
            ggml_backend_tensor_get(scratch_->slow_graph.out, sout, 0, slow_packed.size() * sizeof(float));
            std::memcpy(slow_packed.data(), sout, slow_packed.size() * sizeof(float));
        }

        return res;
    } catch (const std::exception& e) {
        std::cerr << "[FishSpeech DualAR] generate exception: " << e.what() << std::endl;
        return DualARGenerateResult{};
    }
}

} // namespace fish_speech
