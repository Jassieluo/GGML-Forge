#include "models/speech_tokenizer.h"

#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>

namespace qwen3_tts {
namespace {

bool read_st_u32(const gguf_context* ctx, const char* key, int& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_UINT32) {
        out = static_cast<int>(gguf_get_val_u32(ctx, idx));
        return true;
    }
    if (t == GGUF_TYPE_INT32) {
        out = gguf_get_val_i32(ctx, idx);
        return true;
    }
    return false;
}

bool read_st_f32(const gguf_context* ctx, const char* key, float& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_FLOAT32) return false;
    out = gguf_get_val_f32(ctx, idx);
    return true;
}

bool read_st_str(const gguf_context* ctx, const char* key, std::string& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_STRING) return false;
    out = gguf_get_val_str(ctx, idx);
    return true;
}

void tensor_to_f32_vector(const ggml_tensor* t, std::vector<float>& out) {
    const int64_t n = ggml_nelements(t);
    out.resize(static_cast<size_t>(n));
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    if (t->buffer) {
        ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    } else if (t->data) {
        std::memcpy(raw.data(), t->data, nbytes);
    }
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), raw.data(), nbytes);
    } else if (const auto* traits = ggml_get_type_traits(t->type); traits && traits->to_float) {
        traits->to_float(raw.data(), out.data(), n);
    }
}

void rvq_quantize_residual(
    std::vector<float>& residual, // [T, D] row-major (i.e. GGML [D, T])
    int T,
    int D,
    const std::vector<std::vector<float>>& embeds,
    const std::vector<std::vector<float>>& half_norm_sq,
    int bins,
    std::vector<int32_t>& out_codes // [n_q, T]
) {
    const int n_q = static_cast<int>(embeds.size());
    out_codes.resize(static_cast<size_t>(n_q) * T);
    for (int q = 0; q < n_q; ++q) {
        const float* cb = embeds[static_cast<size_t>(q)].data();
        const float* hns = half_norm_sq[static_cast<size_t>(q)].data();
        for (int t = 0; t < T; ++t) {
            float* r = residual.data() + static_cast<size_t>(t) * D;
            int best_k = 0;
            float best_score = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < bins; ++k) {
                const float* e = cb + static_cast<size_t>(k) * D;
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += r[d] * e[d];
                }
                const float score = dot - hns[k];
                if (score > best_score) {
                    best_score = score;
                    best_k = k;
                }
            }
            out_codes[static_cast<size_t>(q) * T + t] = best_k;
            const float* chosen = cb + static_cast<size_t>(best_k) * D;
            for (int d = 0; d < D; ++d) {
                r[d] -= chosen[d];
            }
        }
    }
}

} // namespace

// ---------------- Decoder Methods ----------------

void DecoderRVQGroup::configure(int n_q) {
    vq.layers.clear();
    for (int i = 0; i < n_q; ++i) {
        vq.layers.emplace_back();
    }
}

ggml_tensor* DecoderRVQGroup::forward(
    nn::Context& context,
    const std::vector<ggml_tensor*>& indices_per_q,
    ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* sum = nullptr;
    for (size_t i = 0; i < indices_per_q.size(); ++i) {
        ggml_tensor* e = vq.layers[i].codebook.forward(context, indices_per_q[i]); // [256, T]
        sum = sum ? ggml_add(ctx, sum, e) : e;
    }
    // Transpose [256, T] -> [T, 256] for Conv1d(256 -> 512, k=1)
    ggml_tensor* sum_t = ggml_cont(ctx, ggml_transpose(ctx, sum));
    return output_proj.forward_lcn(context, sum_t); // [T, 512]
}

ggml_tensor* DecoderPreTransformerLayer::forward(
    nn::Context& context,
    ggml_tensor* x,
    ggml_tensor* pos_tensor,
    ggml_tensor* mask,
    ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* h = input_layernorm.forward(context, x);
    h = self_attn.forward_full(context, h, pos_tensor, mask, selected_backend);
    h = self_attn_layer_scale.forward(context, h);
    x = ggml_add(ctx, x, h);

    h = post_attention_layernorm.forward(context, x);
    h = mlp.forward(context, h);
    h = mlp_layer_scale.forward(context, h);
    return ggml_add(ctx, x, h);
}

void DecoderPreTransformer::configure(const Qwen3TTSTokenizerConfig& cfg) {
    layers.clear();
    for (int i = 0; i < cfg.dec_num_layers; ++i) {
        auto& l = layers.emplace_back();
        l.input_layernorm.eps = cfg.dec_rms_norm_eps;
        l.post_attention_layernorm.eps = cfg.dec_rms_norm_eps;
        l.self_attn.n_heads = cfg.dec_num_heads;
        l.self_attn.n_kv_heads = cfg.dec_num_kv_heads;
        l.self_attn.head_dim = cfg.dec_head_dim;
        l.self_attn.rms_norm_eps = cfg.dec_rms_norm_eps;
        l.self_attn.rope_theta = cfg.dec_rope_theta;
        l.self_attn.max_position_embeddings = 8000;
        l.self_attn.configure_qk_norm(false);
    }
    norm.eps = cfg.dec_rms_norm_eps;
}

ggml_tensor* DecoderPreTransformer::forward(
    nn::Context& context,
    ggml_tensor* x, // [T, 1024]
    const Qwen3TTSTokenizerConfig& cfg,
    ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    const int T = static_cast<int>(x->ne[0]);
    ggml_tensor* h = ggml_cont(ctx, ggml_transpose(ctx, x)); // [1024, T]
    h = input_proj.forward(context, h);                       // [512, T]

    std::vector<int32_t> pos(static_cast<size_t>(T));
    std::iota(pos.begin(), pos.end(), 0);
    ggml_tensor* pos_t = context.constant<int32_t>(
        "dec.pre_tf.pos", {T}, nn::data::copy(pos.data(), T));
    const auto mask_vec = nn::functional::causal_mask(T, cfg.dec_num_heads, cfg.dec_sliding_window);
    ggml_tensor* mask_t = context.constant<float>(
        "dec.pre_tf.mask", {T, T, cfg.dec_num_heads}, nn::data::copy(mask_vec.data(), mask_vec.size()));

    for (size_t i = 0; i < layers.size(); ++i) {
        h = layers[i].forward(context, h, pos_t, mask_t, selected_backend);
    }
    h = norm.forward(context, h);
    h = output_proj.forward(context, h);                      // [1024, T]
    return ggml_cont(ctx, ggml_transpose(ctx, h));            // [T, 1024]
}

ggml_tensor* DecoderConvNeXtBlock::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    (void)selected_backend;
    ggml_context* ctx = context.native_handle();
    ggml_tensor* h = dwconv.forward(context, input); // [L, 1024]
    h = ggml_cont(ctx, ggml_transpose(ctx, h));                        // [1024, L]
    h = norm.forward(context, h);
    h = pwconv1.forward(context, h);                                   // [4096, L]
    h = ggml_gelu_erf(ctx, h);
    h = pwconv2.forward(context, h);                                   // [1024, L]
    h = ggml_mul(ctx, h, gamma.tensor());
    h = ggml_cont(ctx, ggml_transpose(ctx, h));                        // [L, 1024]
    return ggml_add(ctx, input, h);
}

ggml_tensor* DecoderUpsampleStage::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_tensor* h = upconv.forward(context, input);
    return convnext.forward(context, h, selected_backend);
}

ggml_tensor* DecoderResidualUnit::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    (void)selected_backend;
    ggml_tensor* h = act1.forward(context, input);
    h = conv1.forward(context, h);
    h = act2.forward(context, h);
    h = conv2.forward(context, h);
    return ggml_add(context.native_handle(), input, h);
}

ggml_tensor* DecoderBlockInner::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_tensor* h = act0.forward(context, input);
    h = upconv.forward(context, h);
    h = res1.forward(context, h, selected_backend);
    h = res2.forward(context, h, selected_backend);
    return res3.forward(context, h, selected_backend);
}

ggml_tensor* DecoderAcousticStack::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_tensor* h = conv_in.forward(context, input);
    h = block1.forward(context, h, selected_backend);
    h = block2.forward(context, h, selected_backend);
    h = block3.forward(context, h, selected_backend);
    h = block4.forward(context, h, selected_backend);
    h = snake_out.forward(context, h);
    h = conv_out.forward(context, h);
    return ggml_clamp(context.native_handle(), h, -1.0f, 1.0f);
}

void Qwen3TTSDecoder12Hz::configure(const Qwen3TTSTokenizerConfig& cfg) {
    quantizer.rvq_first.configure(1);
    quantizer.rvq_rest.configure(cfg.dec_num_quantizers - 1);
    pre_transformer.configure(cfg);
    upsample.clear();
    for (int f : cfg.dec_upsampling_ratios) {
        upsample.emplace_back(f);
    }
    const std::vector<int>& r = cfg.dec_upsample_rates;
    if (r.size() >= 4) {
        decoder.block1.block.upconv.kernel_size = 2 * r[0];
        decoder.block1.block.upconv.conv.stride = r[0];
        decoder.block2.block.upconv.kernel_size = 2 * r[1];
        decoder.block2.block.upconv.conv.stride = r[1];
        decoder.block3.block.upconv.kernel_size = 2 * r[2];
        decoder.block3.block.upconv.conv.stride = r[2];
        decoder.block4.block.upconv.kernel_size = 2 * r[3];
        decoder.block4.block.upconv.conv.stride = r[3];
    }
}

ggml_tensor* Qwen3TTSDecoder12Hz::forward_chunk(
    nn::Context& context,
    const std::vector<ggml_tensor*>& codes_per_q,
    const Qwen3TTSTokenizerConfig& cfg,
    ggml_backend_t selected_backend
) {
    std::vector<ggml_tensor*> first_vec = {codes_per_q[0]};
    std::vector<ggml_tensor*> rest_vec(codes_per_q.begin() + 1, codes_per_q.end());
    ggml_tensor* q1 = quantizer.rvq_first.forward(context, first_vec, selected_backend);
    ggml_tensor* q2 = quantizer.rvq_rest.forward(context, rest_vec, selected_backend);
    ggml_tensor* hidden = ggml_add(context.native_handle(), q1, q2); // [T, 512]

    hidden = pre_conv.forward(context, hidden);     // [T, 1024]
    hidden = pre_transformer.forward(context, hidden, cfg, selected_backend); // [T, 1024]
    for (size_t i = 0; i < upsample.size(); ++i) {
        hidden = upsample[i].forward(context, hidden, selected_backend);
    }
    return decoder.forward(context, hidden, selected_backend);        // [T * 1920, 1]
}

// ---------------- Encoder Methods (Mimi 12Hz) ----------------

ggml_tensor* MimiResnetBlockInner::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    (void)selected_backend;
    ggml_context* ctx = context.native_handle();
    ggml_tensor* h = ggml_elu(ctx, input);
    h = conv1.forward(context, h);
    h = ggml_elu(ctx, h);
    return conv2.forward(context, h);
}

ggml_tensor* MimiSeanetLayers::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* h = conv_in.forward(context, input);
    h = down0.forward(context, ggml_elu(ctx, res0.forward(context, h, selected_backend)));
    h = down1.forward(context, ggml_elu(ctx, res1.forward(context, h, selected_backend)));
    h = down2.forward(context, ggml_elu(ctx, res2.forward(context, h, selected_backend)));
    h = down3.forward(context, ggml_elu(ctx, res3.forward(context, h, selected_backend)));
    return conv_out.forward(context, ggml_elu(ctx, h));
}

ggml_tensor* MimiMLP::forward(nn::Context& context, ggml_tensor* input) {
    ggml_tensor* h = fc1.forward(context, input);
    h = ggml_gelu_erf(context.native_handle(), h);
    return fc2.forward(context, h);
}

ggml_tensor* MimiTransformerLayer::forward(
    nn::Context& context,
    ggml_tensor* x,
    ggml_tensor* pos_tensor,
    ggml_tensor* mask,
    ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    ggml_tensor* h = input_layernorm.forward(context, x);
    h = self_attn.forward_full(context, h, pos_tensor, mask, selected_backend);
    h = self_attn_layer_scale.forward(context, h);
    x = ggml_add(ctx, x, h);

    h = post_attention_layernorm.forward(context, x);
    h = mlp.forward(context, h);
    h = mlp_layer_scale.forward(context, h);
    return ggml_add(ctx, x, h);
}

void MimiTransformer::configure(const Qwen3TTSTokenizerConfig& cfg) {
    layers.clear();
    for (int i = 0; i < cfg.enc_num_layers; ++i) {
        auto& l = layers.emplace_back();
        l.input_layernorm.eps = cfg.enc_norm_eps;
        l.post_attention_layernorm.eps = cfg.enc_norm_eps;
        l.self_attn.n_heads = cfg.enc_num_heads;
        l.self_attn.n_kv_heads = cfg.enc_num_kv_heads;
        l.self_attn.head_dim = cfg.enc_head_dim;
        l.self_attn.rms_norm_eps = cfg.enc_norm_eps;
        l.self_attn.rope_theta = cfg.enc_rope_theta;
        l.self_attn.max_position_embeddings = 8000;
        l.self_attn.configure_qk_norm(false);
    }
}

ggml_tensor* MimiTransformer::forward(
    nn::Context& context,
    ggml_tensor* x, // [T_enc, 512]
    const Qwen3TTSTokenizerConfig& cfg,
    ggml_backend_t selected_backend
) {
    ggml_context* ctx = context.native_handle();
    const int T = static_cast<int>(x->ne[0]);
    ggml_tensor* h = ggml_cont(ctx, ggml_transpose(ctx, x)); // [512, T_enc]

    std::vector<int32_t> pos(static_cast<size_t>(T));
    std::iota(pos.begin(), pos.end(), 0);
    ggml_tensor* pos_t = context.constant<int32_t>(
        "enc.tf.pos", {T}, nn::data::copy(pos.data(), T));
    const auto mask_vec = nn::functional::causal_mask(T, cfg.enc_num_heads, cfg.enc_sliding_window);
    ggml_tensor* mask_t = context.constant<float>(
        "enc.tf.mask", {T, T, cfg.enc_num_heads}, nn::data::copy(mask_vec.data(), mask_vec.size()));

    for (size_t i = 0; i < layers.size(); ++i) {
        h = layers[i].forward(context, h, pos_t, mask_t, selected_backend);
    }
    return ggml_cont(ctx, ggml_transpose(ctx, h));            // [T_enc, 512]
}

void MimiRVQEncoder::configure(int n_q) {
    input_proj.stride = 1;
    input_proj.padding = 0;
    input_proj.dilation = 1;
    input_proj.groups = 1;
    layers.clear();
    for (int i = 0; i < n_q; ++i) {
        layers.emplace_back();
    }
}

void Qwen3TTSEncoder12Hz::configure(const Qwen3TTSTokenizerConfig& cfg) {
    encoder_transformer.configure(cfg);
    quantizer.semantic.configure(1);
    quantizer.acoustic.configure(cfg.enc_valid_quantizers - 1);
}

// ---------------- SpeechTokenizer Top-Level ----------------

Qwen3TTSSpeechTokenizer12Hz::Qwen3TTSSpeechTokenizer12Hz() {
    configure(config);
}

Qwen3TTSSpeechTokenizer12Hz::Qwen3TTSSpeechTokenizer12Hz(const Qwen3TTSTokenizerConfig& cfg) {
    configure(cfg);
}

void Qwen3TTSSpeechTokenizer12Hz::configure(const Qwen3TTSTokenizerConfig& cfg) {
    config = cfg;
    decoder.configure(config);
    encoder.configure(config);

    // One-shot reference encoder can safely use Q4_K; protect upsample, transformer output paths,
    // and decoder boundary convs while leaving acoustic blocks in Q6_K and q/k/gate/up in Q4_K.
    encoder.for_each_parameter([](std::string_view, nn::Parameter& param) {
        if (param.sensitivity() == nn::Parameter::Sensitivity::normal) {
            param.set_sensitivity(nn::Parameter::Sensitivity::low);
        }
    });
    decoder.upsample.for_each_parameter([](std::string_view, nn::Parameter& param) {
        if (param.sensitivity() == nn::Parameter::Sensitivity::normal) {
            param.set_sensitivity(nn::Parameter::Sensitivity::high);
        }
    });
    decoder.pre_transformer.for_each_parameter([](std::string_view path, nn::Parameter& param) {
        if (param.sensitivity() == nn::Parameter::Sensitivity::normal &&
            (path.find("input_proj.weight") != std::string_view::npos ||
             path.find("output_proj.weight") != std::string_view::npos ||
             path.find("v_proj.weight") != std::string_view::npos ||
             path.find("o_proj.weight") != std::string_view::npos ||
             path.find("down_proj.weight") != std::string_view::npos)) {
            param.set_sensitivity(nn::Parameter::Sensitivity::high);
        }
    });
    decoder.decoder.conv_in.conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    decoder.decoder.conv_out.conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

bool Qwen3TTSSpeechTokenizer12Hz::load(
    const std::string& path,
    ggml_backend_t target_backend,
    ggml_backend_t encoder_backend
) {
    if (!target_backend) return false;
    ggml_backend_t enc_b = encoder_backend ? encoder_backend : target_backend;
    encoder_backend_ = enc_b;
    encoder_cache_.ready = false;

    std::unique_ptr<nn::io::GGUFSource> source;
    try {
        source = std::make_unique<nn::io::GGUFSource>(path);
    } catch (const std::exception& error) {
        std::cerr << "[Qwen3TTS Tokenizer] " << error.what() << "\n";
        return false;
    }

    const gguf_context* meta = source->metadata_context();
    std::string arch;
    if (!read_st_str(meta, "general.architecture", arch) || arch != "qwen3_tts_tokenizer") {
        std::cerr << "[Qwen3TTS Tokenizer] Invalid GGUF architecture: '" << arch << "'\n";
        return false;
    }

    Qwen3TTSTokenizerConfig cfg;
    read_st_u32(meta, "qwen3_tts_tokenizer.input_sample_rate", cfg.input_sample_rate);
    read_st_u32(meta, "qwen3_tts_tokenizer.output_sample_rate", cfg.output_sample_rate);
    read_st_u32(meta, "qwen3_tts_tokenizer.decode_upsample_rate", cfg.decode_upsample_rate);
    read_st_u32(meta, "qwen3_tts_tokenizer.encode_downsample_rate", cfg.encode_downsample_rate);

    read_st_u32(meta, "qwen3_tts_tokenizer.decoder.num_quantizers", cfg.dec_num_quantizers);
    read_st_u32(meta, "qwen3_tts_tokenizer.decoder.num_hidden_layers", cfg.dec_num_layers);
    read_st_u32(meta, "qwen3_tts_tokenizer.decoder.num_attention_heads", cfg.dec_num_heads);
    read_st_u32(meta, "qwen3_tts_tokenizer.decoder.num_key_value_heads", cfg.dec_num_kv_heads);
    read_st_u32(meta, "qwen3_tts_tokenizer.decoder.head_dim", cfg.dec_head_dim);
    read_st_u32(meta, "qwen3_tts_tokenizer.decoder.sliding_window", cfg.dec_sliding_window);
    read_st_f32(meta, "qwen3_tts_tokenizer.decoder.rms_norm_eps", cfg.dec_rms_norm_eps);
    read_st_f32(meta, "qwen3_tts_tokenizer.decoder.rope_theta", cfg.dec_rope_theta);

    read_st_u32(meta, "qwen3_tts_tokenizer.encoder.valid_num_quantizers", cfg.enc_valid_quantizers);
    read_st_u32(meta, "qwen3_tts_tokenizer.encoder.num_hidden_layers", cfg.enc_num_layers);
    read_st_u32(meta, "qwen3_tts_tokenizer.encoder.num_attention_heads", cfg.enc_num_heads);
    read_st_u32(meta, "qwen3_tts_tokenizer.encoder.num_key_value_heads", cfg.enc_num_kv_heads);
    read_st_u32(meta, "qwen3_tts_tokenizer.encoder.head_dim", cfg.enc_head_dim);
    read_st_u32(meta, "qwen3_tts_tokenizer.encoder.sliding_window", cfg.enc_sliding_window);
    read_st_f32(meta, "qwen3_tts_tokenizer.encoder.norm_eps", cfg.enc_norm_eps);
    read_st_f32(meta, "qwen3_tts_tokenizer.encoder.rope_theta", cfg.enc_rope_theta);

    configure(cfg);

    nn::io::LoadResult loaded = nn::io::load_into(
        *this, *source, [&](std::string_view p) {
            return (enc_b != target_backend && p.rfind("encoder.", 0) == 0) ? enc_b : target_backend;
        });
    if (!loaded) {
        std::cerr << "[Qwen3TTS Tokenizer] Load failed: " << loaded.error << "\n";
        return false;
    }
    this->to(target_backend);
    encoder.to(enc_b);
    prepare_encoder_codebook_cache();
    return true;
}

void Qwen3TTSSpeechTokenizer12Hz::prepare_encoder_codebook_cache() {
    encoder_cache_.ready = false;
    encoder_cache_.dim = config.enc_codebook_dim;
    encoder_cache_.bins = config.enc_codebook_size;
    encoder_cache_.semantic_embeds.clear();
    encoder_cache_.semantic_half_norm_sq.clear();
    encoder_cache_.acoustic_embeds.clear();
    encoder_cache_.acoustic_half_norm_sq.clear();

    const int D = encoder_cache_.dim;
    const int V = encoder_cache_.bins;
    auto cache_group = [&](MimiRVQEncoder& group,
                           std::vector<std::vector<float>>& embeds,
                           std::vector<std::vector<float>>& norms) {
        embeds.resize(group.layers.size());
        norms.resize(group.layers.size());
        for (size_t i = 0; i < group.layers.size(); ++i) {
            tensor_to_f32_vector(group.layers[i].codebook.weight.tensor(), embeds[i]);
            norms[i].resize(static_cast<size_t>(V));
            for (int k = 0; k < V; ++k) {
                const float* e = embeds[i].data() + static_cast<size_t>(k) * D;
                double s2 = 0.0;
                for (int d = 0; d < D; ++d) s2 += static_cast<double>(e[d]) * static_cast<double>(e[d]);
                norms[i][static_cast<size_t>(k)] = static_cast<float>(0.5 * s2);
            }
        }
    };

    cache_group(encoder.quantizer.semantic, encoder_cache_.semantic_embeds, encoder_cache_.semantic_half_norm_sq);
    cache_group(encoder.quantizer.acoustic, encoder_cache_.acoustic_embeds, encoder_cache_.acoustic_half_norm_sq);
    encoder_cache_.ready = true;
}

std::vector<float> Qwen3TTSSpeechTokenizer12Hz::decode(
    const int32_t* codes,
    int n_frames,
    ggml_backend_t selected_backend,
    nn::Workspace* workspace,
    int chunk_size,
    int left_context_size
) {
    ggml_backend_t b = selected_backend ? selected_backend : backend;
    if (!b || !codes || n_frames <= 0) return {};

    const int G = config.dec_num_quantizers;
    nn::ComputePolicy policy = nn::ComputePolicy::for_backend(b);
    policy.activation_type = GGML_TYPE_F32;

    std::vector<float> all_wav;
    all_wav.reserve(static_cast<size_t>(n_frames) * config.decode_upsample_rate);

    int start_index = 0;
    while (start_index < n_frames) {
        const int end_index = std::min(start_index + chunk_size, n_frames);
        const int context_size = (start_index - left_context_size > 0) ? left_context_size : start_index;
        const int chunk_start = start_index - context_size;
        const int chunk_frames = end_index - chunk_start;

        nn::Context ctx(16 * 1024 * 1024, b);
        ctx.set_compute_policy(policy);
        std::vector<ggml_tensor*> q_tensors(static_cast<size_t>(G), nullptr);
        std::vector<int32_t> col(static_cast<size_t>(chunk_frames));
        for (int g = 0; g < G; ++g) {
            for (int t = 0; t < chunk_frames; ++t) {
                col[static_cast<size_t>(t)] = std::max<int32_t>(0, codes[(chunk_start + t) * G + g]);
            }
            q_tensors[static_cast<size_t>(g)] = ctx.constant<int32_t>(
                "dec.q" + std::to_string(g), {chunk_frames}, nn::data::copy(col.data(), chunk_frames));
        }

        ggml_tensor* wav_tensor = decoder.forward_chunk(ctx, q_tensors, config, b);
        ggml_cgraph* graph = ctx.build(wav_tensor);

        nn::Executor executor(b, workspace, policy);
        executor.prepare(ctx, graph);
        ctx.materialize();
        executor.compute(ctx, graph);
        executor.synchronize();

        const int64_t total_samples = ggml_nelements(wav_tensor);
        std::vector<float> chunk_wav(static_cast<size_t>(total_samples));
        ggml_backend_tensor_get(
            wav_tensor, chunk_wav.data(), 0, static_cast<size_t>(total_samples) * sizeof(float));

        const int64_t trim_left = static_cast<int64_t>(context_size) * config.decode_upsample_rate;
        const int64_t expected_keep = static_cast<int64_t>(end_index - start_index) * config.decode_upsample_rate;
        if (trim_left < total_samples) {
            const int64_t available = total_samples - trim_left;
            const int64_t count = std::min(available, expected_keep);
            all_wav.insert(all_wav.end(), chunk_wav.begin() + trim_left, chunk_wav.begin() + trim_left + count);
        }

        start_index = end_index;
    }

    return all_wav;
}

std::vector<int32_t> Qwen3TTSSpeechTokenizer12Hz::encode(
    const float* audio_24k,
    size_t sample_count,
    int& out_frames,
    ggml_backend_t selected_backend,
    nn::Workspace* workspace
) {
    out_frames = 0;
    ggml_backend_t b = selected_backend ? selected_backend : (encoder_backend_ ? encoder_backend_ : backend);
    if (!b || !audio_24k || sample_count == 0) return {};
    if (!encoder_cache_.ready) prepare_encoder_codebook_cache();

    nn::ComputePolicy policy = nn::ComputePolicy::for_backend(b);
    policy.activation_type = GGML_TYPE_F32;
    nn::Context ctx(16 * 1024 * 1024, b);
    ctx.set_compute_policy(policy);
    ggml_context* gctx = ctx.native_handle();

    ggml_tensor* wav_t = ctx.constant<float>(
        "enc.audio", {static_cast<int64_t>(sample_count), 1}, nn::data::copy(audio_24k, sample_count));
    ggml_tensor* h = encoder.encoder.forward(ctx, wav_t, b);                 // [T_enc, 512]
    h = encoder.encoder_transformer.forward(ctx, h, config, b);            // [T_enc, 512]
    h = encoder.downsample.forward(ctx, h);                               // [T_frames, 512]

    ggml_tensor* sem_in = encoder.quantizer.semantic.input_proj.forward_lcn(ctx, h); // [T_frames, 256]
    ggml_tensor* aco_in = encoder.quantizer.acoustic.input_proj.forward_lcn(ctx, h); // [T_frames, 256]
    ggml_tensor* sem_t = ggml_cont(gctx, ggml_transpose(gctx, sem_in));      // [256, T_frames]
    ggml_tensor* aco_t = ggml_cont(gctx, ggml_transpose(gctx, aco_in));      // [256, T_frames]

    ggml_cgraph* graph = ctx.build({sem_t, aco_t});
    nn::Executor executor(b, workspace, policy);
    executor.prepare(ctx, graph);
    ctx.materialize();
    executor.compute(ctx, graph);
    executor.synchronize();

    const int T = static_cast<int>(sem_t->ne[1]);
    const int D = encoder_cache_.dim;
    std::vector<float> sem_host, aco_host;
    tensor_to_f32_vector(sem_t, sem_host);
    tensor_to_f32_vector(aco_t, aco_host);

    std::vector<int32_t> sem_codes, aco_codes;
    rvq_quantize_residual(
        sem_host, T, D, encoder_cache_.semantic_embeds, encoder_cache_.semantic_half_norm_sq,
        encoder_cache_.bins, sem_codes);
    rvq_quantize_residual(
        aco_host, T, D, encoder_cache_.acoustic_embeds, encoder_cache_.acoustic_half_norm_sq,
        encoder_cache_.bins, aco_codes);

    const int valid_frames = static_cast<int>((sample_count + config.encode_downsample_rate - 1) / config.encode_downsample_rate);
    const int keep_frames = std::min(T, valid_frames);
    const int G = config.enc_valid_quantizers; // 16

    std::vector<int32_t> out(static_cast<size_t>(keep_frames) * G);
    for (int t = 0; t < keep_frames; ++t) {
        out[static_cast<size_t>(t) * G + 0] = sem_codes[static_cast<size_t>(t)];
        for (int g = 1; g < G; ++g) {
            out[static_cast<size_t>(t) * G + g] = aco_codes[static_cast<size_t>(g - 1) * T + t];
        }
    }
    out_frames = keep_frames;
    return out;
}

} // namespace qwen3_tts
