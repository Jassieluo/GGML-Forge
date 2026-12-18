#include "models/speech_tokenizer.h"

#include "gguf.h"
#include "io/gguf.h"
#include "io/gguf_metadata.h"
#include "io/load.h"
#include "runtime/executor.h"
#include "runtime/graph.h"
#include "runtime/policy.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>

namespace qwen3_tts {
namespace {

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
    } else if (const ggml_type_traits* traits = ggml_get_type_traits(t->type); traits && traits->to_float) {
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

tensor::Tensor elu_tensor(const tensor::Tensor& x) {
    tensor::Context& context = tensor::require_context(x);
    ggml_tensor* raw = ggml_elu(context.native_handle(), x.as_ggml_1d());
    return tensor::Tensor::from_ggml(context, raw, x.shape());
}

} // namespace

// ---------------- Decoder Methods ----------------

void DecoderRVQGroup::configure(int n_q) {
    vq.layers.resize(static_cast<size_t>(std::max(0, n_q)));
}

tensor::Tensor DecoderRVQGroup::forward(
    const std::vector<tensor::Tensor>& indices_per_q
) {
    if (indices_per_q.empty()) {
        throw std::invalid_argument("DecoderRVQGroup::forward requires at least one tensor");
    }
    for (size_t i = 1; i < indices_per_q.size(); ++i) {
        (void)tensor::require_same_context(indices_per_q.front(), indices_per_q[i]);
    }
    tensor::Tensor sum;
    for (size_t i = 0; i < indices_per_q.size(); ++i) {
        const tensor::Tensor e = vq.layers[i].codebook.forward(indices_per_q[i]); // [T, 256]
        sum = sum.defined() ? (sum + e) : e;
    }
    // Transpose [T, 256] -> [256, T] for Conv1d(256 -> 512, k=1)
    const tensor::Tensor sum_t = sum.transpose(0, 1).contiguous();
    return output_proj.forward(sum_t); // [512, T]
}

tensor::Tensor DecoderPreTransformerLayer::forward(
    const tensor::Tensor& x,
    const tensor::Tensor& pos_tensor,
    const tensor::Tensor& mask
) {
    tensor::Tensor h = input_layernorm.forward(x);
    h = self_attn.forward_full(h, pos_tensor, mask);
    h = self_attn_layer_scale.forward(h);
    const tensor::Tensor residual = x + h;

    h = post_attention_layernorm.forward(residual);
    h = mlp.forward(h);
    h = mlp_layer_scale.forward(h);
    return residual + h;
}

void DecoderPreTransformer::configure(const Qwen3TTSTokenizerConfig& cfg) {
    layers.resize(static_cast<size_t>(std::max(0, cfg.dec_num_layers)));
    for (size_t i = 0; i < layers.size(); ++i) {
        DecoderPreTransformerLayer& l = layers[i];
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

tensor::Tensor DecoderPreTransformer::forward(
    const tensor::Tensor& x, // [1024, T]
    const Qwen3TTSTokenizerConfig& cfg
) {
    tensor::Context& context = tensor::require_context(x);
    const int T = static_cast<int>(x.size(1));
    tensor::Tensor h = x.transpose(0, 1).contiguous(); // [T, 1024]
    h = input_proj.forward(h);                         // [T, 512]

    std::vector<int32_t> pos(static_cast<size_t>(T));
    std::iota(pos.begin(), pos.end(), 0);
    const tensor::Tensor pos_t = context.constant<int32_t>(
        "dec.pre_tf.pos", {T}, std::span<const int32_t>(pos));
    const std::vector<float> mask_vec = nn::functional::causal_mask(
        T, cfg.dec_num_heads, cfg.dec_sliding_window);
    const tensor::Tensor mask_t = context.constant<float>(
        "dec.pre_tf.mask", {cfg.dec_num_heads, T, T}, std::span<const float>(mask_vec));

    for (size_t i = 0; i < layers.size(); ++i) {
        h = layers[i].forward(h, pos_t, mask_t);
    }
    h = norm.forward(h);
    h = output_proj.forward(h);                        // [T, 1024]
    return h.transpose(0, 1).contiguous();             // [1024, T]
}

tensor::Tensor DecoderConvNeXtBlock::forward(
    const tensor::Tensor& input
) {
    tensor::Context& context = tensor::require_context(input);
    tensor::Tensor h = dwconv.forward(input);          // [1024, L]
    h = h.transpose(0, 1).contiguous();                // [L, 1024]
    h = norm.forward(h);
    h = pwconv1.forward(h);                            // [L, 4096]
    nn::GELU gelu(false);
    h = gelu.forward(h);
    h = pwconv2.forward(h);                            // [L, 1024]
    ggml_tensor* scaled = ggml_mul(context.native_handle(), h.as_ggml_2d(), gamma.tensor());
    h = tensor::Tensor::from_ggml(context, scaled, h.shape());
    h = h.transpose(0, 1).contiguous();                // [1024, L]
    return input + h;
}

tensor::Tensor DecoderUpsampleStage::forward(
    const tensor::Tensor& input
) {
    const tensor::Tensor h = upconv.forward(input);
    return convnext.forward(h);
}

tensor::Tensor DecoderResidualUnit::forward(
    const tensor::Tensor& input
) {
    tensor::Tensor h = act1.forward(input);
    h = conv1.forward(h);
    h = act2.forward(h);
    h = conv2.forward(h);
    return input + h;
}

tensor::Tensor DecoderBlockInner::forward(
    const tensor::Tensor& input
) {
    tensor::Tensor h = act0.forward(input);
    h = upconv.forward(h);
    h = res1.forward(h);
    h = res2.forward(h);
    return res3.forward(h);
}

tensor::Tensor DecoderAcousticStack::forward(
    const tensor::Tensor& input
) {
    tensor::Context& context = tensor::require_context(input);
    tensor::Tensor h = conv_in.forward(input);
    h = block1.forward(h);
    h = block2.forward(h);
    h = block3.forward(h);
    h = block4.forward(h);
    h = snake_out.forward(h);
    h = conv_out.forward(h);
    ggml_tensor* clamped = ggml_clamp(context.native_handle(), h.as_ggml_1d(), -1.0f, 1.0f);
    return tensor::Tensor::from_ggml(context, clamped, h.shape());
}

void Qwen3TTSDecoder12Hz::configure(const Qwen3TTSTokenizerConfig& cfg) {
    quantizer.rvq_first.configure(1);
    quantizer.rvq_rest.configure(cfg.dec_num_quantizers - 1);
    pre_transformer.configure(cfg);
    upsample.clear();
    upsample.reserve(cfg.dec_upsampling_ratios.size());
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

tensor::Tensor Qwen3TTSDecoder12Hz::forward_chunk(
    const std::vector<tensor::Tensor>& codes_per_q,
    const Qwen3TTSTokenizerConfig& cfg
) {
    if (codes_per_q.empty()) {
        throw std::invalid_argument("Qwen3TTSDecoder12Hz::forward_chunk requires at least one tensor");
    }
    for (size_t i = 1; i < codes_per_q.size(); ++i) {
        (void)tensor::require_same_context(codes_per_q.front(), codes_per_q[i]);
    }
    const std::vector<tensor::Tensor> first_vec = {codes_per_q[0]};
    const std::vector<tensor::Tensor> rest_vec(codes_per_q.begin() + 1, codes_per_q.end());
    const tensor::Tensor q1 = quantizer.rvq_first.forward(first_vec);
    const tensor::Tensor q2 = quantizer.rvq_rest.forward(rest_vec);
    tensor::Tensor hidden = q1 + q2;                                   // [512, T]

    hidden = pre_conv.forward(hidden);                                 // [1024, T]
    hidden = pre_transformer.forward(hidden, cfg);                     // [1024, T]
    for (size_t i = 0; i < upsample.size(); ++i) {
        hidden = upsample[i].forward(hidden);
    }
    return decoder.forward(hidden);                                    // [1, T * 1920]
}

// ---------------- Encoder Methods (Mimi 12Hz) ----------------

tensor::Tensor MimiResnetBlockInner::forward(
    const tensor::Tensor& input
) {
    tensor::Tensor h = elu_tensor(input);
    h = conv1.forward(h);
    h = elu_tensor(h);
    return conv2.forward(h);
}

tensor::Tensor MimiSeanetLayers::forward(
    const tensor::Tensor& input
) {
    tensor::Tensor h = conv_in.forward(input);
    h = down0.forward(elu_tensor(res0.forward(h)));
    h = down1.forward(elu_tensor(res1.forward(h)));
    h = down2.forward(elu_tensor(res2.forward(h)));
    h = down3.forward(elu_tensor(res3.forward(h)));
    return conv_out.forward(elu_tensor(h));
}

tensor::Tensor MimiMLP::forward(const tensor::Tensor& input) {
    tensor::Tensor h = fc1.forward(input);
    nn::GELU gelu(false);
    h = gelu.forward(h);
    return fc2.forward(h);
}

tensor::Tensor MimiTransformerLayer::forward(
    const tensor::Tensor& x,
    const tensor::Tensor& pos_tensor,
    const tensor::Tensor& mask
) {
    tensor::Tensor h = input_layernorm.forward(x);
    h = self_attn.forward_full(h, pos_tensor, mask);
    h = self_attn_layer_scale.forward(h);
    const tensor::Tensor residual = x + h;

    h = post_attention_layernorm.forward(residual);
    h = mlp.forward(h);
    h = mlp_layer_scale.forward(h);
    return residual + h;
}

void MimiTransformer::configure(const Qwen3TTSTokenizerConfig& cfg) {
    layers.resize(static_cast<size_t>(std::max(0, cfg.enc_num_layers)));
    for (size_t i = 0; i < layers.size(); ++i) {
        MimiTransformerLayer& l = layers[i];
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

tensor::Tensor MimiTransformer::forward(
    const tensor::Tensor& x, // [512, T_enc]
    const Qwen3TTSTokenizerConfig& cfg
) {
    tensor::Context& context = tensor::require_context(x);
    const int T = static_cast<int>(x.size(1));
    tensor::Tensor h = x.transpose(0, 1).contiguous(); // [T_enc, 512]

    std::vector<int32_t> pos(static_cast<size_t>(T));
    std::iota(pos.begin(), pos.end(), 0);
    const tensor::Tensor pos_t = context.constant<int32_t>(
        "enc.tf.pos", {T}, std::span<const int32_t>(pos));
    const std::vector<float> mask_vec = nn::functional::causal_mask(
        T, cfg.enc_num_heads, cfg.enc_sliding_window);
    const tensor::Tensor mask_t = context.constant<float>(
        "enc.tf.mask", {cfg.enc_num_heads, T, T}, std::span<const float>(mask_vec));

    for (size_t i = 0; i < layers.size(); ++i) {
        h = layers[i].forward(h, pos_t, mask_t);
    }
    return h.transpose(0, 1).contiguous();             // [512, T_enc]
}

void MimiRVQEncoder::configure(int n_q) {
    input_proj.stride = 1;
    input_proj.padding = 0;
    input_proj.dilation = 1;
    input_proj.groups = 1;
    layers.resize(static_cast<size_t>(std::max(0, n_q)));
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
    for (DecoderUpsampleStage& stage : decoder.upsample) {
        stage.for_each_parameter([](std::string_view, nn::Parameter& param) {
            if (param.sensitivity() == nn::Parameter::Sensitivity::normal) {
                param.set_sensitivity(nn::Parameter::Sensitivity::high);
            }
        });
    }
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

    std::unique_ptr<io::GGUFSource> source;
    try {
        source = std::make_unique<io::GGUFSource>(path);
    } catch (const std::exception& error) {
        std::cerr << "[Qwen3TTS Tokenizer] " << error.what() << "\n";
        return false;
    }

    const gguf_context* meta = source->metadata_context();
    std::string arch;
    if (!io::read_str(meta, "general.architecture", arch) || arch != "qwen3_tts_tokenizer") {
        std::cerr << "[Qwen3TTS Tokenizer] Invalid GGUF architecture: '" << arch << "'\n";
        return false;
    }

    Qwen3TTSTokenizerConfig cfg;
    io::read_u32(meta, "qwen3_tts_tokenizer.input_sample_rate", cfg.input_sample_rate);
    io::read_u32(meta, "qwen3_tts_tokenizer.output_sample_rate", cfg.output_sample_rate);
    io::read_u32(meta, "qwen3_tts_tokenizer.decode_upsample_rate", cfg.decode_upsample_rate);
    io::read_u32(meta, "qwen3_tts_tokenizer.encode_downsample_rate", cfg.encode_downsample_rate);

    io::read_u32(meta, "qwen3_tts_tokenizer.decoder.num_quantizers", cfg.dec_num_quantizers);
    io::read_u32(meta, "qwen3_tts_tokenizer.decoder.num_hidden_layers", cfg.dec_num_layers);
    io::read_u32(meta, "qwen3_tts_tokenizer.decoder.num_attention_heads", cfg.dec_num_heads);
    io::read_u32(meta, "qwen3_tts_tokenizer.decoder.num_key_value_heads", cfg.dec_num_kv_heads);
    io::read_u32(meta, "qwen3_tts_tokenizer.decoder.head_dim", cfg.dec_head_dim);
    io::read_u32(meta, "qwen3_tts_tokenizer.decoder.sliding_window", cfg.dec_sliding_window);
    io::read_f32(meta, "qwen3_tts_tokenizer.decoder.rms_norm_eps", cfg.dec_rms_norm_eps);
    io::read_f32(meta, "qwen3_tts_tokenizer.decoder.rope_theta", cfg.dec_rope_theta);

    io::read_u32(meta, "qwen3_tts_tokenizer.encoder.valid_num_quantizers", cfg.enc_valid_quantizers);
    io::read_u32(meta, "qwen3_tts_tokenizer.encoder.num_hidden_layers", cfg.enc_num_layers);
    io::read_u32(meta, "qwen3_tts_tokenizer.encoder.num_attention_heads", cfg.enc_num_heads);
    io::read_u32(meta, "qwen3_tts_tokenizer.encoder.num_key_value_heads", cfg.enc_num_kv_heads);
    io::read_u32(meta, "qwen3_tts_tokenizer.encoder.head_dim", cfg.enc_head_dim);
    io::read_u32(meta, "qwen3_tts_tokenizer.encoder.sliding_window", cfg.enc_sliding_window);
    io::read_f32(meta, "qwen3_tts_tokenizer.encoder.norm_eps", cfg.enc_norm_eps);
    io::read_f32(meta, "qwen3_tts_tokenizer.encoder.rope_theta", cfg.enc_rope_theta);

    configure(cfg);

    const io::LoadResult loaded = io::load_into(
        *this, *source, [&](std::string_view p) {
            return (enc_b != target_backend && p.rfind("encoder.", 0) == 0) ? enc_b : target_backend;
        });
    if (!loaded) {
        std::cerr << "[Qwen3TTS Tokenizer] Load failed: " << loaded.error << "\n";
        return false;
    }
    this->set_backend(target_backend);
    encoder.set_backend(enc_b);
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
    runtime::Workspace* workspace,
    int chunk_size,
    int left_context_size
) {
    ggml_backend_t b = selected_backend ? selected_backend : backend();
    if (!b || !codes || n_frames <= 0) return {};

    const int G = config.dec_num_quantizers;
    runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(b);
    policy.activation_type = GGML_TYPE_F32;

    std::vector<float> all_wav;
    all_wav.reserve(static_cast<size_t>(n_frames) * config.decode_upsample_rate);

    int start_index = 0;
    while (start_index < n_frames) {
        const int end_index = std::min(start_index + chunk_size, n_frames);
        const int context_size = (start_index - left_context_size > 0) ? left_context_size : start_index;
        const int chunk_start = start_index - context_size;
        const int chunk_frames = end_index - chunk_start;

        tensor::Context ctx(b, policy);
        std::vector<tensor::Tensor> q_tensors(static_cast<size_t>(G));
        std::vector<int32_t> col(static_cast<size_t>(chunk_frames));
        for (int g = 0; g < G; ++g) {
            for (int t = 0; t < chunk_frames; ++t) {
                col[static_cast<size_t>(t)] = std::max<int32_t>(0, codes[(chunk_start + t) * G + g]);
            }
            q_tensors[static_cast<size_t>(g)] = ctx.constant<int32_t>(
                "dec.q" + std::to_string(g), {chunk_frames}, std::span<const int32_t>(col));
        }

        const tensor::Tensor wav_tensor = decoder.forward_chunk(q_tensors, config);
        runtime::Executor executor(b, workspace, policy);
        runtime::Graph graph = executor.build(ctx, wav_tensor);
        graph.run();

        const std::vector<float> chunk_wav = graph.read_output<float>(wav_tensor);
        const int64_t total_samples = static_cast<int64_t>(chunk_wav.size());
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
    runtime::Workspace* workspace
) {
    out_frames = 0;
    ggml_backend_t b = selected_backend ? selected_backend : (encoder_backend_ ? encoder_backend_ : backend());
    if (!b || !audio_24k || sample_count == 0) return {};
    if (!encoder_cache_.ready) prepare_encoder_codebook_cache();

    runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(b);
    policy.activation_type = GGML_TYPE_F32;
    tensor::Context ctx(b, policy);
    tensor::Context::BackendGuard guard = ctx.use_backend(b);

    const tensor::Tensor wav_t = ctx.constant<float>(
        "enc.audio", {1, static_cast<int64_t>(sample_count)},
        std::span<const float>(audio_24k, sample_count));
    tensor::Tensor h = encoder.encoder.forward(wav_t);                // [512, T_enc]
    h = encoder.encoder_transformer.forward(h, config);               // [512, T_enc]
    h = encoder.downsample.forward(h);                                // [512, T_frames]

    const tensor::Tensor sem_in = encoder.quantizer.semantic.input_proj.forward(h); // [256, T_frames]
    const tensor::Tensor aco_in = encoder.quantizer.acoustic.input_proj.forward(h); // [256, T_frames]
    const tensor::Tensor sem_t = sem_in.transpose(0, 1).contiguous(); // [T_frames, 256]
    const tensor::Tensor aco_t = aco_in.transpose(0, 1).contiguous(); // [T_frames, 256]

    runtime::Executor executor(b, workspace, policy);
    runtime::Graph graph = executor.build(ctx, {sem_t, aco_t});
    graph.run();

    const int T = static_cast<int>(sem_t.size(0));
    const int D = encoder_cache_.dim;
    std::vector<float> sem_host = graph.read_output<float>(sem_t);
    std::vector<float> aco_host = graph.read_output<float>(aco_t);

    std::vector<int32_t> sem_codes;
    std::vector<int32_t> aco_codes;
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
