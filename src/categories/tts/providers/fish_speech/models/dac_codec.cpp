#include "providers/fish_speech/models/dac_codec.h"

#include "gguf.h"
#include "io/gguf.h"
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

namespace fish_speech {
namespace {

bool read_dac_u32(const gguf_context* ctx, const char* key, int& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return false;
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_UINT32) { out = static_cast<int>(gguf_get_val_u32(ctx, idx)); return true; }
    if (t == GGUF_TYPE_INT32) { out = gguf_get_val_i32(ctx, idx); return true; }
    return false;
}

bool read_dac_i32_array(const gguf_context* ctx, const char* key, std::vector<int>& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_ARRAY) return false;
    const size_t n = gguf_get_arr_n(ctx, idx);
    const gguf_type at = gguf_get_arr_type(ctx, idx);
    const void* data = gguf_get_arr_data(ctx, idx);
    out.resize(n);
    if (at == GGUF_TYPE_INT32) {
        const int32_t* p = static_cast<const int32_t*>(data);
        for (size_t i = 0; i < n; ++i) out[i] = p[i];
        return true;
    }
    if (at == GGUF_TYPE_UINT32) {
        const uint32_t* p = static_cast<const uint32_t*>(data);
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<int>(p[i]);
        return true;
    }
    return false;
}

void tensor_to_f32_vec(const ggml_tensor* t, std::vector<float>& out) {
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    out.resize(n);
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), raw.data(), raw.size());
    } else if (const ggml_type_traits* traits = ggml_get_type_traits(t->type); traits && traits->to_float) {
        traits->to_float(raw.data(), out.data(), static_cast<int64_t>(n));
    }
}

} // namespace

struct DACCodec::HostVQCache {
    int codebook_size = 1024;
    int codebook_dim = 8;
    int input_dim = 1024;
    std::vector<float> in_w;        // [codebook_dim * input_dim]
    std::vector<float> in_b;        // [codebook_dim]
    std::vector<float> out_w;       // [input_dim * codebook_dim]
    std::vector<float> out_b;       // [input_dim]
    std::vector<float> codebook;    // [codebook_size * codebook_dim]
    std::vector<float> cb_norm;     // L2-normalized codebook [codebook_size * codebook_dim]

    void init_norms() {
        cb_norm.resize(codebook.size());
        for (int i = 0; i < codebook_size; ++i) {
            const float* src = codebook.data() + static_cast<size_t>(i) * codebook_dim;
            float* dst = cb_norm.data() + static_cast<size_t>(i) * codebook_dim;
            double ss = 0.0;
            for (int d = 0; d < codebook_dim; ++d) ss += static_cast<double>(src[d]) * src[d];
            const float inv = 1.0f / static_cast<float>(std::max(1e-12, std::sqrt(ss)));
            for (int d = 0; d < codebook_dim; ++d) dst[d] = src[d] * inv;
        }
    }

    void encode_residual_step(int T, float* residual, int32_t* out_codes) const {
        std::vector<float> z_e(static_cast<size_t>(codebook_dim), 0.0f);
        std::vector<float> z_norm(static_cast<size_t>(codebook_dim), 0.0f);
        for (int t = 0; t < T; ++t) {
            const float* x = residual + static_cast<size_t>(t) * input_dim;
            double ss = 0.0;
            for (int c = 0; c < codebook_dim; ++c) {
                const float* wrow = in_w.data() + static_cast<size_t>(c) * input_dim;
                double acc = in_b.empty() ? 0.0 : in_b[static_cast<size_t>(c)];
                for (int d = 0; d < input_dim; ++d) {
                    acc += static_cast<double>(wrow[d]) * x[d];
                }
                const float v = static_cast<float>(acc);
                z_e[static_cast<size_t>(c)] = v;
                ss += static_cast<double>(v) * v;
            }
            const float inv = 1.0f / static_cast<float>(std::max(1e-12, std::sqrt(ss)));
            for (int c = 0; c < codebook_dim; ++c) {
                z_norm[static_cast<size_t>(c)] = z_e[static_cast<size_t>(c)] * inv;
            }

            int best_idx = 0;
            float best_dot = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < codebook_size; ++k) {
                const float* cbn = cb_norm.data() + static_cast<size_t>(k) * codebook_dim;
                float dot = 0.0f;
                for (int c = 0; c < codebook_dim; ++c) {
                    dot += z_norm[static_cast<size_t>(c)] * cbn[static_cast<size_t>(c)];
                }
                if (dot > best_dot) {
                    best_dot = dot;
                    best_idx = k;
                }
            }
            out_codes[t] = best_idx;

            const float* cb_vec = codebook.data() + static_cast<size_t>(best_idx) * codebook_dim;
            float* res_row = residual + static_cast<size_t>(t) * input_dim;
            for (int d = 0; d < input_dim; ++d) {
                const float* wrow = out_w.data() + static_cast<size_t>(d) * codebook_dim;
                double zq = out_b.empty() ? 0.0 : out_b[static_cast<size_t>(d)];
                for (int c = 0; c < codebook_dim; ++c) {
                    zq += static_cast<double>(wrow[c]) * cb_vec[c];
                }
                res_row[d] -= static_cast<float>(zq);
            }
        }
    }

    void decode_add(int32_t code, float* dst_row) const {
        const int idx = std::clamp(static_cast<int>(code), 0, codebook_size - 1);
        const float* cb_vec = codebook.data() + static_cast<size_t>(idx) * codebook_dim;
        for (int d = 0; d < input_dim; ++d) {
            const float* wrow = out_w.data() + static_cast<size_t>(d) * codebook_dim;
            double zq = out_b.empty() ? 0.0 : out_b[static_cast<size_t>(d)];
            for (int c = 0; c < codebook_dim; ++c) {
                zq += static_cast<double>(wrow[c]) * cb_vec[c];
            }
            dst_row[d] += static_cast<float>(zq);
        }
    }
};

void DACResidualUnit::configure(int dilation) {
    conv1 = nn::CausalConv1d(7, 1, dilation, 1);
    conv2 = nn::CausalConv1d(1, 1, 1, 1);
}

tensor::Tensor DACResidualUnit::forward(
    tensor::Context& context, const tensor::Tensor& input) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor y = act1.forward(context, input);
    y = conv1.forward(context, y);
    y = act2.forward(context, y);
    y = conv2.forward(context, y);
    return input + y;
}

void DACWindowTransformer::configure(
    int n_layer, int model_dim, int heads, int hdim, int win_size, float rope_base, float eps) {
    dim = model_dim;
    n_head = heads;
    head_dim = hdim;
    window_size = win_size;

    layers.clear();
    layers.resize(static_cast<size_t>(n_layer));
    for (FishTransformerBlock& blk : layers) {
        blk.configure(heads, heads, hdim, rope_base, eps, false, true);
    }
    norm.eps = eps;
}

tensor::Tensor DACWindowTransformer::forward(
    tensor::Context& context, const tensor::Tensor& input_cl) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    const int L = static_cast<int>(input_cl.size(1));

    // [C, L] -> [L, C]
    tensor::Tensor x = input_cl.transpose(0, 1).contiguous();

    std::vector<int32_t> pos_vals(static_cast<size_t>(L));
    std::iota(pos_vals.begin(), pos_vals.end(), 0);
    tensor::Tensor pos_t = context.constant<int32_t>(
        "dac.tr.pos." + std::to_string(L) + "." + std::to_string(window_size),
        {L}, pos_vals);

    const std::vector<float> mask_vec = nn::F::causal_mask(L, n_head, window_size);
    tensor::Tensor mask_t = context.constant<float>(
        "dac.tr.mask." + std::to_string(L) + "." + std::to_string(window_size),
        {n_head, L, L}, mask_vec);

    for (size_t i = 0; i < layers.size(); ++i) {
        x = layers[i].forward_full(context, x, pos_t, mask_t, nullptr, static_cast<int>(i));
    }
    x = norm.forward(context, x);
    // [L, C] -> [C, L]
    return x.transpose(0, 1).contiguous();
}

void DACEncoderBlock::configure(int stride, int in_dim, int n_t_layer) {
    res1.configure(1);
    res2.configure(3);
    res3.configure(9);
    downconv = nn::CausalConv1d(2 * stride, stride, 1, 1);
    if (n_t_layer > 0) {
        tr.emplace();
        const int out_dim = in_dim * 2;
        tr->configure(n_t_layer, out_dim, std::max(1, out_dim / 64), 64, 512, 10000.0f, 1e-5f);
    } else {
        tr.reset();
    }
}

tensor::Tensor DACEncoderBlock::forward(
    tensor::Context& context, const tensor::Tensor& input) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor h = res1.forward(context, input);
    h = res2.forward(context, h);
    h = res3.forward(context, h);
    h = act.forward(context, h);
    h = downconv.forward(context, h);
    if (tr.has_value()) {
        h = tr->forward(context, h);
    }
    return h;
}

void DACConvNeXtBlock::configure(int dim) {
    dwconv = nn::CausalConv1d(7, 1, 1, dim);
    norm.eps = 1e-6f;
}

tensor::Tensor DACConvNeXtBlock::forward(
    tensor::Context& context, const tensor::Tensor& input_cl) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor h = dwconv.forward(context, input_cl).transpose(0, 1).contiguous(); // [L, C]
    h = norm.forward(context, h);
    h = pwconv2.forward(context, pwconv1.forward(context, h).gelu());
    if (gamma.is_bound()) {
        tensor::Tensor g = tensor::Tensor::from_ggml(context, gamma.tensor(), {h.size(1)});
        h = h * g;
    }
    return input_cl + h.transpose(0, 1).contiguous(); // [C, L]
}

void DACDownsampleStage::configure(int dim, int factor) {
    conv = nn::CausalConv1d(factor, factor, 1, 1);
    block.configure(dim);
}

tensor::Tensor DACDownsampleStage::forward(
    tensor::Context& context, const tensor::Tensor& input_cl) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor h = conv.forward(context, input_cl);
    return block.forward(context, h);
}

void DACUpsampleStage::configure(int dim, int factor) {
    conv = nn::CausalConvTranspose1d(factor, factor, 1);
    block.configure(dim);
}

tensor::Tensor DACUpsampleStage::forward(
    tensor::Context& context, const tensor::Tensor& input_cl) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor h = conv.forward(context, input_cl);
    return block.forward(context, h);
}

void DACResidualVQ::configure(int count) {
    quantizers.clear();
    quantizers.resize(static_cast<size_t>(count));
    for (DACVectorQuantizer& q : quantizers) {
        q.in_proj.stride = 1;
        q.in_proj.padding = 0;
        q.in_proj.dilation = 1;
        q.in_proj.groups = 1;
        q.out_proj.stride = 1;
        q.out_proj.padding = 0;
        q.out_proj.dilation = 1;
        q.out_proj.groups = 1;
    }
}

void DACDownsampleRVQ::configure(const DACConfig& cfg) {
    semantic_quantizer.configure(1);
    quantizer.configure(cfg.n_codebooks);

    downsample.clear();
    downsample.resize(cfg.downsample_factor.size());
    for (size_t i = 0; i < cfg.downsample_factor.size(); ++i) {
        downsample[i].configure(cfg.quantizer_dim, cfg.downsample_factor[i]);
    }

    upsample.clear();
    upsample.resize(cfg.downsample_factor.size());
    for (size_t i = 0; i < cfg.downsample_factor.size(); ++i) {
        const int factor = cfg.downsample_factor[cfg.downsample_factor.size() - 1 - i];
        upsample[i].configure(cfg.quantizer_dim, factor);
    }

    pre_module.configure(8, cfg.quantizer_dim, 16, 64, 128, 10000.0f, 1e-5f);
    post_module.configure(8, cfg.quantizer_dim, 16, 64, 128, 10000.0f, 1e-5f);
}

void DACDecoderBlock::configure(int stride) {
    upconv = nn::CausalConvTranspose1d(2 * stride, stride, 1);
    res1.configure(1);
    res2.configure(3);
    res3.configure(9);
}

tensor::Tensor DACDecoderBlock::forward(
    tensor::Context& context, const tensor::Tensor& input) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor h = act.forward(context, input);
    h = upconv.forward(context, h);
    h = res1.forward(context, h);
    h = res2.forward(context, h);
    return res3.forward(context, h);
}

void DACEncoder::configure(const DACConfig& cfg) {
    conv_in = nn::CausalConv1d(7, 1, 1, 1);
    conv_in.conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    blocks.clear();
    blocks.resize(cfg.encoder_rates.size());
    int cur_dim = cfg.encoder_dim;
    for (size_t i = 0; i < cfg.encoder_rates.size(); ++i) {
        const int nt = (i < cfg.encoder_transformer_layers.size())
            ? cfg.encoder_transformer_layers[i]
            : 0;
        blocks[i].configure(cfg.encoder_rates[i], cur_dim, nt);
        cur_dim *= 2;
    }
    conv_out = nn::CausalConv1d(3, 1, 1, 1);
    conv_out.conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

tensor::Tensor DACEncoder::forward(
    tensor::Context& context, const tensor::Tensor& audio_cl) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor h = conv_in.forward(context, audio_cl);
    for (DACEncoderBlock& block : blocks) {
        h = block.forward(context, h);
    }
    h = act_out.forward(context, h);
    return conv_out.forward(context, h);
}

void DACDecoder::configure(const DACConfig& cfg) {
    conv_in = nn::CausalConv1d(7, 1, 1, 1);
    conv_in.conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    blocks.clear();
    blocks.resize(cfg.decoder_rates.size());
    for (size_t i = 0; i < cfg.decoder_rates.size(); ++i) {
        blocks[i].configure(cfg.decoder_rates[i]);
    }
    conv_out = nn::CausalConv1d(7, 1, 1, 1);
    conv_out.conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

tensor::Tensor DACDecoder::forward(
    tensor::Context& context, const tensor::Tensor& latents_cl) {
    tensor::Context::BackendGuard guard = enter_backend(context);
    tensor::Tensor h = conv_in.forward(context, latents_cl);
    for (DACDecoderBlock& block : blocks) {
        h = block.forward(context, h);
    }
    h = act_out.forward(context, h);
    h = conv_out.forward(context, h);
    return h.tanh();
}

DACCodec::DACCodec() {
    configure(config);
}

DACCodec::DACCodec(const DACConfig& cfg) {
    configure(cfg);
}

DACCodec::~DACCodec() = default;

void DACCodec::configure(const DACConfig& cfg) {
    config = cfg;
    config.hop_length = 1;
    for (int r : config.encoder_rates) config.hop_length *= r;
    int ds = 1;
    for (int f : config.downsample_factor) ds *= f;
    config.frame_length = config.hop_length * ds;

    encoder.configure(config);
    quantizer.configure(config);
    decoder.configure(config);

    auto mark_low_if_normal = [](auto& mod) {
        mod.for_each_parameter([](std::string_view, nn::Parameter& param) {
            if (param.sensitivity() == nn::Parameter::Sensitivity::normal) {
                param.set_sensitivity(nn::Parameter::Sensitivity::low);
            }
        });
    };
    mark_low_if_normal(encoder);
    mark_low_if_normal(quantizer.pre_module);
    for (DACDownsampleStage& ds_stage : quantizer.downsample) {
        mark_low_if_normal(ds_stage);
    }

    for (DACUpsampleStage& us_stage : quantizer.upsample) {
        us_stage.for_each_parameter([](std::string_view, nn::Parameter& param) {
            if (param.sensitivity() == nn::Parameter::Sensitivity::normal) {
                param.set_sensitivity(nn::Parameter::Sensitivity::high);
            }
        });
    }
    quantizer.post_module.for_each_parameter([](std::string_view path, nn::Parameter& param) {
        if (param.sensitivity() == nn::Parameter::Sensitivity::normal &&
            (path.find(".wo.weight") != std::string_view::npos ||
             path.find(".w2.weight") != std::string_view::npos)) {
            param.set_sensitivity(nn::Parameter::Sensitivity::high);
        }
    });
}

bool DACCodec::build_vq_caches() {
    vq_caches_.clear();
    auto append_q = [&](DACVectorQuantizer& vq, int expected_vocab) -> bool {
        HostVQCache c;
        c.codebook_dim = config.codebook_dim;
        c.input_dim = config.quantizer_dim;
        c.codebook_size = expected_vocab;
        tensor_to_f32_vec(vq.in_proj.weight.tensor(), c.in_w);
        if (vq.in_proj.bias.is_bound()) tensor_to_f32_vec(vq.in_proj.bias.tensor(), c.in_b);
        tensor_to_f32_vec(vq.out_proj.weight.tensor(), c.out_w);
        if (vq.out_proj.bias.is_bound()) tensor_to_f32_vec(vq.out_proj.bias.tensor(), c.out_b);
        tensor_to_f32_vec(vq.codebook.weight.tensor(), c.codebook);
        if (static_cast<int>(c.codebook.size()) != expected_vocab * c.codebook_dim) {
            return false;
        }
        c.init_norms();
        vq_caches_.push_back(std::move(c));
        return true;
    };

    if (!append_q(quantizer.semantic_quantizer.quantizers[0], config.semantic_codebook_size)) {
        return false;
    }
    for (size_t i = 0; i < quantizer.quantizer.quantizers.size(); ++i) {
        if (!append_q(quantizer.quantizer.quantizers[i], config.codebook_size)) {
            return false;
        }
    }
    return true;
}

bool DACCodec::load(
    const std::string& path,
    ggml_backend_t target_backend,
    ggml_backend_t encoder_backend) {
    if (!target_backend) return false;
    ggml_backend_t enc_b = encoder_backend ? encoder_backend : target_backend;
    encoder_backend_ = enc_b;
    try {
        io::GGUFSource source(path);
        const gguf_context* gctx = source.metadata_context();
        if (gctx) {
            DACConfig cfg = config;
            read_dac_u32(gctx, "fish.dac.sample_rate", cfg.sample_rate);
            read_dac_u32(gctx, "fish.dac.encoder_dim", cfg.encoder_dim);
            read_dac_i32_array(gctx, "fish.dac.encoder_rates", cfg.encoder_rates);
            read_dac_u32(gctx, "fish.dac.latent_dim", cfg.latent_dim);
            read_dac_u32(gctx, "fish.dac.decoder_dim", cfg.decoder_dim);
            read_dac_i32_array(gctx, "fish.dac.decoder_rates", cfg.decoder_rates);
            read_dac_i32_array(gctx, "fish.dac.encoder_transformer_layers", cfg.encoder_transformer_layers);
            read_dac_i32_array(gctx, "fish.dac.decoder_transformer_layers", cfg.decoder_transformer_layers);
            read_dac_u32(gctx, "fish.dac.quantizer_dim", cfg.quantizer_dim);
            read_dac_u32(gctx, "fish.dac.n_codebooks", cfg.n_codebooks);
            read_dac_u32(gctx, "fish.dac.codebook_size", cfg.codebook_size);
            read_dac_u32(gctx, "fish.dac.semantic_codebook_size", cfg.semantic_codebook_size);
            read_dac_u32(gctx, "fish.dac.codebook_dim", cfg.codebook_dim);
            read_dac_i32_array(gctx, "fish.dac.downsample_factor", cfg.downsample_factor);
            configure(cfg);
        }

        io::LoadResult loaded = io::load_into(
            *this, source, [&](std::string_view p) {
                const bool is_enc = p.rfind("encoder.", 0) == 0 ||
                                    p.rfind("quantizer.pre_module.", 0) == 0 ||
                                    p.rfind("quantizer.downsample.", 0) == 0;
                return (enc_b != target_backend && is_enc) ? enc_b : target_backend;
            });
        if (!loaded) {
            std::cerr << "[FishSpeech DAC] failed to load weights: " << loaded.error << std::endl;
            return false;
        }
        this->to(target_backend);
        if (enc_b != target_backend) {
            encoder.to(enc_b);
            quantizer.pre_module.to(enc_b);
            for (DACDownsampleStage& ds_stage : quantizer.downsample) {
                ds_stage.to(enc_b);
            }
        }
        if (!build_vq_caches()) {
            std::cerr << "[FishSpeech DAC] failed to extract VQ caches" << std::endl;
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[FishSpeech DAC] load exception: " << e.what() << std::endl;
        return false;
    }
}

std::vector<int32_t> DACCodec::encode(
    const float* audio_44k,
    size_t sample_count,
    int& out_frames,
    ggml_backend_t selected_backend,
    runtime::Workspace* workspace) {
    out_frames = 0;
    ggml_backend_t b = selected_backend ? selected_backend : (encoder_backend_ ? encoder_backend_ : backend());
    if (!b || !audio_44k || sample_count == 0 || vq_caches_.empty()) return {};

    try {
        const size_t align = static_cast<size_t>(std::max(1, config.frame_length));
        const size_t rem = sample_count % align;
        const size_t padded_samples = rem == 0 ? sample_count : (sample_count + (align - rem));
        std::vector<float> padded(padded_samples, 0.0f);
        std::memcpy(padded.data(), audio_44k, sample_count * sizeof(float));

        runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(b);
        policy.activation_type = GGML_TYPE_F32;
        tensor::Context ctx(b, policy);

        tensor::Tensor wav_t = ctx.constant<float>(
            "dac.enc.audio", {1, static_cast<int64_t>(padded_samples)}, padded);
        tensor::Tensor z = encoder.forward(ctx, wav_t);
        for (DACDownsampleStage& stage : quantizer.downsample) {
            z = stage.forward(ctx, z);
        }
        z = quantizer.pre_module.forward(ctx, z);         // [D, T_codes]
        tensor::Tensor z_feat = z.transpose(0, 1).contiguous(); // [T_codes, D]

        runtime::Executor executor(b, workspace, policy);
        runtime::Graph graph = executor.build(ctx, z_feat);
        graph.run();

        const int T = static_cast<int>(z_feat.size(0));
        std::vector<float> residual = graph.read_output<float>(z_feat);

        const int C = static_cast<int>(vq_caches_.size());
        std::vector<int32_t> frame_codes(static_cast<size_t>(T) * C, 0);
        std::vector<int32_t> step_codes(static_cast<size_t>(T), 0);
        for (int cb = 0; cb < C; ++cb) {
            vq_caches_[static_cast<size_t>(cb)].encode_residual_step(T, residual.data(), step_codes.data());
            for (int t = 0; t < T; ++t) {
                frame_codes[static_cast<size_t>(t) * C + cb] = step_codes[static_cast<size_t>(t)];
            }
        }
        out_frames = T;
        return frame_codes;
    } catch (const std::exception& e) {
        std::cerr << "[FishSpeech DAC] encode exception: " << e.what() << std::endl;
        return {};
    }
}

std::vector<float> DACCodec::decode(
    const int32_t* frame_major_codes,
    int n_frames,
    ggml_backend_t selected_backend,
    runtime::Workspace* workspace,
    int chunk_frames,
    int left_context_frames) {
    ggml_backend_t b = selected_backend ? selected_backend : backend();
    if (!b || !frame_major_codes || n_frames <= 0 || vq_caches_.empty()) return {};

    try {
        const int C = static_cast<int>(vq_caches_.size());
        const int D = config.quantizer_dim;
        const int flen = config.frame_length;

        std::vector<float> z_q(static_cast<size_t>(n_frames) * D, 0.0f);
        for (int t = 0; t < n_frames; ++t) {
            const int32_t* fcodes = frame_major_codes + static_cast<size_t>(t) * C;
            float* dst = z_q.data() + static_cast<size_t>(t) * D;
            for (int cb = 0; cb < C; ++cb) {
                vq_caches_[static_cast<size_t>(cb)].decode_add(fcodes[cb], dst);
            }
        }

        const int step = std::max(1, chunk_frames);
        const int lctx = std::max(0, left_context_frames);

        runtime::ComputePolicy policy = runtime::ComputePolicy::for_backend(b);
        policy.activation_type = GGML_TYPE_F32;

        std::vector<float> out_wav;
        out_wav.reserve(static_cast<size_t>(n_frames) * flen);

        int start = 0;
        while (start < n_frames) {
            const int end = std::min(start + step, n_frames);
            const int ctx_frames = std::min(start, lctx);
            const int chunk_start = start - ctx_frames;
            const int total_frames = end - chunk_start;

            tensor::Context ctx(b, policy);
            const size_t offset_elems = static_cast<size_t>(chunk_start) * D;
            const size_t slice_elems = static_cast<size_t>(total_frames) * D;
            std::vector<float> z_slice(
                z_q.begin() + static_cast<std::ptrdiff_t>(offset_elems),
                z_q.begin() + static_cast<std::ptrdiff_t>(offset_elems + slice_elems));
            tensor::Tensor z_in = ctx.constant<float>("dac.dec.z", {total_frames, D}, z_slice);
            tensor::Tensor h = z_in.transpose(0, 1).contiguous(); // [D, total_frames]
            h = quantizer.post_module.forward(ctx, h);
            for (DACUpsampleStage& stage : quantizer.upsample) {
                h = stage.forward(ctx, h);
            }
            tensor::Tensor wav_t = decoder.forward(ctx, h);

            runtime::Executor executor(b, workspace, policy);
            runtime::Graph graph = executor.build(ctx, wav_t);
            graph.run();

            const int64_t total_samples = wav_t.numel();
            std::vector<float> chunk_wav = graph.read_output<float>(wav_t);

            const int64_t trim_left = static_cast<int64_t>(ctx_frames) * flen;
            const int64_t keep_samples = static_cast<int64_t>(end - start) * flen;
            if (trim_left < total_samples) {
                const int64_t avail = total_samples - trim_left;
                const int64_t n_copy = std::min(avail, keep_samples);
                out_wav.insert(
                    out_wav.end(),
                    chunk_wav.begin() + static_cast<std::ptrdiff_t>(trim_left),
                    chunk_wav.begin() + static_cast<std::ptrdiff_t>(trim_left + n_copy));
            }
            start = end;
        }
        return out_wav;
    } catch (const std::exception& e) {
        std::cerr << "[FishSpeech DAC] decode exception: " << e.what() << std::endl;
        return {};
    }
}

} // namespace fish_speech
