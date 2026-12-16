#include "providers/fish_speech/models/dac_codec.h"

#include "gguf.h"
#include "nn/io/gguf.h"
#include "nn/io/load.h"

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
        const auto* p = static_cast<const int32_t*>(data);
        for (size_t i = 0; i < n; ++i) out[i] = p[i];
        return true;
    }
    if (at == GGUF_TYPE_UINT32) {
        const auto* p = static_cast<const uint32_t*>(data);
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
    } else if (const auto* traits = ggml_get_type_traits(t->type); traits && traits->to_float) {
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

    // Encode a [T, input_dim] F32 matrix; returns frame codes [T], adds decoded z_q into z_q_accum ([T, input_dim]),
    // and subtracts z_q from residual ([T, input_dim]).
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

    // Add out_proj(codebook[code]) for a given frame & code into dst_row [input_dim]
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
    clear_submodules();
    act1 = &submodule<nn::SnakeBeta>("act1");
    conv1 = &submodule<nn::CausalConv1d>("conv1", 7, 1, dilation, 1);
    act2 = &submodule<nn::SnakeBeta>("act2");
    conv2 = &submodule<nn::CausalConv1d>("conv2", 1, 1, 1, 1);
}

ggml_tensor* DACResidualUnit::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    (void)selected_backend;
    ggml_tensor* y = act1->forward(context, input);
    y = conv1->forward(context, y);
    y = act2->forward(context, y);
    y = conv2->forward(context, y);
    return ggml_add(context.native_handle(), input, y);
}

void DACWindowTransformer::configure(
    int n_layer, int model_dim, int heads, int hdim, int win_size, float rope_base, float eps
) {
    dim = model_dim;
    n_head = heads;
    head_dim = hdim;
    window_size = win_size;

    clear_submodules();
    layers = &submodule<nn::ModuleList<FishTransformerBlock>>("layers");
    layers->clear();
    for (int i = 0; i < n_layer; ++i) {
        auto& blk = layers->emplace_back();
        blk.configure(heads, heads, hdim, rope_base, eps, false, true);
    }
    norm = &submodule<nn::RMSNorm>("norm", eps);
}

ggml_tensor* DACWindowTransformer::forward(
    nn::Context& context, ggml_tensor* input_lcn, ggml_backend_t selected_backend
) {
    ggml_backend_t target = selected_backend ? selected_backend : backend;
    ggml_context* ctx = context.native_handle();
    const int L = static_cast<int>(input_lcn->ne[0]);
    const int C = static_cast<int>(input_lcn->ne[1]);

    // [L, C] -> [C, L]
    ggml_tensor* x = ggml_cont(ctx, ggml_transpose(ctx, input_lcn));

    std::vector<int32_t> pos_vals(static_cast<size_t>(L));
    std::iota(pos_vals.begin(), pos_vals.end(), 0);
    ggml_tensor* pos_t = context.constant<int32_t>(
        "dac.tr.pos." + std::to_string(L) + "." + std::to_string(window_size),
        {L}, nn::data::copy(pos_vals.data(), pos_vals.size()));

    const auto mask_vec = nn::functional::causal_mask(L, n_head, window_size);
    ggml_tensor* mask_t = context.constant<float>(
        "dac.tr.mask." + std::to_string(L) + "." + std::to_string(window_size),
        {L, L, n_head}, nn::data::copy(mask_vec.data(), mask_vec.size()));

    for (size_t i = 0; i < layers->size(); ++i) {
        x = (*layers)[i].forward_full(context, x, pos_t, mask_t, nullptr, static_cast<int>(i), target);
    }
    x = norm->forward(context, x);
    (void)C;
    // [C, L] -> [L, C]
    return ggml_cont(ctx, ggml_transpose(ctx, x));
}

void DACEncoderBlock::configure(int stride, int in_dim, int n_t_layer) {
    clear_submodules();
    res1 = &submodule<DACResidualUnit>("res1");
    res2 = &submodule<DACResidualUnit>("res2");
    res3 = &submodule<DACResidualUnit>("res3");
    res1->configure(1);
    res2->configure(3);
    res3->configure(9);
    act = &submodule<nn::SnakeBeta>("act");
    downconv = &submodule<nn::CausalConv1d>("downconv", 2 * stride, stride, 1, 1);
    if (n_t_layer > 0) {
        transformer = &submodule<DACWindowTransformer>("tr");
        const int out_dim = in_dim * 2;
        transformer->configure(n_t_layer, out_dim, std::max(1, out_dim / 64), 64, 512, 10000.0f, 1e-5f);
    } else {
        transformer = nullptr;
    }
}

ggml_tensor* DACEncoderBlock::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_backend_t target = selected_backend ? selected_backend : backend;
    ggml_tensor* h = res1->forward(context, input, target);
    h = res2->forward(context, h, target);
    h = res3->forward(context, h, target);
    h = act->forward(context, h);
    h = downconv->forward(context, h);
    if (transformer) {
        h = transformer->forward(context, h, target);
    }
    return h;
}

void DACConvNeXtBlock::configure(int dim) {
    clear_submodules();
    dwconv = &submodule<nn::CausalConv1d>("dwconv", 7, 1, 1, dim);
    norm = &submodule<nn::LayerNorm>("norm");
    norm->eps = 1e-6f;
    pwconv1 = &submodule<nn::Linear>("pwconv1");
    pwconv2 = &submodule<nn::Linear>("pwconv2");
    gamma = &parameter("gamma", nn::Parameter::optional(std::nullopt, nn::Parameter::Usage::norm_affine));
}

ggml_tensor* DACConvNeXtBlock::forward(
    nn::Context& context, ggml_tensor* input_lcn, ggml_backend_t selected_backend
) {
    (void)selected_backend;
    ggml_context* ctx = context.native_handle();
    ggml_tensor* h = dwconv->forward(context, input_lcn); // [L, C]
    h = ggml_cont(ctx, ggml_transpose(ctx, h));          // [C, L]
    h = norm->forward(context, h);
    h = ggml_gelu(ctx, pwconv1->forward(context, h));
    h = pwconv2->forward(context, h);
    if (gamma && gamma->is_bound()) {
        h = ggml_mul(ctx, h, gamma->tensor());
    }
    h = ggml_cont(ctx, ggml_transpose(ctx, h));          // [L, C]
    return ggml_add(ctx, input_lcn, h);
}

void DACDownsampleStage::configure(int dim, int factor) {
    clear_submodules();
    conv = &submodule<nn::CausalConv1d>("conv", factor, factor, 1, 1);
    block = &submodule<DACConvNeXtBlock>("block");
    block->configure(dim);
}

ggml_tensor* DACDownsampleStage::forward(
    nn::Context& context, ggml_tensor* input_lcn, ggml_backend_t selected_backend
) {
    (void)selected_backend;
    ggml_tensor* h = conv->forward(context, input_lcn);
    return block->forward(context, h);
}

void DACUpsampleStage::configure(int dim, int factor) {
    clear_submodules();
    conv = &submodule<nn::CausalConvTranspose1d>("conv", factor, factor, 1);
    block = &submodule<DACConvNeXtBlock>("block");
    block->configure(dim);
}

ggml_tensor* DACUpsampleStage::forward(
    nn::Context& context, ggml_tensor* input_lcn, ggml_backend_t selected_backend
) {
    (void)selected_backend;
    ggml_tensor* h = conv->forward(context, input_lcn);
    return block->forward(context, h);
}

void DACResidualVQ::configure(int count) {
    clear_submodules();
    quantizers = &submodule<nn::ModuleList<DACVectorQuantizer>>("quantizers");
    quantizers->clear();
    for (int i = 0; i < count; ++i) {
        auto& q = quantizers->emplace_back();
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
    clear_submodules();
    semantic_quantizer = &submodule<DACResidualVQ>("semantic_quantizer");
    semantic_quantizer->configure(1);

    quantizer = &submodule<DACResidualVQ>("quantizer");
    quantizer->configure(cfg.n_codebooks);

    downsample = &submodule<nn::ModuleList<DACDownsampleStage>>("downsample");
    downsample->clear();
    for (int factor : cfg.downsample_factor) {
        downsample->emplace_back().configure(cfg.quantizer_dim, factor);
    }

    upsample = &submodule<nn::ModuleList<DACUpsampleStage>>("upsample");
    upsample->clear();
    for (auto it = cfg.downsample_factor.rbegin(); it != cfg.downsample_factor.rend(); ++it) {
        upsample->emplace_back().configure(cfg.quantizer_dim, *it);
    }

    pre_module = &submodule<DACWindowTransformer>("pre_module");
    pre_module->configure(8, cfg.quantizer_dim, 16, 64, 128, 10000.0f, 1e-5f);

    post_module = &submodule<DACWindowTransformer>("post_module");
    post_module->configure(8, cfg.quantizer_dim, 16, 64, 128, 10000.0f, 1e-5f);
}

void DACDecoderBlock::configure(int stride) {
    clear_submodules();
    act = &submodule<nn::SnakeBeta>("act");
    upconv = &submodule<nn::CausalConvTranspose1d>("upconv", 2 * stride, stride, 1);
    res1 = &submodule<DACResidualUnit>("res1");
    res2 = &submodule<DACResidualUnit>("res2");
    res3 = &submodule<DACResidualUnit>("res3");
    res1->configure(1);
    res2->configure(3);
    res3->configure(9);
}

ggml_tensor* DACDecoderBlock::forward(
    nn::Context& context, ggml_tensor* input, ggml_backend_t selected_backend
) {
    ggml_backend_t target = selected_backend ? selected_backend : backend;
    ggml_tensor* h = act->forward(context, input);
    h = upconv->forward(context, h);
    h = res1->forward(context, h, target);
    h = res2->forward(context, h, target);
    return res3->forward(context, h, target);
}

void DACEncoder::configure(const DACConfig& cfg) {
    clear_submodules();
    conv_in = &submodule<nn::CausalConv1d>("conv_in", 7, 1, 1, 1);
    conv_in->conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    blocks = &submodule<nn::ModuleList<DACEncoderBlock>>("blocks");
    blocks->clear();
    int cur_dim = cfg.encoder_dim;
    for (size_t i = 0; i < cfg.encoder_rates.size(); ++i) {
        const int nt = (i < cfg.encoder_transformer_layers.size()) ? cfg.encoder_transformer_layers[i] : 0;
        blocks->emplace_back().configure(cfg.encoder_rates[i], cur_dim, nt);
        cur_dim *= 2;
    }
    act_out = &submodule<nn::SnakeBeta>("act_out");
    conv_out = &submodule<nn::CausalConv1d>("conv_out", 3, 1, 1, 1);
    conv_out->conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

ggml_tensor* DACEncoder::forward(
    nn::Context& context, ggml_tensor* audio_lcn, ggml_backend_t selected_backend
) {
    ggml_backend_t target = selected_backend ? selected_backend : backend;
    ggml_tensor* h = conv_in->forward(context, audio_lcn);
    for (size_t i = 0; i < blocks->size(); ++i) {
        h = (*blocks)[i].forward(context, h, target);
    }
    h = act_out->forward(context, h);
    return conv_out->forward(context, h);
}

void DACDecoder::configure(const DACConfig& cfg) {
    clear_submodules();
    conv_in = &submodule<nn::CausalConv1d>("conv_in", 7, 1, 1, 1);
    conv_in->conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
    blocks = &submodule<nn::ModuleList<DACDecoderBlock>>("blocks");
    blocks->clear();
    for (int r : cfg.decoder_rates) {
        blocks->emplace_back().configure(r);
    }
    act_out = &submodule<nn::SnakeBeta>("act_out");
    conv_out = &submodule<nn::CausalConv1d>("conv_out", 7, 1, 1, 1);
    conv_out->conv.weight.set_sensitivity(nn::Parameter::Sensitivity::high);
}

ggml_tensor* DACDecoder::forward(
    nn::Context& context, ggml_tensor* latents_lcn, ggml_backend_t selected_backend
) {
    ggml_backend_t target = selected_backend ? selected_backend : backend;
    ggml_tensor* h = conv_in->forward(context, latents_lcn);
    for (size_t i = 0; i < blocks->size(); ++i) {
        h = (*blocks)[i].forward(context, h, target);
    }
    h = act_out->forward(context, h);
    h = conv_out->forward(context, h);
    return ggml_tanh(context.native_handle(), h);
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

    clear_submodules();
    encoder = &submodule<DACEncoder>("encoder");
    quantizer = &submodule<DACDownsampleRVQ>("quantizer");
    decoder = &submodule<DACDecoder>("decoder");
    encoder->configure(config);
    quantizer->configure(config);
    decoder->configure(config);

    auto mark_low_if_normal = [](nn::ModuleBase& mod) {
        mod.for_each_parameter([](std::string_view, nn::Parameter& param) {
            if (param.sensitivity() == nn::Parameter::Sensitivity::normal) {
                param.set_sensitivity(nn::Parameter::Sensitivity::low);
            }
        });
    };
    mark_low_if_normal(*encoder);
    if (quantizer->pre_module) mark_low_if_normal(*quantizer->pre_module);
    if (quantizer->downsample) mark_low_if_normal(*quantizer->downsample);

    // Keep quantizer.upsample and post_module residual output projections (wo, w2) at high precision
    // so decoder.blocks convs (Q6_K) and encoder/pre_module/post_module qkv/gate/up (Q4_K) stay >30 dB.
    if (quantizer->upsample) {
        quantizer->upsample->for_each_parameter([](std::string_view, nn::Parameter& param) {
            if (param.sensitivity() == nn::Parameter::Sensitivity::normal) {
                param.set_sensitivity(nn::Parameter::Sensitivity::high);
            }
        });
    }
    if (quantizer->post_module) {
        quantizer->post_module->for_each_parameter([](std::string_view path, nn::Parameter& param) {
            if (param.sensitivity() == nn::Parameter::Sensitivity::normal &&
                (path.find(".wo.weight") != std::string_view::npos ||
                 path.find(".w2.weight") != std::string_view::npos)) {
                param.set_sensitivity(nn::Parameter::Sensitivity::high);
            }
        });
    }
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

    if (!append_q((*quantizer->semantic_quantizer->quantizers)[0], config.semantic_codebook_size)) {
        return false;
    }
    for (size_t i = 0; i < quantizer->quantizer->quantizers->size(); ++i) {
        if (!append_q((*quantizer->quantizer->quantizers)[i], config.codebook_size)) {
            return false;
        }
    }
    return true;
}

bool DACCodec::load(
    const std::string& path,
    ggml_backend_t target_backend,
    ggml_backend_t encoder_backend
) {
    if (!target_backend) return false;
    ggml_backend_t enc_b = encoder_backend ? encoder_backend : target_backend;
    encoder_backend_ = enc_b;
    try {
        nn::io::GGUFSource source(path);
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

        nn::io::LoadResult loaded = nn::io::load_into(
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
            if (encoder) encoder->to(enc_b);
            if (quantizer && quantizer->pre_module) quantizer->pre_module->to(enc_b);
            if (quantizer && quantizer->downsample) quantizer->downsample->to(enc_b);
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
    nn::Workspace* workspace
) {
    out_frames = 0;
    ggml_backend_t b = selected_backend ? selected_backend : (encoder_backend_ ? encoder_backend_ : backend);
    if (!b || !audio_44k || sample_count == 0 || vq_caches_.empty()) return {};

    try {
        const size_t align = static_cast<size_t>(std::max(1, config.frame_length));
        const size_t rem = sample_count % align;
        const size_t padded_samples = rem == 0 ? sample_count : (sample_count + (align - rem));
        std::vector<float> padded(padded_samples, 0.0f);
        std::memcpy(padded.data(), audio_44k, sample_count * sizeof(float));

        nn::ComputePolicy policy = nn::ComputePolicy::for_backend(b);
        policy.activation_type = GGML_TYPE_F32;
        nn::Context ctx(32 * 1024 * 1024, b);
        ctx.set_compute_policy(policy);
        ggml_context* gctx = ctx.native_handle();

        ggml_tensor* wav_t = ctx.constant<float>(
            "dac.enc.audio", {static_cast<int64_t>(padded_samples), 1},
            nn::data::copy(padded.data(), padded_samples));
        ggml_tensor* z = encoder->forward(ctx, wav_t, b);
        for (size_t i = 0; i < quantizer->downsample->size(); ++i) {
            z = (*quantizer->downsample)[i].forward(ctx, z, b);
        }
        z = quantizer->pre_module->forward(ctx, z, b); // [T_codes, D]
        ggml_tensor* z_feat = ggml_cont(gctx, ggml_transpose(gctx, z)); // [D, T_codes]

        ggml_cgraph* graph = ctx.build(z_feat, 8192);
        nn::Executor executor(b, workspace, policy);
        executor.prepare(ctx, graph);
        ctx.materialize();
        executor.compute(ctx, graph);
        executor.synchronize();

        const int T = static_cast<int>(z_feat->ne[1]);
        const int D = static_cast<int>(z_feat->ne[0]);
        std::vector<float> residual(static_cast<size_t>(T) * D);
        ggml_backend_tensor_get(z_feat, residual.data(), 0, residual.size() * sizeof(float));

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
    nn::Workspace* workspace,
    int chunk_frames,
    int left_context_frames
) {
    ggml_backend_t b = selected_backend ? selected_backend : backend;
    if (!b || !frame_major_codes || n_frames <= 0 || vq_caches_.empty()) return {};

    try {
        const int C = static_cast<int>(vq_caches_.size());
        const int D = config.quantizer_dim;
        const int flen = config.frame_length;

        // Dequantize codes on CPU: z_q [n_frames, D]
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

        nn::ComputePolicy policy = nn::ComputePolicy::for_backend(b);
        policy.activation_type = GGML_TYPE_F32;

        std::vector<float> out_wav;
        out_wav.reserve(static_cast<size_t>(n_frames) * flen);

        int start = 0;
        while (start < n_frames) {
            const int end = std::min(start + step, n_frames);
            const int ctx_frames = std::min(start, lctx);
            const int chunk_start = start - ctx_frames;
            const int total_frames = end - chunk_start;

            nn::Context ctx(32 * 1024 * 1024, b);
            ctx.set_compute_policy(policy);
            ggml_context* gctx = ctx.native_handle();

            ggml_tensor* z_in = ctx.constant<float>(
                "dac.dec.z", {D, total_frames},
                nn::data::copy(z_q.data() + static_cast<size_t>(chunk_start) * D,
                               static_cast<size_t>(total_frames) * D));
            ggml_tensor* h = ggml_cont(gctx, ggml_transpose(gctx, z_in)); // [total_frames, D]
            h = quantizer->post_module->forward(ctx, h, b);
            for (size_t i = 0; i < quantizer->upsample->size(); ++i) {
                h = (*quantizer->upsample)[i].forward(ctx, h, b);
            }
            ggml_tensor* wav_t = decoder->forward(ctx, h, b);
            ggml_cgraph* graph = ctx.build(wav_t, 8192);

            nn::Executor executor(b, workspace, policy);
            executor.prepare(ctx, graph);
            ctx.materialize();
            executor.compute(ctx, graph);
            executor.synchronize();

            const int64_t total_samples = ggml_nelements(wav_t);
            std::vector<float> chunk_wav(static_cast<size_t>(total_samples));
            ggml_backend_tensor_get(wav_t, chunk_wav.data(), 0, chunk_wav.size() * sizeof(float));

            const int64_t trim_left = static_cast<int64_t>(ctx_frames) * flen;
            const int64_t keep_samples = static_cast<int64_t>(end - start) * flen;
            if (trim_left < total_samples) {
                const int64_t avail = total_samples - trim_left;
                const int64_t n_copy = std::min(avail, keep_samples);
                out_wav.insert(out_wav.end(), chunk_wav.begin() + trim_left, chunk_wav.begin() + trim_left + n_copy);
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
