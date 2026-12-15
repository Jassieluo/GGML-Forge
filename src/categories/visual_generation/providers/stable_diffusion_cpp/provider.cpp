#include "providers/visual_provider.h"

#include "stable-diffusion.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace visual {
namespace {

struct OptDeleter {
    void operator()(sd_opt_t* opt) const { sd_opt_free(opt); }
};
using OptPtr = std::unique_ptr<sd_opt_t, OptDeleter>;

struct TensorDeleter {
    void operator()(sd_tensor_t* tensor) const { sd_tensor_free(tensor); }
};
using TensorPtr = std::unique_ptr<sd_tensor_t, TensorDeleter>;

struct ResultDeleter {
    void operator()(sd_result_t* result) const { sd_result_free(result); }
};
using ResultPtr = std::unique_ptr<sd_result_t, ResultDeleter>;

struct DglCtxDeleter {
    void operator()(sd_dgl_ctx_t* ctx) const { sd_dgl_ctx_free(ctx); }
};
using DglCtxPtr = std::unique_ptr<sd_dgl_ctx_t, DglCtxDeleter>;

struct DglResultDeleter {
    void operator()(sd_dgl_result_t* result) const { sd_dgl_result_free(result); }
};
using DglResultPtr = std::unique_ptr<sd_dgl_result_t, DglResultDeleter>;

bool is_ok(sd_status_t status) {
    return status == SD_STATUS_OK;
}

bool set_non_empty_string(sd_opt_t* opt, const char* key, const std::string& value) {
    if (value.empty()) return true;
    return is_ok(sd_opt_set_string(opt, key, value.c_str()));
}

TensorPtr make_image_tensor(const visual_image& image) {
    if (!image.data || image.width == 0 || image.height == 0 || image.channels == 0) {
        return nullptr;
    }
    const uint64_t bytes =
        static_cast<uint64_t>(image.channels) * image.width * image.height;
    if (bytes > std::numeric_limits<size_t>::max()) return nullptr;
    const int64_t shape[3] = {
        static_cast<int64_t>(image.channels),
        static_cast<int64_t>(image.width),
        static_cast<int64_t>(image.height),
    };
    return TensorPtr(sd_tensor_create(
        SD_TENSOR_U8, 3, shape, image.data, static_cast<size_t>(bytes)));
}

bool set_optional_image(sd_opt_t* opt, const char* key, const visual_image& image) {
    if (!image.data || image.width == 0 || image.height == 0 || image.channels == 0) {
        return true;
    }
    TensorPtr tensor = make_image_tensor(image);
    if (!tensor) return false;
    return is_ok(sd_opt_set_tensor(opt, key, tensor.get()));
}

bool set_optional_images(
    sd_opt_t* opt, const char* key, const visual_image* images, size_t count
) {
    if (!images || count == 0) return true;
    std::vector<TensorPtr> owned;
    std::vector<const sd_tensor_t*> raw;
    owned.reserve(count);
    raw.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        TensorPtr tensor = make_image_tensor(images[i]);
        if (!tensor) return false;
        raw.push_back(tensor.get());
        owned.push_back(std::move(tensor));
    }
    return is_ok(sd_opt_set_tensors(opt, key, raw.data(), raw.size()));
}

bool set_optional_video_frames(
    sd_opt_t* opt, const char* key, const visual_image* frames, size_t count
) {
    if (!frames || count == 0) return true;
    const uint32_t channels = frames[0].channels;
    const uint32_t width = frames[0].width;
    const uint32_t height = frames[0].height;
    if (channels == 0 || width == 0 || height == 0) return false;
    const uint64_t chunk_bytes_u64 = static_cast<uint64_t>(channels) * width * height;
    if (chunk_bytes_u64 > std::numeric_limits<size_t>::max()) return false;
    const size_t chunk_bytes = static_cast<size_t>(chunk_bytes_u64);

    std::vector<const void*> chunks;
    chunks.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (!frames[i].data || frames[i].channels != channels ||
            frames[i].width != width || frames[i].height != height) {
            return false;
        }
        chunks.push_back(frames[i].data);
    }
    const int64_t shape[4] = {
        static_cast<int64_t>(channels),
        static_cast<int64_t>(width),
        static_cast<int64_t>(height),
        static_cast<int64_t>(count),
    };
    TensorPtr tensor(sd_tensor_create_from_chunks(
        SD_TENSOR_U8, 4, shape, chunks.data(), chunks.size(), chunk_bytes));
    if (!tensor) return false;
    return is_ok(sd_opt_set_tensor(opt, key, tensor.get()));
}

bool copy_tensor_to_image(const sd_tensor_t* tensor, ImageBuffer& out) {
    if (!tensor || sd_tensor_type(tensor) != SD_TENSOR_U8 || sd_tensor_rank(tensor) != 3) {
        return false;
    }
    const int64_t c = sd_tensor_dim(tensor, 0);
    const int64_t w = sd_tensor_dim(tensor, 1);
    const int64_t h = sd_tensor_dim(tensor, 2);
    const void* data = sd_tensor_data(tensor);
    const size_t bytes = sd_tensor_byte_size(tensor);
    if (!data || c <= 0 || w <= 0 || h <= 0 || bytes == 0) return false;
    if (c > std::numeric_limits<uint32_t>::max() ||
        w > std::numeric_limits<uint32_t>::max() ||
        h > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out.width = static_cast<uint32_t>(w);
    out.height = static_cast<uint32_t>(h);
    out.channels = static_cast<uint32_t>(c);
    const auto* ptr = static_cast<const uint8_t*>(data);
    out.data.assign(ptr, ptr + bytes);
    return true;
}

bool copy_result_images(const sd_result_t* result, std::vector<ImageBuffer>& output) {
    if (!result) return false;
    const size_t count = sd_result_get_image_count(result);
    if (count == 0) return false;
    output.clear();
    output.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        ImageBuffer item;
        if (!copy_tensor_to_image(sd_result_get_image(result, i), item)) return false;
        output.push_back(std::move(item));
    }
    return true;
}

bool copy_result_audio(const sd_result_t* result, AudioBuffer& output) {
    const sd_audio_t* audio = sd_result_get_audio(result);
    if (!audio || !audio->data) return true;
    const sd_tensor_t* tensor = audio->data;
    if (sd_tensor_type(tensor) != SD_TENSOR_F32 || sd_tensor_rank(tensor) != 2) {
        return false;
    }
    const int64_t channels = sd_tensor_dim(tensor, 0);
    const int64_t samples = sd_tensor_dim(tensor, 1);
    const void* data = sd_tensor_data(tensor);
    const size_t bytes = sd_tensor_byte_size(tensor);
    if (!data || channels <= 0 || samples < 0 || bytes != static_cast<size_t>(channels) * static_cast<size_t>(samples) * sizeof(float)) {
        return false;
    }
    if (channels > std::numeric_limits<uint32_t>::max()) return false;
    output.sample_rate = audio->sample_rate;
    output.channels = static_cast<uint32_t>(channels);
    const auto* ptr = static_cast<const float*>(data);
    output.data.assign(ptr, ptr + static_cast<size_t>(channels) * static_cast<size_t>(samples));
    return true;
}

bool apply_sample(sd_opt_t* opt, const char* prefix, const visual_sample_params& input) {
    auto key = [prefix](const char* suffix) {
        return std::string(prefix) + "." + suffix;
    };
    if (!is_ok(sd_opt_set_int(opt, key("steps").c_str(), std::max(1, input.steps)))) {
        return false;
    }
    if (std::isfinite(input.text_guidance) &&
        !is_ok(sd_opt_set_float(opt, key("guidance.txt_cfg").c_str(), input.text_guidance))) {
        return false;
    }
    if (std::isfinite(input.image_guidance) &&
        !is_ok(sd_opt_set_float(opt, key("guidance.img_cfg").c_str(), input.image_guidance))) {
        return false;
    }
    if (std::isfinite(input.distilled_guidance) &&
        !is_ok(sd_opt_set_float(opt, key("guidance.distilled_guidance").c_str(), input.distilled_guidance))) {
        return false;
    }
    if (std::isfinite(input.eta) &&
        !is_ok(sd_opt_set_float(opt, key("eta").c_str(), input.eta))) {
        return false;
    }
    if (std::isfinite(input.flow_shift) && input.flow_shift > 0.0f &&
        !is_ok(sd_opt_set_float(opt, key("flow_shift").c_str(), input.flow_shift))) {
        return false;
    }
    if (input.sampler && input.sampler[0] &&
        !is_ok(sd_opt_set_string(opt, key("method").c_str(), input.sampler))) {
        return false;
    }
    if (input.scheduler && input.scheduler[0] &&
        !is_ok(sd_opt_set_string(opt, key("scheduler").c_str(), input.scheduler))) {
        return false;
    }
    return true;
}

bool apply_tiling(sd_opt_t* opt, const visual_tiling_params& input) {
    if (!is_ok(sd_opt_set_bool(opt, "vae_tiling.enabled", input.enabled))) return false;
    if (!input.enabled) return true;
    if (!is_ok(sd_opt_set_bool(opt, "vae_tiling.temporal_tiling", input.temporal))) return false;
    if (input.tile_width > 0 &&
        !is_ok(sd_opt_set_int(opt, "vae_tiling.tile_size_w", input.tile_width))) {
        return false;
    }
    if (input.tile_height > 0 &&
        !is_ok(sd_opt_set_int(opt, "vae_tiling.tile_size_h", input.tile_height))) {
        return false;
    }
    if (std::isfinite(input.overlap) && input.overlap >= 0.0f && input.overlap <= 1.0f &&
        !is_ok(sd_opt_set_float(opt, "vae_tiling.target_overlap", input.overlap))) {
        return false;
    }
    return true;
}

bool apply_cache(sd_opt_t* opt, const visual_cache_params& input) {
    if (!input.mode || !input.mode[0] || std::strcmp(input.mode, "disabled") == 0) {
        return true;
    }
    if (!is_ok(sd_opt_set_string(opt, "cache.mode", input.mode))) return false;
    if (std::isfinite(input.reuse_threshold) &&
        !is_ok(sd_opt_set_float(opt, "cache.reuse_threshold", input.reuse_threshold))) {
        return false;
    }
    if (std::isfinite(input.start_percent) && input.start_percent >= 0.0f && input.start_percent <= 1.0f &&
        !is_ok(sd_opt_set_float(opt, "cache.start_percent", input.start_percent))) {
        return false;
    }
    if (std::isfinite(input.end_percent) && input.end_percent >= 0.0f && input.end_percent <= 1.0f &&
        !is_ok(sd_opt_set_float(opt, "cache.end_percent", input.end_percent))) {
        return false;
    }
    return true;
}

bool apply_hires(sd_opt_t* opt, const visual_hires_params& input) {
    if (!input.enabled) return true;
    if (!is_ok(sd_opt_set_bool(opt, "hires.enabled", true))) return false;
    if (input.upscaler && input.upscaler[0] &&
        !is_ok(sd_opt_set_string(opt, "hires.upscaler", input.upscaler))) {
        return false;
    }
    if (std::isfinite(input.scale) && input.scale > 0.0f &&
        !is_ok(sd_opt_set_float(opt, "hires.scale", input.scale))) {
        return false;
    }
    if (input.target_width > 0 &&
        !is_ok(sd_opt_set_int(opt, "hires.target_width", input.target_width))) {
        return false;
    }
    if (input.target_height > 0 &&
        !is_ok(sd_opt_set_int(opt, "hires.target_height", input.target_height))) {
        return false;
    }
    if (input.steps >= 0 &&
        !is_ok(sd_opt_set_int(opt, "hires.steps", input.steps))) {
        return false;
    }
    if (std::isfinite(input.denoising_strength) &&
        input.denoising_strength > 0.0f && input.denoising_strength <= 1.0f &&
        !is_ok(sd_opt_set_float(opt, "hires.denoising_strength", input.denoising_strength))) {
        return false;
    }
    if (input.tile_size > 0 &&
        !is_ok(sd_opt_set_int(opt, "hires.upscale_tile_size", input.tile_size))) {
        return false;
    }
    return true;
}

std::vector<sd_lora_t> make_loras(const visual_lora* input, size_t count) {
    std::vector<sd_lora_t> result;
    result.reserve(count);
    for (size_t i = 0; input && i < count; ++i) {
        result.push_back({input[i].high_noise, input[i].strength, input[i].path});
    }
    return result;
}

struct CallbackState {
    Callbacks callbacks;
};

void forward_preview_frames(
    const Callbacks& callbacks,
    int32_t step,
    const sd_progress_frames_t& frames,
    bool noisy
) {
    if (!callbacks.preview || !frames.frames || frames.frame_count <= 0) return;
    std::vector<visual_image> views;
    views.reserve(static_cast<size_t>(frames.frame_count));
    for (int i = 0; i < frames.frame_count; ++i) {
        const sd_tensor_t* t = frames.frames[i];
        if (!t || sd_tensor_type(t) != SD_TENSOR_U8 || sd_tensor_rank(t) != 3) continue;
        const int64_t c = sd_tensor_dim(t, 0);
        const int64_t w = sd_tensor_dim(t, 1);
        const int64_t h = sd_tensor_dim(t, 2);
        const void* data = sd_tensor_data(t);
        if (!data || c <= 0 || w <= 0 || h <= 0) continue;
        views.push_back({
            static_cast<uint32_t>(w),
            static_cast<uint32_t>(h),
            static_cast<uint32_t>(c),
            const_cast<uint8_t*>(static_cast<const uint8_t*>(data)),
        });
    }
    if (!views.empty()) {
        callbacks.preview(step, views.data(), views.size(), noisy, callbacks.user_data);
    }
}

void progress_bridge(const sd_generation_progress_t* progress, void* data) {
    auto* state = static_cast<CallbackState*>(data);
    if (!state || !progress) return;
    const bool is_sampling =
        progress->stage && std::strcmp(progress->stage, "sampling") == 0;
    if (!is_sampling || !progress->stage_data) return;
    const auto* sampling = static_cast<const sd_sampling_progress_t*>(progress->stage_data);
    const int32_t step = static_cast<int32_t>(progress->completed);
    const int32_t total = static_cast<int32_t>(progress->total);
    if (state->callbacks.progress) {
        state->callbacks.progress(step, total, sampling->step_seconds, state->callbacks.user_data);
    }
    if (state->callbacks.preview) {
        forward_preview_frames(state->callbacks, step, sampling->denoised, false);
        forward_preview_frames(state->callbacks, step, sampling->noisy, true);
    }
}

class CallbackScope {
public:
    CallbackScope(sd_ctx_t* ctx, Callbacks callbacks)
        : ctx_(ctx), state_{callbacks} {
        if (ctx_ && (callbacks.progress || callbacks.preview)) {
            sd_progress_options_t options{};
            options.console_progress = false;
            options.preview.mode = callbacks.preview ? "proj" : "none";
            options.preview.interval = 1;
            options.preview.denoised = true;
            options.preview.noisy = false;
            registered_ = is_ok(sd_ctx_set_progress_callback(ctx_, progress_bridge, &state_, &options));
        }
    }

    ~CallbackScope() {
        if (ctx_ && registered_) {
            sd_ctx_set_progress_callback(ctx_, nullptr, nullptr, nullptr);
        }
    }

private:
    sd_ctx_t* ctx_ = nullptr;
    CallbackState state_;
    bool registered_ = false;
};

class StableDiffusionModel;

class StableDiffusionSession final : public IVisualSession {
public:
    explicit StableDiffusionSession(std::shared_ptr<StableDiffusionModel> model)
        : model_(std::move(model)) {}

    void set_callbacks(Callbacks callbacks) override { callbacks_ = callbacks; }
    bool cancel(visual_cancel_mode mode) override;
    bool generate_images(const visual_image_request& request, std::vector<ImageBuffer>& output) override;
    bool generate_video(const visual_video_request& request, VideoBuffer& output) override;
    bool upscale(const visual_image& input, uint32_t factor, std::vector<ImageBuffer>& output) override;
    bool adetail(
        const visual_image& input,
        const char* prompt,
        const char* negative_prompt,
        const visual_image_request& request,
        std::vector<ImageBuffer>& output) override;

private:
    std::shared_ptr<StableDiffusionModel> model_;
    Callbacks callbacks_;
};

class StableDiffusionModel final : public IVisualModel, public std::enable_shared_from_this<StableDiffusionModel> {
public:
    StableDiffusionModel(sd_ctx_t* context, sd_upscaler_t* upscaler)
        : context_(context), upscaler_(upscaler) {}
    ~StableDiffusionModel() override {
        if (upscaler_) sd_upscaler_free(upscaler_);
        if (context_) sd_ctx_free(context_);
    }

    std::unique_ptr<IVisualSession> create_session() override {
        return std::make_unique<StableDiffusionSession>(shared_from_this());
    }

    visual_capabilities capabilities() const override {
        const bool images = context_ && sd_ctx_supports_image_generation(context_);
        const bool videos = context_ && sd_ctx_supports_video_generation(context_);
        return {
            images, images, images, images, images, images,
            videos, videos, upscaler_ != nullptr, false,
            context_ != nullptr, context_ != nullptr,
        };
    }

    sd_ctx_t* context() const { return context_; }
    sd_upscaler_t* upscaler() const { return upscaler_; }
    std::mutex& mutex() { return mutex_; }

private:
    sd_ctx_t* context_ = nullptr;
    sd_upscaler_t* upscaler_ = nullptr;
    std::mutex mutex_;
};

bool StableDiffusionSession::cancel(visual_cancel_mode mode) {
    if (!model_->context()) return false;
    sd_cancel_mode_t native = SD_CANCEL_ALL;
    if (mode == VISUAL_CANCEL_NEW_BATCH_ITEMS) native = SD_CANCEL_NEW_LATENTS;
    if (mode == VISUAL_CANCEL_RESET) native = SD_CANCEL_RESET;
    sd_cancel_generation(model_->context(), native);
    return true;
}

bool StableDiffusionSession::generate_images(
    const visual_image_request& request,
    std::vector<ImageBuffer>& output
) {
    if (!model_->context() || !request.prompt || request.width <= 0 || request.height <= 0) return false;
    std::lock_guard<std::mutex> model_lock(model_->mutex());
    CallbackScope callbacks(model_->context(), callbacks_);

    OptPtr opt(sd_img_gen_opt_create());
    if (!opt) return false;

    const auto loras = make_loras(request.loras, request.lora_count);
    bool configured =
        is_ok(sd_opt_set_string(opt.get(), "prompt", request.prompt)) &&
        (!request.negative_prompt ||
         is_ok(sd_opt_set_string(opt.get(), "negative_prompt", request.negative_prompt))) &&
        is_ok(sd_opt_set_int(opt.get(), "width", request.width)) &&
        is_ok(sd_opt_set_int(opt.get(), "height", request.height)) &&
        is_ok(sd_opt_set_int(opt.get(), "seed", request.seed)) &&
        is_ok(sd_opt_set_int(opt.get(), "batch_count", std::max(1, request.batch_count))) &&
        is_ok(sd_opt_set_int(opt.get(), "clip_skip", request.clip_skip)) &&
        (!std::isfinite(request.strength) || request.strength < 0.0f || request.strength > 1.0f ||
         is_ok(sd_opt_set_float(opt.get(), "strength", request.strength))) &&
        (!std::isfinite(request.control_strength) || request.control_strength < 0.0f || request.control_strength > 1.0f ||
         is_ok(sd_opt_set_float(opt.get(), "control_strength", request.control_strength))) &&
        (request.qwen_image_layers <= 0 ||
         is_ok(sd_opt_set_int(opt.get(), "qwen_image_layers", request.qwen_image_layers))) &&
        is_ok(sd_opt_set_bool(opt.get(), "circular_x", request.circular_x)) &&
        is_ok(sd_opt_set_bool(opt.get(), "circular_y", request.circular_y)) &&
        set_optional_image(opt.get(), "init_image", request.init_image) &&
        set_optional_image(opt.get(), "mask_image", request.mask_image) &&
        set_optional_image(opt.get(), "control_image", request.control_image) &&
        set_optional_images(opt.get(), "ref_images", request.reference_images, request.reference_image_count) &&
        (loras.empty() || is_ok(sd_opt_set_loras(opt.get(), "loras", loras.data(), loras.size()))) &&
        apply_sample(opt.get(), "sample", request.sample) &&
        apply_tiling(opt.get(), request.vae_tiling) &&
        apply_cache(opt.get(), request.cache) &&
        apply_hires(opt.get(), request.hires);

    if (!configured) return false;

    sd_result_t* raw_result = nullptr;
    if (!is_ok(sd_generate_image(model_->context(), opt.get(), &raw_result)) || !raw_result) {
        return false;
    }
    ResultPtr result(raw_result);
    return copy_result_images(result.get(), output);
}

bool StableDiffusionSession::generate_video(
    const visual_video_request& request,
    VideoBuffer& output
) {
    if (!model_->context() || !request.prompt || request.width <= 0 || request.height <= 0) return false;
    std::lock_guard<std::mutex> model_lock(model_->mutex());
    CallbackScope callbacks(model_->context(), callbacks_);

    OptPtr opt(sd_vid_gen_opt_create());
    if (!opt) return false;

    const auto loras = make_loras(request.loras, request.lora_count);
    bool configured =
        is_ok(sd_opt_set_string(opt.get(), "prompt", request.prompt)) &&
        (!request.negative_prompt ||
         is_ok(sd_opt_set_string(opt.get(), "negative_prompt", request.negative_prompt))) &&
        is_ok(sd_opt_set_int(opt.get(), "width", request.width)) &&
        is_ok(sd_opt_set_int(opt.get(), "height", request.height)) &&
        is_ok(sd_opt_set_int(opt.get(), "seed", request.seed)) &&
        is_ok(sd_opt_set_int(opt.get(), "video_frames", std::max(1, request.frame_count))) &&
        is_ok(sd_opt_set_int(opt.get(), "fps", std::max(1, request.fps))) &&
        is_ok(sd_opt_set_int(opt.get(), "clip_skip", request.clip_skip)) &&
        (!std::isfinite(request.strength) || request.strength < 0.0f || request.strength > 1.0f ||
         is_ok(sd_opt_set_float(opt.get(), "strength", request.strength))) &&
        (!std::isfinite(request.vace_strength) || request.vace_strength < 0.0f ||
         is_ok(sd_opt_set_float(opt.get(), "vace_strength", request.vace_strength))) &&
        (!std::isfinite(request.moe_boundary) || request.moe_boundary <= 0.0f || request.moe_boundary > 1.0f ||
         is_ok(sd_opt_set_float(opt.get(), "moe_boundary", request.moe_boundary))) &&
        is_ok(sd_opt_set_bool(opt.get(), "circular_x", request.circular_x)) &&
        is_ok(sd_opt_set_bool(opt.get(), "circular_y", request.circular_y)) &&
        set_optional_image(opt.get(), "init_image", request.init_image) &&
        set_optional_image(opt.get(), "end_image", request.end_image) &&
        set_optional_video_frames(opt.get(), "control_frames", request.control_frames, request.control_frame_count) &&
        (loras.empty() || is_ok(sd_opt_set_loras(opt.get(), "loras", loras.data(), loras.size()))) &&
        apply_sample(opt.get(), "sample", request.sample) &&
        (request.high_noise_sample.steps < 0 ||
         is_ok(sd_opt_set_int(opt.get(), "high_noise_sample.steps", request.high_noise_sample.steps))) &&
        apply_tiling(opt.get(), request.vae_tiling) &&
        apply_cache(opt.get(), request.cache) &&
        apply_hires(opt.get(), request.hires);

    if (!configured) return false;

    sd_result_t* raw_result = nullptr;
    if (!is_ok(sd_generate_video(model_->context(), opt.get(), &raw_result)) || !raw_result) {
        return false;
    }
    ResultPtr result(raw_result);
    if (!copy_result_images(result.get(), output.frames)) return false;
    const int result_fps = sd_result_get_fps(result.get());
    output.fps = static_cast<uint32_t>(result_fps > 0 ? result_fps : std::max(0, request.fps));
    output.audio = AudioBuffer{};
    return copy_result_audio(result.get(), output.audio);
}

bool StableDiffusionSession::upscale(
    const visual_image& input,
    uint32_t factor,
    std::vector<ImageBuffer>& output
) {
    if (!model_->upscaler() || !input.data || factor == 0) return false;
    std::lock_guard<std::mutex> model_lock(model_->mutex());
    OptPtr opt(sd_upscale_opt_create());
    TensorPtr image = make_image_tensor(input);
    if (!opt || !image || !is_ok(sd_opt_set_tensor(opt.get(), "image", image.get()))) {
        return false;
    }
    sd_result_t* raw_result = nullptr;
    if (!is_ok(sd_upscale(model_->upscaler(), opt.get(), &raw_result)) || !raw_result) {
        return false;
    }
    ResultPtr result(raw_result);
    return copy_result_images(result.get(), output);
}

bool StableDiffusionSession::adetail(
    const visual_image&,
    const char*,
    const char*,
    const visual_image_request&,
    std::vector<ImageBuffer>&
) {
    return false;
}

// stable-diffusion.cpp reports every failure through its log callback; with
// none installed, load errors are invisible. Warnings and errors always reach
// stderr; set FORGE_SD_VERBOSE for info/debug output.
void install_sd_logging() {
    static std::once_flag once;
    std::call_once(once, [] {
        sd_set_log_callback(
            [](enum sd_log_level_t level, const char* text, void*) {
                if (!text) return;
                if (level >= SD_LOG_WARN || std::getenv("FORGE_SD_VERBOSE")) {
                    std::fprintf(stderr, "[stable-diffusion] %s%s",
                                 level == SD_LOG_ERROR ? "Error: " : "",
                                 text);
                }
            },
            nullptr,
            false);
    });
}

class StableDiffusionProvider final : public IVisualProvider {
public:
    const char* name() const override { return "stable-diffusion.cpp"; }

    std::shared_ptr<IVisualModel> load(const ModelConfig& model, const RuntimeConfig& runtime) const override {
        install_sd_logging();
        const bool has_generator = !model.model.empty() || !model.diffusion_model.empty();
        sd_ctx_t* context = nullptr;
        if (has_generator) {
            OptPtr opt(sd_ctx_opt_create());
            if (!opt) return nullptr;

            std::string wtype_name = model.weight_type;
            if (!wtype_name.empty() && wtype_name != "auto") {
                const sd_type_t parsed = str_to_sd_type(wtype_name.c_str());
                if (parsed != SD_TYPE_COUNT) {
                    if (const char* canonical = sd_type_name(parsed)) {
                        wtype_name = canonical;
                    }
                }
            }

            const std::string backend_str =
                (runtime.backend.empty() || runtime.backend == "auto") ? "" : runtime.backend;

            const bool configured =
                set_non_empty_string(opt.get(), "model_path", model.model) &&
                set_non_empty_string(opt.get(), "diffusion_model_path", model.diffusion_model) &&
                set_non_empty_string(opt.get(), "high_noise_diffusion_model_path", model.high_noise_diffusion_model) &&
                set_non_empty_string(opt.get(), "uncond_diffusion_model_path", model.unconditioned_diffusion_model) &&
                set_non_empty_string(opt.get(), "clip_l_path", model.clip_l) &&
                set_non_empty_string(opt.get(), "clip_g_path", model.clip_g) &&
                set_non_empty_string(opt.get(), "clip_vision_path", model.clip_vision) &&
                set_non_empty_string(opt.get(), "t5xxl_path", model.t5xxl) &&
                set_non_empty_string(opt.get(), "llm_path", model.llm) &&
                set_non_empty_string(opt.get(), "llm_vision_path", model.llm_vision) &&
                set_non_empty_string(opt.get(), "vae_path", model.vae) &&
                set_non_empty_string(opt.get(), "audio_vae_path", model.audio_vae) &&
                set_non_empty_string(opt.get(), "taesd_path", model.taesd) &&
                set_non_empty_string(opt.get(), "control_net_path", model.control_net) &&
                set_non_empty_string(opt.get(), "max_vram", runtime.max_vram) &&
                set_non_empty_string(opt.get(), "backend", backend_str) &&
                set_non_empty_string(opt.get(), "params_backend", runtime.params_backend) &&
                set_non_empty_string(opt.get(), "wtype", wtype_name) &&
                is_ok(sd_opt_set_int(opt.get(), "n_threads", static_cast<int64_t>(runtime.n_threads))) &&
                is_ok(sd_opt_set_bool(opt.get(), "enable_mmap", true)) &&
                is_ok(sd_opt_set_bool(opt.get(), "flash_attn", runtime.flash_attention)) &&
                is_ok(sd_opt_set_bool(opt.get(), "diffusion_flash_attn", runtime.flash_attention)) &&
                is_ok(sd_opt_set_bool(opt.get(), "eager_load", runtime.eager_load));

            if (!configured || !is_ok(sd_ctx_create(opt.get(), &context)) || !context) {
                if (context) sd_ctx_free(context);
                return nullptr;
            }
        }

        sd_upscaler_t* upscaler = nullptr;
        if (!model.upscaler.empty()) {
            OptPtr opt(sd_upscaler_opt_create());
            const std::string backend_str =
                (runtime.backend.empty() || runtime.backend == "auto") ? "" : runtime.backend;
            if (!opt ||
                !is_ok(sd_opt_set_string(opt.get(), "model_path", model.upscaler.c_str())) ||
                !is_ok(sd_opt_set_int(opt.get(), "n_threads", static_cast<int64_t>(runtime.n_threads))) ||
                !set_non_empty_string(opt.get(), "backend", backend_str) ||
                !set_non_empty_string(opt.get(), "params_backend", runtime.params_backend) ||
                !is_ok(sd_upscaler_create(opt.get(), &upscaler)) ||
                !upscaler) {
                if (upscaler) sd_upscaler_free(upscaler);
                if (context) sd_ctx_free(context);
                return nullptr;
            }
        }

        if (!context && !upscaler) return nullptr;
        return std::make_shared<StableDiffusionModel>(context, upscaler);
    }
};

[[maybe_unused]] const bool registered = [] {
    ProviderRegistry::get().register_provider("stable-diffusion.cpp", [] {
        return std::make_unique<StableDiffusionProvider>();
    });
    return true;
}();

} // namespace

bool preprocess_canny(visual_image& image, float high, float low, bool inverse) {
    TensorPtr input_tensor = make_image_tensor(image);
    if (!input_tensor) return false;
    DglCtxPtr dgl_ctx(sd_dgl_ctx_create_once());
    if (!dgl_ctx) return false;

    const std::string script =
        "fn main(img) { return image::canny(img, high_threshold=" + std::to_string(high) +
        ", low_threshold=" + std::to_string(low) +
        ", weak=0.5, strong=1.0, invert=" + std::string(inverse ? "true" : "false") + ") }";

    sd_dgl_input_t binding{};
    binding.name = "img";
    binding.kind = SD_DGL_INPUT_TENSOR;
    binding.value.tensor = input_tensor.get();

    sd_dgl_result_t* raw_result = nullptr;
    if (!is_ok(sd_dgl_run(dgl_ctx.get(), script.c_str(), &binding, 1, &raw_result)) || !raw_result) {
        return false;
    }
    DglResultPtr result(raw_result);
    const sd_tensor_t* out_tensor = sd_dgl_value_tensor(sd_dgl_result_root(result.get()));
    if (!out_tensor || sd_tensor_type(out_tensor) != SD_TENSOR_U8 || sd_tensor_rank(out_tensor) != 3) {
        return false;
    }
    const size_t expected_bytes =
        static_cast<size_t>(image.channels) * image.width * image.height;
    const void* out_data = sd_tensor_data(out_tensor);
    if (!out_data || sd_tensor_byte_size(out_tensor) != expected_bytes) {
        return false;
    }
    std::memcpy(image.data, out_data, expected_bytes);
    return true;
}

} // namespace visual
