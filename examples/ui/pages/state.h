#pragma once

#include "eui/signal.h"
#include "io/fs.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace app {

enum class Tool { Home, Chat, Speech, Image, Vision };

enum class SpeechMode { Synthesis, Recognition };
enum class UiLanguage { Chinese, English };

enum class VisionTask {
    Classification,
    Detection,
    InstanceSegmentation,
    Pose,
    Obb,
    SemanticSegmentation,
    MonocularDepth,
    StereoDepth,
};

enum Backend : int {
    kBackendCuda = 0,
    kBackendSycl = 1,
    kBackendCpu = 2,
    kBackendCount = 3,
};

constexpr const char* kBackendNames[kBackendCount] = {"CUDA", "SYCL", "CPU"};

constexpr const char* kLlmModel = "models/llm/llama_cpp/qwen3.5-2b/Qwen3.5-2B-Q4_K_M.gguf";
constexpr const char* kTtsConfig = "models/tts/gpt_sovits/configs/v2-q4.json";
constexpr const char* kImageModel = "models/visual_generation/stable_diffusion_cpp/sdxs-512/sdxs-512-q4_k.gguf";

// Default voice for GPT-SoVITS: a session must own a reference (audio +
// transcript) before it can synthesize; without one the provider fails with
// "Prompt cache ID not found".
constexpr const char* kTtsVoiceWav = "models/tts/gpt_sovits/voices/doubao/audios/平静.wav";
constexpr const char* kTtsVoiceText = "凡事顺其自然，放平心态，好好生活就够了。";
constexpr const char* kTtsVoiceLang = "zh";

inline std::string resolveProjectPath(const std::string& relative);

// Roles: "user", "assistant", and "tool" (tool results rendered with
// optional image/audio attachments; forwarded to the LLM as user text).
struct ChatMessage {
    std::string role;
    std::string text;
    std::string thinking;        // <think> reasoning, shown behind a toggle.
    bool think_expanded = false;
    std::string image_path;
    int image_width = 0;
    int image_height = 0;
    std::string audio_path;
};

// Worker -> UI bridge for streamed LLM tokens. The worker thread appends under
// the mutex; the UI thread polls once per frame and copies out on change.
class StreamBuffer {
public:
    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        text_.clear();
        ++version_;
    }

    void append(const char* bytes, std::size_t length) {
        std::lock_guard<std::mutex> lock(mutex_);
        text_.append(bytes, length);
        ++version_;
    }

    // Returns true (and refreshes `out`) only when the buffer changed since
    // `seen`, so the UI avoids re-copying the string every frame.
    bool snapshot(std::uint64_t& seen, std::string& out) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (version_ == seen) return false;
        seen = version_;
        out = text_;
        return true;
    }

private:
    std::mutex mutex_;
    std::string text_;
    std::uint64_t version_ = 0;
};

struct StudioState {
    Tool tool = Tool::Home;
    int backend = kBackendCuda;
    bool busy = false;
    bool has_error = false;
    bool light_theme = true;
    UiLanguage language = UiLanguage::Chinese;
    std::atomic<float> progress{0.0f};
    std::atomic<bool> cancel_requested{false};
    std::string status = "就绪";
    eui::Signal<bool> model_dropdown_open{false};
    std::string llm_model;
    std::string tts_model;
    std::string asr_model;
    std::string image_model;

    // Chat
    std::vector<ChatMessage> messages = {
        {"assistant", "你好，我是运行在 GGML-Forge 上的本地助手。你可以对话、合成语音或生成图片。"},
    };
    std::string chat_input;
    std::string chat_attachment_path;
    int chat_attachment_width = 0;
    int chat_attachment_height = 0;
    bool chat_preloading = false;   // Model/context warmup is running.
    bool chat_submit_queued = false; // Send automatically when warmup finishes.
    bool streaming = false;         // UI flag: a chat generation is in flight.
    StreamBuffer stream;            // Shared with the worker thread.
    std::string streaming_text;     // UI-thread copy of the partial answer.
    std::uint64_t stream_seen = 0;  // Last StreamBuffer version copied.
    int agent_rounds = 0;           // Tool calls consumed by the current turn.
    eui::Signal<float> chat_scroll{0.0f};
    // Stick-to-bottom: while set, the chat list renders as a bottom-justified
    // clipped column (always showing the newest content); scrolling up hands
    // control to a scroll view. The epoch remounts that scroll view so its
    // seeded offset is honored (the runtime ignores seeds on live instances).
    bool chat_stick_bottom = true;
    int chat_scroll_epoch = 0;
    int chat_layout_epoch = 0;      // Bumped when a think toggle changes bubble heights.

    // Speech
    SpeechMode speech_mode = SpeechMode::Synthesis;
    std::string speech_text = "欢迎使用 GGML-Forge 本地语音合成演示。";
    float speech_speed = 1.0f;
    std::string tts_voice_path = resolveProjectPath(kTtsVoiceWav);
    std::string tts_reference_text = kTtsVoiceText;
    std::string tts_reference_language = kTtsVoiceLang;
    eui::Signal<bool> voice_dropdown_open{false};
    std::string audio_path;
    double audio_seconds = 0.0;

    // Speech recognition
    std::string asr_audio_path;
    std::string asr_transcript;
    std::string asr_language = "auto";
    std::string asr_detected_language;
    bool asr_translate = false;

    // Image
    std::string image_prompt = "A quiet futuristic library, warm natural light, cinematic, highly detailed";
    int image_steps = 1;
    std::string image_path;
    int image_width = 0;
    int image_height = 0;

    // Vision analysis
    VisionTask vision_task = VisionTask::Detection;
    std::string vision_model;
    std::string vision_input_path;
    std::string vision_right_path;
    std::string vision_output_path;
    std::string vision_summary;
    float vision_score_threshold = 0.25f;
    float vision_iou_threshold = 0.45f;
};

inline StudioState state;

inline const char* tr(const char* chinese, const char* english) {
    return state.language == UiLanguage::Chinese ? chinese : english;
}

inline std::string tr(const std::string& chinese, const std::string& english) {
    return state.language == UiLanguage::Chinese ? chinese : english;
}

inline std::filesystem::path studioExecutableDirectory() {
#ifdef _WIN32
    std::vector<wchar_t> path(512);
    for (;;) {
        const DWORD length = GetModuleFileNameW(
            nullptr, path.data(), static_cast<DWORD>(path.size()));
        if (length == 0) break;
        if (length < path.size() - 1) {
            return std::filesystem::path(std::wstring(path.data(), length)).parent_path();
        }
        path.resize(path.size() * 2);
    }
#endif
    std::error_code ec;
    return std::filesystem::current_path(ec);
}

// Single source of truth for locating the repository root: the nearest parent
// directory that contains both CMakeLists.txt and models/. Resolved once.
inline const std::filesystem::path& projectRoot() {
    static const std::filesystem::path root = [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path current = fs::current_path(ec);
        const std::vector<fs::path> starts = {current, studioExecutableDirectory()};
        // Development tree: prefer the repository marker so an unrelated
        // models directory in a parent cannot win.
        for (const fs::path& start : starts) {
            for (fs::path base = start; !base.empty(); base = base.parent_path()) {
                if (fs::exists(base / "CMakeLists.txt", ec) && fs::exists(base / "models", ec)) {
                    return base;
                }
                if (base == base.parent_path()) break;
            }
        }
        // Portable release: ui-demo.exe and models/ live under the extracted
        // application directory and there is intentionally no CMakeLists.txt.
        for (const fs::path& start : starts) {
            for (fs::path base = start; !base.empty(); base = base.parent_path()) {
                if (fs::exists(base / "models", ec)) return base;
                if (base == base.parent_path()) break;
            }
        }
        return current;
    }();
    return root;
}

// All path strings in the app are UTF-8 (sources are /utf-8, and every file
// open goes through io::utf8_to_path). path::string() would re-encode through the
// active code page and corrupt non-ASCII names on Windows — u8string() keeps
// the round trip lossless.
inline std::string resolveProjectPath(const std::string& relative) {
    const std::filesystem::path input = io::utf8_to_path(relative);
    if (input.is_absolute()) return io::path_to_utf8(input);
    return io::path_to_utf8(projectRoot() / input);
}

inline std::string outputPath(const std::string& filename) {
    namespace fs = std::filesystem;
    const fs::path directory = projectRoot() / "outputs" / "ui-demo";
    std::error_code ec;
    fs::create_directories(directory, ec);
    return io::path_to_utf8(directory / io::utf8_to_path(filename));
}

inline std::string filenameOnly(const std::string& path) {
    return path.empty() ? std::string{} : io::path_to_utf8(io::utf8_to_path(path).filename());
}

} // namespace app
