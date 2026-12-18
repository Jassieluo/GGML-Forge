#pragma once

#include "pages/state.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace app {

enum class ModelKind { Llm, Tts, Asr, ImageGeneration, Vision };

struct ModelEntry {
    ModelKind kind = ModelKind::Llm;
    VisionTask vision_task = VisionTask::Classification;
    std::string name;
    std::string path;
    std::string mmproj_path;
    std::string detail;
    std::uintmax_t bytes = 0;
};

class ModelCatalog {
public:
    const std::vector<ModelEntry>& entries() const { return entries_; }

    std::vector<const ModelEntry*> models(ModelKind kind) const {
        std::vector<const ModelEntry*> result;
        for (const auto& entry : entries_) if (entry.kind == kind) result.push_back(&entry);
        return result;
    }

    std::vector<const ModelEntry*> visionModels(VisionTask task) const {
        std::vector<const ModelEntry*> result;
        for (const auto& entry : entries_) {
            if (entry.kind == ModelKind::Vision && entry.vision_task == task) result.push_back(&entry);
        }
        return result;
    }

    const ModelEntry* find(const std::string& path) const {
        for (const auto& entry : entries_) if (entry.path == path) return &entry;
        return nullptr;
    }

    static ModelCatalog scan() {
        ModelCatalog catalog;
        catalog.scanTree(projectRoot() / "models");
        catalog.attachLlmProjectors();
        std::sort(catalog.entries_.begin(), catalog.entries_.end(),
                  [](const ModelEntry& a, const ModelEntry& b) {
                      if (a.kind != b.kind) return a.kind < b.kind;
                      if (a.vision_task != b.vision_task) return a.vision_task < b.vision_task;
                      return a.name < b.name;
                  });
        return catalog;
    }

private:
    void attachLlmProjectors() {
        for (auto& entry : entries_) {
            if (entry.kind != ModelKind::Llm) continue;
            const std::filesystem::path directory = io::utf8_to_path(entry.path).parent_path();
            std::error_code ec;
            for (std::filesystem::directory_iterator it(directory, ec), end;
                 it != end && !ec; it.increment(ec)) {
                if (!it->is_regular_file(ec)) continue;
                const std::string name = lower(io::path_to_utf8(it->path().filename()));
                const std::string ext = lower(io::path_to_utf8(it->path().extension()));
                if (ext == ".gguf" && name.find("mmproj") != std::string::npos) {
                    entry.mmproj_path = io::path_to_utf8(it->path());
                    entry.detail += " · Vision";
                    break;
                }
            }
        }
    }

    static std::string lower(std::string value) {
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return value;
    }

    static std::string sizeLabel(std::uintmax_t bytes) {
        const double mb = static_cast<double>(bytes) / (1024.0 * 1024.0);
        char buffer[32]{};
        if (mb >= 1024.0) std::snprintf(buffer, sizeof(buffer), "%.1f GB", mb / 1024.0);
        else std::snprintf(buffer, sizeof(buffer), "%.0f MB", mb);
        return buffer;
    }

    void add(ModelKind kind, const std::filesystem::directory_entry& file,
             VisionTask task = VisionTask::Classification) {
        ModelEntry entry;
        entry.kind = kind;
        entry.vision_task = task;
        entry.name = io::path_to_utf8(file.path().stem());
        entry.path = io::path_to_utf8(file.path());
        std::error_code ec;
        entry.bytes = file.file_size(ec);
        entry.detail = sizeLabel(entry.bytes);
        entries_.push_back(std::move(entry));
    }

    void scanTree(const std::filesystem::path& root) {
        std::error_code ec;
        if (!std::filesystem::exists(root, ec)) return;
        for (std::filesystem::recursive_directory_iterator it(root, ec), end;
             it != end && !ec; it.increment(ec)) {
            if (!it->is_regular_file(ec)) continue;
            const std::string path = lower(io::generic_path_to_utf8(it->path()));
            const std::string name = lower(io::path_to_utf8(it->path().filename()));
            const std::string ext = lower(io::path_to_utf8(it->path().extension()));
            if (path.find("/.cache/") != std::string::npos || name.find("f16") != std::string::npos) continue;

            if (path.find("/llm/") != std::string::npos && ext == ".gguf" &&
                name.find("q4") != std::string::npos && name.find("mmproj") == std::string::npos) {
                add(ModelKind::Llm, *it);
            } else if (path.find("/tts/") != std::string::npos && ext == ".json" &&
                       name.find("q4") != std::string::npos) {
                add(ModelKind::Tts, *it);
            } else if (path.find("/asr/") != std::string::npos && ext == ".bin" &&
                       name.find("q4") != std::string::npos) {
                add(ModelKind::Asr, *it);
            } else if (path.find("/visual_generation/") != std::string::npos &&
                       ext == ".gguf" && name.find("q4") != std::string::npos) {
                add(ModelKind::ImageGeneration, *it);
            } else if (path.find("/visual_perception/") != std::string::npos && ext == ".gguf" &&
                       name.find("q4") != std::string::npos) {
                if (path.find("image_classification") != std::string::npos) {
                    add(ModelKind::Vision, *it, VisionTask::Classification);
                } else if (path.find("semantic_segmentation") != std::string::npos) {
                    add(ModelKind::Vision, *it, VisionTask::SemanticSegmentation);
                } else if (path.find("depth_estimation") != std::string::npos) {
                    add(ModelKind::Vision, *it,
                        name.find("stereo") != std::string::npos ? VisionTask::StereoDepth
                                                                : VisionTask::MonocularDepth);
                } else if (path.find("instance_perception") != std::string::npos) {
                    const VisionTask task = name.find("-seg") != std::string::npos ? VisionTask::InstanceSegmentation
                                          : name.find("-pose") != std::string::npos ? VisionTask::Pose
                                          : name.find("-obb") != std::string::npos ? VisionTask::Obb
                                                                                  : VisionTask::Detection;
                    add(ModelKind::Vision, *it, task);
                }
            }
        }
    }

    std::vector<ModelEntry> entries_;
};

inline const ModelCatalog& modelCatalog() {
    static const ModelCatalog value = ModelCatalog::scan();
    return value;
}

inline std::string firstModel(ModelKind kind) {
    const auto items = modelCatalog().models(kind);
    if (kind == ModelKind::Tts) {
        for (const ModelEntry* item : items) {
            if (item->name == "v2-q4") return item->path;
        }
    }
    return items.empty() ? std::string{} : items.front()->path;
}

struct VoiceEntry {
    std::string name;
    std::string path;
    std::string text;
    std::string language = "zh";
};

// The bundled Doubao references include verified transcripts. Imported WAVs
// use the editable transcript field on the speech page instead.
inline const std::vector<VoiceEntry>& voiceCatalog() {
    static const std::vector<VoiceEntry> voices = [] {
        const std::filesystem::path base = projectRoot() /
            "models/tts/gpt_sovits/voices/doubao/audios";
        const struct { const char* name; const char* text; } presets[] = {
            {"兴奋", "太棒啦！我们做到了！付出全都有回报，太激动了！"},
            {"安慰", "别难过啦，谁都会受挫，我会一直陪着你的。"},
            {"平静", "凡事顺其自然，放平心态，好好生活就够了。"},
            {"抱歉", "是我考虑不周连累了你，实在对不起。"},
            {"遗憾", "就差一步没能如愿，可惜再也没有重来的机会了。"},
            {"鼓励", "你很优秀，别轻易放弃，坚持下去一定会有收获。"},
        };
        std::vector<VoiceEntry> result;
        std::error_code ec;
        for (const auto& preset : presets) {
            const std::filesystem::path path = base / io::utf8_to_path(std::string(preset.name) + ".wav");
            if (std::filesystem::exists(path, ec)) {
                result.push_back({std::string("豆包 · ") + preset.name,
                                  io::path_to_utf8(path), preset.text, "zh"});
            }
        }
        return result;
    }();
    return voices;
}

inline std::string firstVisionModel(VisionTask task) {
    const auto items = modelCatalog().visionModels(task);
    return items.empty() ? std::string{} : items.front()->path;
}

} // namespace app
