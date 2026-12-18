#ifdef FORGE_SCHEMA_HAS_TTS
#include "providers/gpt_sovits/models/bert/bert.h"
#include "providers/gpt_sovits/models/g2p_en/g2p_en.h"
#include "providers/gpt_sovits/models/g2pw/g2pw.h"
#include "providers/gpt_sovits/models/hubert/hubert.h"
#include "providers/gpt_sovits/models/speaker_encoder/eres2net_v2.h"
#include "providers/gpt_sovits/models/t2s/gpt_t2s.h"
#include "providers/gpt_sovits/models/vits/vits.h"
#include "providers/qwen3_tts/models/speech_tokenizer.h"
#include "providers/qwen3_tts/models/talker.h"
#include "providers/voxcpm2/models/audio_vae_v2.h"
#include "providers/voxcpm2/models/voxcpm2_lm.h"
#include "providers/fish_speech/models/dac_codec.h"
#include "providers/fish_speech/models/dual_ar.h"
#include "providers/indextts/models/bigvgan.h"
#include "providers/indextts/models/campplus.h"
#include "providers/indextts/models/s2mel.h"
#include "providers/indextts/models/semantic_codec.h"
#include "providers/indextts/models/unified_voice.h"
#include "providers/indextts/models/w2v_bert.h"
#include "providers/moss_tts_nano/models/audio_tokenizer.h"
#include "providers/moss_tts_nano/models/moss_lm.h"
#include "providers/kokoro/models/kokoro_model.h"
#endif
#ifdef FORGE_SCHEMA_HAS_YOLO
#include "providers/yolo/v8/instance_model.h"
#include "providers/yolo/v8/classification_model.h"
#endif
#ifdef FORGE_SCHEMA_HAS_LRASPP
#include "providers/lraspp/model.h"
#endif
#ifdef FORGE_SCHEMA_HAS_FASTDEPTH
#include "providers/fastdepth/model.h"
#include "providers/stereonet/model.h"
#endif

#include <array>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

int positive_int(const char* value, const char* name) {
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (!value[0] || !end || *end != '\0' || parsed <= 0 || parsed > 1000000) {
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
    return static_cast<int>(parsed);
}

template <size_t Size>
std::array<int, Size> positive_csv(const char* value, const char* name, bool allow_zero) {
    std::array<int, Size> output{};
    std::istringstream stream(value);
    std::string item;
    size_t index = 0;
    while (std::getline(stream, item, ',')) {
        if (index >= Size) throw std::invalid_argument(std::string(name) + " has too many values");
        char* end = nullptr;
        const long parsed = std::strtol(item.c_str(), &end, 10);
        if (item.empty() || !end || *end != '\0' || parsed < (allow_zero ? 0 : 1) ||
            parsed > 1000000) {
            throw std::invalid_argument(std::string(name) + " contains an invalid value");
        }
        output[index++] = static_cast<int>(parsed);
    }
    if (index != Size) throw std::invalid_argument(std::string(name) + " has the wrong value count");
    return output;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::invalid_argument("usage: nn-model-schema <architecture> [topology]");
        const std::string architecture = argv[1];
#ifdef FORGE_SCHEMA_HAS_TTS
        if (architecture == "bert") {
            if (argc != 2) throw std::invalid_argument("bert schema takes no topology arguments");
            gpt_sovits::BertModel model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "g2p_en") {
            if (argc != 2) throw std::invalid_argument("g2p_en schema takes no topology arguments");
            gpt_sovits::G2pEnModel model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "g2pw") {
            if (argc != 2) throw std::invalid_argument("g2pw schema takes no topology arguments");
            gpt_sovits::G2pWModel model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "hubert") {
            if (argc != 2) throw std::invalid_argument("hubert schema takes no topology arguments");
            gpt_sovits::HubertModel model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "speaker_encoder") {
            if (argc != 2) throw std::invalid_argument("speaker_encoder schema takes no topology arguments");
            gpt_sovits::ERes2NetV2 model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "t2s") {
            if (argc != 5) throw std::invalid_argument("t2s schema requires: layers heads hidden_dim");
            const int layers = positive_int(argv[2], "layers");
            const int heads = positive_int(argv[3], "heads");
            const int hidden = positive_int(argv[4], "hidden_dim");
            if (hidden % heads != 0) throw std::invalid_argument("hidden_dim must be divisible by heads");
            gpt_sovits::T2SModel model;
            model.decoder.reset(layers, heads, hidden / heads, nn::ActivationType::RELU, 1e-5f);
            model.apply_sensitivity();
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "vits") {
            if (argc != 3) throw std::invalid_argument("vits schema requires an exact version");
            std::unique_ptr<gpt_sovits::VITSModel> model =
                gpt_sovits::VITSModel::create_for_version(argv[2]);
            if (!model) throw std::invalid_argument("unsupported VITS version");
            std::cout << model->schema().to_json() << '\n'; return 0;
        }
        if (architecture == "qwen3_tts_talker") {
            qwen3_tts::Qwen3TTSTalkerConfig cfg;
            if (argc >= 3) cfg.talker_num_layers = positive_int(argv[2], "layers");
            if (argc >= 4) cfg.talker_hidden_size = positive_int(argv[3], "hidden_size");
            if (argc >= 5) cfg.has_speaker_encoder = (std::string(argv[4]) != "0" && std::string(argv[4]) != "false");
            if (argc >= 6) cfg.cp_hidden_size = positive_int(argv[5], "cp_hidden_size");
            if (argc > 6) throw std::invalid_argument("qwen3_tts_talker schema accepts up to 4 args: [layers] [hidden_size] [has_speaker_encoder] [cp_hidden_size]");
            qwen3_tts::Qwen3TTSTalkerModel model(cfg);
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "qwen3_tts_tokenizer") {
            if (argc != 2) throw std::invalid_argument("qwen3_tts_tokenizer schema takes no topology arguments");
            qwen3_tts::Qwen3TTSSpeechTokenizer12Hz model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "voxcpm2_lm") {
            voxcpm2::VoxCPM2LMConfig cfg;
            if (argc >= 3) cfg.num_layers = positive_int(argv[2], "layers");
            if (argc >= 4) cfg.residual_num_layers = positive_int(argv[3], "residual_layers");
            if (argc >= 5) cfg.enc_num_layers = positive_int(argv[4], "enc_layers");
            if (argc >= 6) cfg.dit_num_layers = positive_int(argv[5], "dit_layers");
            if (argc > 6) throw std::invalid_argument("voxcpm2_lm schema accepts up to 4 args: [layers] [residual_layers] [enc_layers] [dit_layers]");
            voxcpm2::VoxCPM2LMModel model(cfg);
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "voxcpm2_audio_vae") {
            if (argc != 2) throw std::invalid_argument("voxcpm2_audio_vae schema takes no topology arguments");
            voxcpm2::AudioVAEV2 model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "fish_speech_dual_ar") {
            fish_speech::DualARConfig cfg;
            if (argc >= 3) cfg.n_layer = positive_int(argv[2], "n_layer");
            if (argc >= 4) cfg.n_fast_layer = positive_int(argv[3], "n_fast_layer");
            if (argc >= 5) cfg.n_head = positive_int(argv[4], "n_head");
            if (argc >= 6) cfg.n_kv_heads = positive_int(argv[5], "n_kv_heads");
            if (argc > 6) throw std::invalid_argument("fish_speech_dual_ar accepts up to 4 args: [n_layer] [n_fast_layer] [n_head] [n_kv_heads]");
            fish_speech::DualARModel model(cfg);
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "fish_speech_dac") {
            if (argc != 2) throw std::invalid_argument("fish_speech_dac schema takes no topology arguments");
            fish_speech::DACCodec model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "indextts_w2v_bert") {
            indextts::IndexW2VBertModel model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "indextts_campplus") {
            indextts::IndexCAMPPlusModel model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "indextts_gpt") {
            indextts::IndexUnifiedVoiceModel model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "indextts_codec") {
            indextts::IndexSemanticCodecModel model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "indextts_s2mel") {
            indextts::IndexS2MelModel model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "indextts_bigvgan") {
            indextts::IndexBigVGANModel model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "moss_tts_nano_lm") {
            moss_tts_nano::MossTTSNanoLM model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "moss_audio_tokenizer_nano") {
            moss_tts_nano::MossAudioTokenizerModel model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "kokoro_82m") {
            kokoro::KokoroModel model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
#endif
#ifdef FORGE_SCHEMA_HAS_YOLO
        if (architecture == "yolo_v8_cls") {
            if (argc != 7) {
                throw std::invalid_argument(
                    "yolo_v8_cls schema requires: classes head_channels "
                    "out_channels_csv hidden_channels_csv repeats_csv");
            }
            visual_perception::yolo::v8::classification::Config config;
            config.class_count = positive_int(argv[2], "classes");
            config.head_channels = positive_int(argv[3], "head_channels");
            config.out_channels = positive_csv<10>(argv[4], "out_channels", true);
            config.hidden_channels = positive_csv<10>(argv[5], "hidden_channels", true);
            config.repeats = positive_csv<10>(argv[6], "repeats", true);
            if (!config.valid()) throw std::invalid_argument("invalid yolo_v8_cls topology");
            visual_perception::yolo::v8::classification::Model model(config);
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "yolo_v8" || architecture == "yolo_v8_seg" ||
            architecture == "yolo_v8_pose" || architecture == "yolo_v8_obb") {
            const bool segmentation = architecture == "yolo_v8_seg";
            const bool pose = architecture == "yolo_v8_pose";
            const bool oriented = architecture == "yolo_v8_obb";
            const int expected_arguments = segmentation || pose ? 12 : (oriented ? 11 : 9);
            if (argc != expected_arguments) {
                throw std::invalid_argument(
                    "yolo_v8 schema requires: classes reg_max box_channels class_channels "
                    "out_channels_csv hidden_channels_csv repeats_csv"
                    " [mask_count mask_channels prototype_channels | "
                    "keypoint_count keypoint_dimensions keypoint_channels | "
                    "angle_count angle_channels]");
            }
            visual_perception::yolo::v8::Config config;
            config.class_count = positive_int(argv[2], "classes");
            config.reg_max = positive_int(argv[3], "reg_max");
            config.detect_box_channels = positive_int(argv[4], "box_channels");
            config.detect_class_channels = positive_int(argv[5], "class_channels");
            config.out_channels = positive_csv<23>(argv[6], "out_channels", true);
            config.hidden_channels = positive_csv<23>(argv[7], "hidden_channels", true);
            config.repeats = positive_csv<23>(argv[8], "repeats", true);
            if (segmentation) {
                config.task = visual_perception::yolo::v8::Task::instance_segmentation;
                config.mask_count = positive_int(argv[9], "mask_count");
                config.mask_channels = positive_int(argv[10], "mask_channels");
                config.prototype_channels = positive_int(argv[11], "prototype_channels");
            } else if (pose) {
                config.task = visual_perception::yolo::v8::Task::pose;
                config.keypoint_count = positive_int(argv[9], "keypoint_count");
                config.keypoint_dimensions = positive_int(argv[10], "keypoint_dimensions");
                config.keypoint_channels = positive_int(argv[11], "keypoint_channels");
            } else if (oriented) {
                config.task = visual_perception::yolo::v8::Task::oriented_detection;
                config.angle_count = positive_int(argv[9], "angle_count");
                config.angle_channels = positive_int(argv[10], "angle_channels");
            }
            if (!config.valid()) throw std::invalid_argument("invalid yolo_v8 topology");
            visual_perception::yolo::v8::Model model(config);
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
#endif
#ifdef FORGE_SCHEMA_HAS_LRASPP
        if (architecture == "lraspp_mobilenet_v3_large") {
            if (argc != 2) throw std::invalid_argument("LR-ASPP schema takes no topology arguments");
            visual_perception::segmentation::lraspp::Model model(21);
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
#endif
#ifdef FORGE_SCHEMA_HAS_FASTDEPTH
        if (architecture == "fastdepth_mobilenet_v1") {
            if (argc != 2) throw std::invalid_argument("FastDepth schema takes no topology arguments");
            visual_perception::depth::fastdepth::Model model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
        if (architecture == "stereonet") {
            if (argc != 2) throw std::invalid_argument("StereoNet schema takes no topology arguments");
            visual_perception::depth::stereonet::Model model;
            std::cout << model.schema().to_json() << '\n'; return 0;
        }
#endif
        throw std::invalid_argument("unsupported architecture: " + architecture);
    } catch (const std::exception& error) {
        std::cerr << "nn-model-schema: " << error.what() << '\n';
        return 2;
    }
}
