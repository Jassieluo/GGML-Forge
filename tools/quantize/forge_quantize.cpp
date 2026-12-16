#include "quant_engine.h"
#include "quant_policy.h"
#include "quant_types.h"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " --input <in.gguf> --output <out.gguf> --type <TARGET> [options]\n"
              << "Options:\n"
              << "  --schema <schema.json>   Model schema emitted by nn-model-schema\n"
              << "  --policy <policy.json>   Quantization policy JSON rules\n"
              << "  --imatrix <imatrix>      Optional importance matrix (.gguf or .json)\n"
              << "  --threads <n>            Worker threads for chunk quantization\n"
              << "  -h, --help               Show this help\n"
              << "Supported types: Q4_K_M, Q5_K_M, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, "
              << "Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, IQ4_XS, MXFP4, BF16, F16, F32\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string input_path;
    std::string output_path;
    std::string target_type;
    std::string schema_path;
    std::string policy_path;
    std::string imatrix_path;
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("Missing value for ") + flag);
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--input" || arg == "-i") {
            input_path = need_val("--input");
        } else if (arg == "--output" || arg == "-o") {
            output_path = need_val("--output");
        } else if (arg == "--type" || arg == "-t") {
            target_type = need_val("--type");
        } else if (arg == "--schema") {
            schema_path = need_val("--schema");
        } else if (arg == "--policy") {
            policy_path = need_val("--policy");
        } else if (arg == "--imatrix") {
            imatrix_path = need_val("--imatrix");
        } else if (arg == "--threads") {
            threads = std::max(1, std::stoi(need_val("--threads")));
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (input_path.empty() || output_path.empty() || target_type.empty()) {
        std::cerr << "Error: --input, --output, and --type are required.\n";
        print_usage(argv[0]);
        return 1;
    }

    const std::string target_upper = quantize::to_upper_ascii(target_type);
    if (!quantize::is_supported_target(target_upper)) {
        std::cerr << "Error: unsupported quantization target: " << target_type << "\n";
        return 1;
    }

    try {
        std::unordered_map<std::string, quantize::SchemaEntry> schema_map;
        const std::unordered_map<std::string, quantize::SchemaEntry>* schema_ptr = nullptr;
        if (!schema_path.empty()) {
            schema_map = quantize::load_schema_file(schema_path);
            schema_ptr = &schema_map;
        }

        quantize::QuantPolicy policy;
        policy.target_name = target_upper;
        if (!policy_path.empty()) {
            policy = quantize::load_policy_file(policy_path, target_upper);
        }

        std::unordered_map<std::string, std::vector<float>> imatrix_map;
        const std::unordered_map<std::string, std::vector<float>>* imatrix_ptr = nullptr;
        if (!imatrix_path.empty()) {
            imatrix_map = quantize::load_imatrix_file(imatrix_path);
            imatrix_ptr = &imatrix_map;
        }

        quantize::quantize_file(
            input_path, output_path, target_upper, schema_ptr, policy, imatrix_ptr, threads);
        ggml_quantize_free();
        return 0;
    } catch (const std::exception& ex) {
        ggml_quantize_free();
        std::cerr << "forge-quantize error: " << ex.what() << "\n";
        return 1;
    }
}
