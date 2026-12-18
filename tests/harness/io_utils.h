#pragma once

#include "io/fs.h"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

namespace testing {

inline std::vector<std::string> utf8_args(int argc, char** argv) {
    std::vector<std::string> out;
#ifdef _WIN32
    int n_args = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &n_args);
    if (wargv) {
        out.reserve(static_cast<size_t>(n_args));
        for (int i = 0; i < n_args; ++i) {
            const std::wstring w(wargv[i]);
            if (w.empty()) {
                out.emplace_back();
                continue;
            }
            const int bytes = WideCharToMultiByte(
                CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
                nullptr, 0, nullptr, nullptr);
            std::string utf8(static_cast<size_t>(bytes), '\0');
            WideCharToMultiByte(
                CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
                utf8.data(), bytes, nullptr, nullptr);
            out.push_back(std::move(utf8));
        }
        LocalFree(wargv);
        return out;
    }
#endif
    out.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        out.emplace_back(argv[i] ? argv[i] : "");
    }
    return out;
}

inline std::filesystem::path write_text_file(
    const std::filesystem::path& dir, const std::string& name, const std::string& body
) {
    const std::filesystem::path path = dir / io::utf8_to_path(name);
    std::ofstream out(path, std::ios::binary);
    out.write(body.data(), static_cast<std::streamsize>(body.size()));
    return path;
}

inline std::string read_text_file(const std::string& path) {
    std::ifstream in(io::utf8_to_path(path), std::ios::binary);
    if (!in) return {};
    return std::string(
        (std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

template <typename T>
inline std::vector<T> read_bin_file(const std::string& path) {
    std::ifstream in(io::utf8_to_path(path), std::ios::binary | std::ios::ate);
    if (!in) return {};
    const size_t bytes = static_cast<size_t>(in.tellg());
    in.seekg(0);
    std::vector<T> data(bytes / sizeof(T));
    if (bytes > 0) {
        in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes));
    }
    return data;
}

template <typename T>
inline bool write_bin_file(const std::string& path, const std::vector<T>& data) {
    std::ofstream out(io::utf8_to_path(path), std::ios::binary);
    if (!out) return false;
    if (!data.empty()) {
        out.write(
            reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(T)));
    }
    return static_cast<bool>(out);
}

class TempDir {
public:
    explicit TempDir(const std::string& prefix = "forge_test_") {
        static std::atomic<uint64_t> counter{0};
        const auto id = counter.fetch_add(1, std::memory_order_relaxed);
        path_ = std::filesystem::temp_directory_path() / (prefix + std::to_string(id));
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
        std::filesystem::create_directories(path_, ec);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

} // namespace testing
