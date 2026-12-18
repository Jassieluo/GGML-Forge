#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace io {

inline std::filesystem::path utf8_to_path(std::string_view utf8_str) {
    const std::u8string_view u8(
        reinterpret_cast<const char8_t*>(utf8_str.data()), utf8_str.size());
    return std::filesystem::path(u8);
}

inline std::string path_to_utf8(const std::filesystem::path& path) {
    const std::u8string u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

inline std::string generic_path_to_utf8(const std::filesystem::path& path) {
    const std::u8string u8 = path.generic_u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

bool read_path_bytes(
    const std::filesystem::path& path,
    std::vector<uint8_t>& out,
    std::string* error = nullptr);

bool read_file_bytes(
    std::string_view utf8_path,
    std::vector<uint8_t>& out,
    std::string* error = nullptr);

bool read_path_text(
    const std::filesystem::path& path,
    std::string& out,
    std::string* error = nullptr);

bool read_file_text(
    std::string_view utf8_path,
    std::string& out,
    std::string* error = nullptr);

bool write_path_bytes(
    const std::filesystem::path& path,
    const void* data,
    size_t nbytes,
    std::string* error = nullptr);

bool write_file_bytes(
    std::string_view utf8_path,
    const void* data,
    size_t nbytes,
    std::string* error = nullptr);

} // namespace io
