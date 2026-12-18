#include "io/fs.h"

#include <fstream>

namespace io {

namespace {

template <typename Container>
bool read_stream_contents(
    const std::filesystem::path& path,
    std::string_view display_path,
    Container& out,
    std::string* error
) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        if (error) {
            *error = "failed to open file: " + std::string(display_path);
        }
        return false;
    }
    const std::streampos end_pos = in.tellg();
    if (end_pos < 0) {
        if (error) {
            *error = "failed to determine file size: " + std::string(display_path);
        }
        return false;
    }
    const size_t size = static_cast<size_t>(end_pos);
    in.seekg(0, std::ios::beg);
    out.resize(size);
    if (size > 0 && !in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(size))) {
        if (error) {
            *error = "failed to read file: " + std::string(display_path);
        }
        out.clear();
        return false;
    }
    return true;
}

} // namespace

bool read_path_bytes(
    const std::filesystem::path& path,
    std::vector<uint8_t>& out,
    std::string* error
) {
    return read_stream_contents(path, path_to_utf8(path), out, error);
}

bool read_file_bytes(
    std::string_view utf8_path,
    std::vector<uint8_t>& out,
    std::string* error
) {
    return read_stream_contents(utf8_to_path(utf8_path), utf8_path, out, error);
}

bool read_path_text(
    const std::filesystem::path& path,
    std::string& out,
    std::string* error
) {
    return read_stream_contents(path, path_to_utf8(path), out, error);
}

bool read_file_text(
    std::string_view utf8_path,
    std::string& out,
    std::string* error
) {
    return read_stream_contents(utf8_to_path(utf8_path), utf8_path, out, error);
}

bool write_path_bytes(
    const std::filesystem::path& path,
    const void* data,
    size_t nbytes,
    std::string* error
) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        if (error) {
            *error = "failed to open output file: " + path_to_utf8(path);
        }
        return false;
    }
    if (nbytes > 0 && !out.write(static_cast<const char*>(data), static_cast<std::streamsize>(nbytes))) {
        if (error) {
            *error = "failed to write output file: " + path_to_utf8(path);
        }
        return false;
    }
    return true;
}

bool write_file_bytes(
    std::string_view utf8_path,
    const void* data,
    size_t nbytes,
    std::string* error
) {
    return write_path_bytes(utf8_to_path(utf8_path), data, nbytes, error);
}

} // namespace io
