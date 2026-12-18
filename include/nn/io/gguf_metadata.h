#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct gguf_context;

namespace nn::io {

bool read_u32(const gguf_context* gctx, const char* key, uint32_t& out);
bool read_u32(const gguf_context* gctx, const char* key, int& out);
bool read_i32(const gguf_context* gctx, const char* key, int32_t& out);
bool read_f32(const gguf_context* gctx, const char* key, float& out);
bool read_bool(const gguf_context* gctx, const char* key, bool& out);
bool read_str(const gguf_context* gctx, const char* key, std::string& out);
bool read_str_array(const gguf_context* gctx, const char* key, std::vector<std::string>& out);
bool read_i32_array(const gguf_context* gctx, const char* key, std::vector<int32_t>& out);

} // namespace nn::io
