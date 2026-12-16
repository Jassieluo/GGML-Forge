add_executable(forge-quantize
    forge_quantize.cpp
    gguf_metadata.cpp
    quant_engine.cpp
    quant_policy.cpp
)
target_link_libraries(forge-quantize PRIVATE ggml_nn_ext)
target_include_directories(forge-quantize PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src/categories/llm/providers/llama_cpp/llama.cpp/vendor
)

if (MSVC)
    target_compile_options(forge-quantize PRIVATE /EHsc /utf-8 /W3)
else()
    target_compile_options(forge-quantize PRIVATE -Wall -Wextra)
endif()
