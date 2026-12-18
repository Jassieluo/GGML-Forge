# src/io/CMakeLists.txt

add_library(ggml_io STATIC
    fs.cpp
    gguf_metadata.cpp
    gguf_source.cpp
    state_dict.cpp
    model_schema.cpp
    load.cpp
)

set_target_properties(ggml_io PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(ggml_io PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)

target_link_libraries(ggml_io PUBLIC
    ggml_tensor
    ggml_ops_ext
    ggml
)

if (MSVC)
    target_compile_options(ggml_io PRIVATE /EHsc /utf-8 /W3)
else()
    target_compile_options(ggml_io PRIVATE -Wall -Wextra)
endif()
