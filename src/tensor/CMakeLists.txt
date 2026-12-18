# src/tensor/CMakeLists.txt

add_library(ggml_tensor STATIC
    layout.cpp
    context.cpp
    tensor.cpp
)

set_target_properties(ggml_tensor PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(ggml_tensor PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)

target_link_libraries(ggml_tensor PUBLIC
    ggml
    ggml_ops_ext
)

if (MSVC)
    target_compile_options(ggml_tensor PRIVATE /EHsc /utf-8 /W3)
else()
    target_compile_options(ggml_tensor PRIVATE -Wall -Wextra)
endif()
