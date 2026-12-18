add_library(ggml_runtime SHARED
    runtime.cpp
)

target_compile_definitions(ggml_runtime PRIVATE GGML_RUNTIME_BUILD_SHARED)
target_compile_definitions(ggml_runtime PUBLIC GGML_RUNTIME_USE_SHARED)
set_target_properties(ggml_runtime PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(ggml_runtime PUBLIC
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    ${CMAKE_SOURCE_DIR}/ggml/include
)

target_link_libraries(ggml_runtime
    PUBLIC ggml ggml_ops_ext
    PRIVATE ggml_ops_ext_cpu
)

if (GGML_CUDA)
    target_link_libraries(ggml_runtime PRIVATE ggml_ops_ext_cuda)
    target_compile_definitions(ggml_runtime PRIVATE GGML_USE_CUDA)
endif()

if (GGML_SYCL)
    target_link_libraries(ggml_runtime PRIVATE ggml_ops_ext_sycl)
    target_compile_definitions(ggml_runtime PRIVATE GGML_USE_SYCL)
endif()

if (MSVC)
    target_compile_options(ggml_runtime PRIVATE /EHsc /utf-8 /W3)
else()
    target_compile_options(ggml_runtime PRIVATE -Wall -Wextra)
endif()

add_library(ggml_runtime_cxx STATIC
    graph.cpp
    executor.cpp
)

set_target_properties(ggml_runtime_cxx PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(ggml_runtime_cxx PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)

target_link_libraries(ggml_runtime_cxx PUBLIC
    ggml_runtime
    ggml_tensor
    ggml_io
)

if (MSVC)
    target_compile_options(ggml_runtime_cxx PRIVATE /EHsc /utf-8 /W3)
else()
    target_compile_options(ggml_runtime_cxx PRIVATE -Wall -Wextra)
endif()
