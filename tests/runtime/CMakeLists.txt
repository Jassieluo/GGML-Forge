forge_add_unit_test(
    TARGET test_tensor_runtime_graph
    CTEST_NAME runtime.tensor_graph
    SOURCES test_tensor_runtime_graph.cpp
    INCLUDES
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/ggml/include
    LIBS ggml_runtime_cxx
    LABELS runtime unit
    ENABLE_OPS_BACKENDS
)
