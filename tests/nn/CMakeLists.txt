set(_nn_includes
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)

foreach(spec IN ITEMS
    "test_nn_context|nn.context"
    "test_nn_execution|nn.execution"
    "test_nn_kv_cache|nn.kv_cache"
    "test_nn_mha|nn.mha"
    "test_nn_blocks|nn.blocks"
    "test_nn_tensor_module|nn.tensor_module"
    "test_quantize_and_workspace|nn.quantize_workspace"
)
    string(REPLACE "|" ";" _parts "${spec}")
    list(GET _parts 0 _target)
    list(GET _parts 1 _ctest)
    forge_add_unit_test(
        TARGET ${_target}
        CTEST_NAME ${_ctest}
        SOURCES ${_target}.cpp
        INCLUDES ${_nn_includes}
        LIBS ggml_nn_ext
        LABELS nn unit
        ENABLE_OPS_BACKENDS
    )
endforeach()

add_dependencies(test_quantize_and_workspace forge-quantize)

forge_add_unit_test(
    TARGET test_nn_loading
    CTEST_NAME nn.loading
    SOURCES test_nn_loading.cpp
    INCLUDES ${_nn_includes}
    LIBS ggml_nn_ext ggml
    LABELS nn unit
)
