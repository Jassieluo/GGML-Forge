project(test_ops C CXX)

set(_ops_common_includes
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/include
)

set(_ops_simple_tests
    # core
    "test_ops|core/test_ops.cpp"
    "test_ops_architecture|core/test_ops_architecture.cpp"
    "test_ops_concurrency|core/test_ops_concurrency.cpp"
    "test_ops_foundation|core/test_ops_foundation.cpp"
    "test_new_virt_ops|core/test_new_virt_ops.cpp"
    # conv_pool
    "test_conv_nd|conv_pool/test_conv_nd.cpp"
    "test_ops_quantized_conv|conv_pool/test_ops_quantized_conv.cpp"
    "test_pool_nd|conv_pool/test_pool_nd.cpp"
    "test_adaptive_pool_nd|conv_pool/test_adaptive_pool_nd.cpp"
    "test_pad_nd|conv_pool/test_pad_nd.cpp"
    "test_resize_nd|conv_pool/test_resize_nd.cpp"
    "test_grid_sample|conv_pool/test_grid_sample.cpp"
    # norm_act
    "test_layer_norm|norm_act/test_layer_norm.cpp"
    "test_instance_norm|norm_act/test_instance_norm.cpp"
    "test_ada_ln_op|norm_act/test_ada_ln_op.cpp"
    "test_glu|norm_act/test_glu.cpp"
    "test_gated_activation|norm_act/test_gated_activation.cpp"
    "test_snake_op|norm_act/test_snake_op.cpp"
    "test_alias_free_activation|norm_act/test_alias_free_activation.cpp"
    # attention_seq
    "test_attention_streaming|attention_seq/test_attention_streaming.cpp"
    "test_kv_cache_update|attention_seq/test_kv_cache_update.cpp"
    "test_relative_pe|attention_seq/test_relative_pe.cpp"
    "test_embedding|attention_seq/test_embedding.cpp"
    "test_reduce_nd|attention_seq/test_reduce_nd.cpp"
    "test_selection|attention_seq/test_selection.cpp"
)

set(_ops_dev_targets)

foreach(entry IN LISTS _ops_simple_tests)
    string(REPLACE "|" ";" _parts "${entry}")
    list(GET _parts 0 _target)
    list(GET _parts 1 _src)
    forge_add_unit_test(
        TARGET ${_target}
        CTEST_NAME ops.${_target}
        SOURCES ${_src}
        INCLUDES ${_ops_common_includes}
        LABELS ops unit
        ENABLE_OPS_BACKENDS
        ENABLE_SYCL_COMPILE
    )
    list(APPEND _ops_dev_targets ${_target})
endforeach()

# Needs internal ggml headers (ggml-ops-ext-bridge.h / ggml-common.h / ggml-quants.h).
target_include_directories(test_ops_architecture PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
target_include_directories(test_kv_cache_update PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)

# Multi-suite parameterized ops tests
forge_add_unit_test(
    TARGET test_spectral
    SOURCES spectral/test_spectral.cpp
    INCLUDES ${_ops_common_includes}
    ENABLE_OPS_BACKENDS
    ENABLE_SYCL_COMPILE
    NO_CTEST
)
foreach(spectral_suite IN ITEMS fft stft istft cabs)
    forge_register_ctest(
        NAME ops.${spectral_suite}
        COMMAND test_spectral ${spectral_suite}
        LABELS ops unit spectral
    )
endforeach()

forge_add_unit_test(
    TARGET test_length_regulate
    CTEST_NAME ops.length_regulate
    SOURCES attention_seq/test_length_regulate.cpp
    INCLUDES ${_ops_common_includes}
    LABELS ops unit sequence
    ENABLE_OPS_BACKENDS
    ENABLE_SYCL_COMPILE
)

forge_add_unit_test(
    TARGET test_recurrent
    SOURCES attention_seq/test_recurrent.cpp
    INCLUDES ${_ops_common_includes}
    ENABLE_OPS_BACKENDS
    ENABLE_SYCL_COMPILE
    NO_CTEST
)
foreach(recurrent_suite IN ITEMS gru lstm)
    forge_register_ctest(
        NAME ops.${recurrent_suite}
        COMMAND test_recurrent ${recurrent_suite}
        LABELS ops unit recurrent
    )
endforeach()

list(APPEND _ops_dev_targets test_spectral test_length_regulate test_recurrent)

# Manual microbenchmarks (built, not registered with CTest)
forge_add_unit_test(
    TARGET benchmark_attention
    SOURCES benchmarks/benchmark_attention.cpp
    INCLUDES ${_ops_common_includes}
    ENABLE_OPS_BACKENDS
    ENABLE_SYCL_COMPILE
    NO_CTEST
)
forge_add_unit_test(
    TARGET benchmark_snake
    SOURCES benchmarks/benchmark_snake.cpp
    INCLUDES ${_ops_common_includes}
    ENABLE_OPS_BACKENDS
    ENABLE_SYCL_COMPILE
    NO_CTEST
)
forge_add_unit_test(
    TARGET benchmark_dispatch
    SOURCES benchmarks/benchmark_dispatch.cpp
    INCLUDES ${_ops_common_includes}
    ENABLE_OPS_BACKENDS
    ENABLE_SYCL_COMPILE
    NO_CTEST
)
forge_add_unit_test(
    TARGET benchmark_core_ops
    SOURCES benchmarks/benchmark_core_ops.cpp
    INCLUDES ${_ops_common_includes}
    ENABLE_OPS_BACKENDS
    ENABLE_SYCL_COMPILE
    NO_CTEST
)

# Focused development target for Forge-owned operators (used by *-ops-dev preset).
add_custom_target(forge-ops-dev DEPENDS ${_ops_dev_targets})
