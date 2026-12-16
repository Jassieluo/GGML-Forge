add_executable(test_indextts
    test_indextts.cpp
)

target_include_directories(test_indextts PRIVATE
    ${CMAKE_SOURCE_DIR}/src/categories/tts
    ${CMAKE_SOURCE_DIR}/src/categories/tts/providers/indextts
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)

target_link_libraries(test_indextts PRIVATE
    tts
    indextts_models
    forge_audio_io
    forge_audio_dsp
    ggml
    ggml_nn_ext
    ggml_ops_ext
    ggml_ops_ext_cpu
)

if (GGML_CUDA)
    target_link_libraries(test_indextts PRIVATE ggml_ops_ext_cuda)
    target_compile_definitions(test_indextts PRIVATE INDEXTTS_TEST_CUDA=1)
endif()

if (GGML_SYCL)
    target_link_libraries(test_indextts PRIVATE ggml_ops_ext_sycl)
    target_compile_definitions(test_indextts PRIVATE INDEXTTS_TEST_SYCL=1)
endif()

if (MSVC)
    target_compile_options(test_indextts PRIVATE /EHsc /utf-8)
else()
    target_compile_options(test_indextts PRIVATE -Wall -Wextra)
endif()

add_test(NAME tts.indextts_unit COMMAND test_indextts)
set_tests_properties(tts.indextts_unit PROPERTIES LABELS "tts;indextts;category;unit")
