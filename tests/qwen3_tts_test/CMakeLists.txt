add_executable(test_qwen3_tts
    test_qwen3_tts.cpp
)

target_include_directories(test_qwen3_tts PRIVATE
    ${CMAKE_SOURCE_DIR}/src/categories/tts
    ${CMAKE_SOURCE_DIR}/src/categories/tts/providers/qwen3_tts
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)

target_link_libraries(test_qwen3_tts PRIVATE
    tts
    qwen3_tts_models
    forge_audio_io
    forge_audio_dsp
    ggml
    ggml_nn_ext
)

if (MSVC)
    target_compile_options(test_qwen3_tts PRIVATE /EHsc /utf-8)
else()
    target_compile_options(test_qwen3_tts PRIVATE -Wall -Wextra)
endif()

add_test(NAME tts.qwen3_tts_unit COMMAND test_qwen3_tts)
set_tests_properties(tts.qwen3_tts_unit PROPERTIES LABELS "tts;qwen3_tts;category;unit")
