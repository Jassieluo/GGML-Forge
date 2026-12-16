add_executable(test_voxcpm2
    test_voxcpm2.cpp
)

target_include_directories(test_voxcpm2 PRIVATE
    ${CMAKE_SOURCE_DIR}/src/categories/tts
    ${CMAKE_SOURCE_DIR}/src/categories/tts/providers/voxcpm2
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)

target_link_libraries(test_voxcpm2 PRIVATE
    tts
    voxcpm2_models
    forge_audio_io
    forge_audio_dsp
    ggml
    ggml_nn_ext
)

if (MSVC)
    target_compile_options(test_voxcpm2 PRIVATE /EHsc /utf-8)
else()
    target_compile_options(test_voxcpm2 PRIVATE -Wall -Wextra)
endif()

add_test(NAME tts.voxcpm2_unit COMMAND test_voxcpm2)
set_tests_properties(tts.voxcpm2_unit PROPERTIES LABELS "tts;voxcpm2;category;unit")
