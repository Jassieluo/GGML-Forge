add_executable(test_fish_speech
    test_fish_speech.cpp
)

target_include_directories(test_fish_speech PRIVATE
    ${CMAKE_SOURCE_DIR}/src/categories/tts
    ${CMAKE_SOURCE_DIR}/src/categories/tts/providers/fish_speech
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)

target_link_libraries(test_fish_speech PRIVATE
    tts
    fish_speech_models
    forge_audio_io
    forge_audio_dsp
    ggml
    ggml_nn_ext
)

if (MSVC)
    target_compile_options(test_fish_speech PRIVATE /EHsc /utf-8)
else()
    target_compile_options(test_fish_speech PRIVATE -Wall -Wextra)
endif()

add_test(NAME tts.fish_speech_unit COMMAND test_fish_speech)
set_tests_properties(tts.fish_speech_unit PROPERTIES LABELS "tts;fish_speech;category;unit")
