add_library(fish_speech_models STATIC
    frontend/fish_tokenizer.cpp
    models/dual_ar.cpp
    models/dac_codec.cpp
)

target_include_directories(fish_speech_models PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src/categories/tts
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/categories/tts
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/ggml/src
)

target_link_libraries(fish_speech_models PUBLIC
    ggml
    ggml_nn_ext
    forge_audio_dsp
)
