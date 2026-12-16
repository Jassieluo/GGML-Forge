add_library(qwen3_tts_models STATIC
    frontend/bpe_tokenizer.cpp
    models/speaker_encoder.cpp
    models/talker.cpp
    models/speech_tokenizer.cpp
)

target_include_directories(qwen3_tts_models PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src/categories/tts
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/categories/tts
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/ggml/src
)

target_link_libraries(qwen3_tts_models PUBLIC
    ggml
    ggml_nn_ext
    forge_audio_dsp
)
