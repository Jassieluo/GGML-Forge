add_library(moss_tts_nano_models STATIC
    frontend/spm_tokenizer.cpp
    models/audio_tokenizer.cpp
    models/moss_lm.cpp
)

target_include_directories(moss_tts_nano_models PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src/categories/tts
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/categories/tts
    ${CMAKE_SOURCE_DIR}/ggml/include
)

target_link_libraries(moss_tts_nano_models PUBLIC
    ggml
    ggml_nn_ext
    ggml_ops_ext
    ggml_runtime
    domain_audio
    domain_text
)
