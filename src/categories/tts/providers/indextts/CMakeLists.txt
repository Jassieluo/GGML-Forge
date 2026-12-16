add_library(indextts_models STATIC
    frontend/tiktoken_tokenizer.cpp
    frontend/audio_features.cpp
    models/w2v_bert.cpp
    models/campplus.cpp
    models/unified_voice.cpp
    models/semantic_codec.cpp
    models/s2mel.cpp
    models/bigvgan.cpp
)

target_include_directories(indextts_models PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src/categories/tts
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/categories/tts
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/ggml/src
)

target_link_libraries(indextts_models PUBLIC
    ggml
    ggml_nn_ext
    forge_audio_dsp
)
