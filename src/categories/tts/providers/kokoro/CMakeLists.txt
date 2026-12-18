add_library(kokoro_models STATIC
    frontend/kokoro_g2p.cpp
    models/kokoro_model.cpp
)

target_include_directories(kokoro_models PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src/categories/tts
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/categories/tts
    ${CMAKE_SOURCE_DIR}/ggml/include
)

target_link_libraries(kokoro_models PUBLIC
    ggml
    ggml_nn_ext
    ggml_ops_ext
    ggml_runtime
    forge_audio_dsp
)
