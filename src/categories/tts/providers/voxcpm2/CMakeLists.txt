add_library(voxcpm2_models STATIC
    frontend/spm_bpe_tokenizer.cpp
    models/audio_vae_v2.cpp
    models/voxcpm2_lm.cpp
)

target_include_directories(voxcpm2_models PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src/categories/tts
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/categories/tts
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/ggml/src
)

target_link_libraries(voxcpm2_models PUBLIC
    ggml
    ggml_nn_ext
    forge_audio_dsp
)
