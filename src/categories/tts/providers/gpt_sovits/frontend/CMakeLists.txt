add_library(gpt_sovits_frontend STATIC
    text_utils.cpp
    gpt_sovits_frontend.cpp
    phonemizer.cpp
    en_pos_tagger.cpp
    en_word_segmenter.cpp
    cantonese_g2p.cpp
    korean_g2p.cpp
    japanese_g2p.cpp
)

target_include_directories(gpt_sovits_frontend PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src/categories/tts
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/categories/tts
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor/cppjieba/include
)

target_link_libraries(gpt_sovits_frontend PUBLIC ggml gpt_sovits_models ggml_ops_ext ggml_ops_ext_cpu)
