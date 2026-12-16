set(WHISPER_TEST_MODEL
    ${CMAKE_SOURCE_DIR}/src/categories/asr/providers/whisper_cpp/whisper.cpp/models/for-tests-ggml-base.en.bin)

forge_add_unit_test(
    TARGET test_asr_api
    CTEST_NAME asr.api
    CTEST_ARGS ${WHISPER_TEST_MODEL}
    SOURCES test_asr_api.cpp
    INCLUDES ${CMAKE_SOURCE_DIR}/include
    LIBS asr forge_audio_io
    LABELS asr provider unit
)
