forge_add_unit_test(
    TARGET test_media_common
    CTEST_NAME media.common
    SOURCES test_media_common.cpp
    INCLUDES ${CMAKE_SOURCE_DIR}/include
    LIBS forge_image_io forge_audio_io forge_audio_dsp
    LABELS common media unit
)
