forge_add_unit_test(
    TARGET test_domains
    CTEST_NAME domains.unit
    SOURCES test_domains.cpp
    INCLUDES ${CMAKE_SOURCE_DIR}/include
    LIBS domain_vision domain_audio domain_text
    LABELS domains unit
)
