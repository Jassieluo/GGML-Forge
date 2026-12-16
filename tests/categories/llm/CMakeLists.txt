forge_add_unit_test(
    TARGET test_llm_api
    CTEST_NAME llm.api
    SOURCES test_llm_api.cpp
    INCLUDES
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src/categories/llm/providers
    LIBS llm
    LABELS llm category unit
)
