forge_add_unit_test(
    TARGET test_visual_api
    CTEST_NAME visual.api
    SOURCES test_visual_api.cpp
    INCLUDES
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src/categories/visual_generation/providers/stable_diffusion_cpp/stable-diffusion.cpp/thirdparty
    LIBS visual_generation
    LABELS visual category unit
)
