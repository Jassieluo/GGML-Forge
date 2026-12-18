add_library(domain_audio STATIC
    audio/io/audio_io.cpp
    audio/transforms/resample.cpp
    audio/transforms/mel.cpp
)

add_library(domain_vision STATIC
    vision/io/image_io.cpp
    vision/transforms/preprocess.cpp
)

add_library(domain_text STATIC
    text/tokenizers/sentencepiece.cpp
    text/tokenizers/bpe.cpp
)

foreach(target IN ITEMS domain_audio domain_vision domain_text)
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(${target} PUBLIC ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(${target} PUBLIC ggml_io)
    target_compile_features(${target} PUBLIC cxx_std_23)
    if (MSVC)
        target_compile_options(${target} PRIVATE /EHsc /utf-8 /W3)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra)
    endif()
endforeach()

set(DOMAIN_VISION_STB_IMAGE_DIR
    "${CMAKE_SOURCE_DIR}/src/categories/visual_generation/providers/stable_diffusion_cpp/stable-diffusion.cpp/thirdparty"
    CACHE PATH "Directory containing stb_image.h for domains::vision")
if (NOT EXISTS "${DOMAIN_VISION_STB_IMAGE_DIR}/stb_image.h")
    message(FATAL_ERROR
        "domain_vision requires stb_image.h; initialize stable-diffusion.cpp or set DOMAIN_VISION_STB_IMAGE_DIR")
endif()
target_include_directories(domain_vision PRIVATE ${DOMAIN_VISION_STB_IMAGE_DIR})
if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|IntelLLVM")
    target_compile_options(domain_vision PRIVATE -Wno-unused-function)
elseif (MSVC)
    target_compile_options(domain_vision PRIVATE /wd4505)
else()
    target_compile_options(domain_vision PRIVATE -Wno-unused-function)
endif()
