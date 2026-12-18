include(cmake/ForgeTest.cmake)

find_package(Python3 QUIET COMPONENTS Interpreter)

add_library(forge_test_harness INTERFACE)
target_include_directories(forge_test_harness INTERFACE
    ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/include
)

add_subdirectory(domains)
add_subdirectory(ops)
add_subdirectory(runtime)
add_subdirectory(nn)
add_subdirectory(categories)

if (INFERENCE_BUILD_SERVER)
    add_subdirectory(server)
endif()

foreach(script_test IN ITEMS artifact quantization model_schema maintenance_updates)
    forge_add_python_test(
        NAME scripts.${script_test}
        SCRIPT ${CMAKE_SOURCE_DIR}/tests/scripts/test_${script_test}.py
        LABELS scripts unit
    )
endforeach()

if (INFERENCE_BUILD_TTS)
    forge_add_python_test(
        NAME scripts.gpt_sovits_provider
        SCRIPT ${CMAKE_SOURCE_DIR}/tests/scripts/test_gpt_sovits_provider.py
        LABELS scripts tts provider unit
    )
endif()

if (INFERENCE_BUILD_VISUAL_PERCEPTION AND
    (INFERENCE_BUILD_INSTANCE_PERCEPTION OR INFERENCE_BUILD_IMAGE_CLASSIFICATION))
    forge_add_python_test(
        NAME scripts.yolo_conversion
        SCRIPT ${CMAKE_SOURCE_DIR}/tests/scripts/test_yolo_conversion.py
        LABELS scripts visual_perception instance yolo provider unit
    )
endif()

if (INFERENCE_BUILD_VISUAL_PERCEPTION AND INFERENCE_BUILD_SEMANTIC_SEGMENTATION)
    forge_add_python_test(
        NAME scripts.lraspp_conversion
        SCRIPT ${CMAKE_SOURCE_DIR}/tests/scripts/test_lraspp_conversion.py
        LABELS scripts visual_perception segmentation lraspp provider unit
    )
endif()

if (INFERENCE_BUILD_VISUAL_PERCEPTION AND INFERENCE_BUILD_DEPTH_ESTIMATION)
    forge_add_python_test(
        NAME scripts.stereonet_conversion
        SCRIPT ${CMAKE_SOURCE_DIR}/tests/scripts/test_stereonet_conversion.py
        LABELS scripts visual_perception depth stereonet provider unit
    )
endif()
