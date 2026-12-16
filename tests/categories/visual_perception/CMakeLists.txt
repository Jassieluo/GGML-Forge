if (INFERENCE_BUILD_INSTANCE_PERCEPTION)
    forge_add_unit_test(
        TARGET test_instance_api
        CTEST_NAME instance.api
        SOURCES test_instance_api.cpp
        INCLUDES ${CMAKE_SOURCE_DIR}/include
        LIBS instance_perception
        LABELS visual_perception instance unit
    )

    forge_add_unit_test(
        TARGET test_yolo_common
        CTEST_NAME instance.yolo_common
        SOURCES
            test_yolo_common.cpp
            ${CMAKE_SOURCE_DIR}/src/categories/visual_perception/instance_perception/providers/yolo/yolo_common.cpp
        INCLUDES
            ${CMAKE_SOURCE_DIR}/include
            ${CMAKE_SOURCE_DIR}/src/categories/visual_perception/instance_perception
        LABELS visual_perception instance yolo unit
    )
endif()

if (INFERENCE_BUILD_IMAGE_CLASSIFICATION)
    forge_add_unit_test(
        TARGET test_classification_api
        CTEST_NAME perception.classification_api
        SOURCES test_classification_api.cpp
        INCLUDES ${CMAKE_SOURCE_DIR}/include
        LIBS image_classification
        LABELS visual_perception classification unit
    )
endif()

if (INFERENCE_BUILD_DEPTH_ESTIMATION)
    forge_add_unit_test(
        TARGET test_depth_api
        CTEST_NAME perception.depth_api
        SOURCES test_depth_api.cpp
        INCLUDES ${CMAKE_SOURCE_DIR}/include
        LIBS depth_estimation
        LABELS visual_perception depth unit
    )
endif()

if (INFERENCE_BUILD_SEMANTIC_SEGMENTATION)
    forge_add_unit_test(
        TARGET test_segmentation_api
        CTEST_NAME perception.segmentation_api
        SOURCES test_segmentation_api.cpp
        INCLUDES ${CMAKE_SOURCE_DIR}/include
        LIBS semantic_segmentation
        LABELS visual_perception segmentation unit
    )
endif()
