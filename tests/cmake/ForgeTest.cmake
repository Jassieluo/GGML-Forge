if (WIN32 AND GGML_SYCL)
    # Preserve configure-time PATH (oneAPI / CUDA runtime DLLs) so CTest runs
    # reliably even from a plain shell.
    string(REPLACE ";" "\\;" FORGE_CTEST_WIN_PATH "$ENV{PATH}")
endif()

function(forge_configure_test_target target)
    cmake_parse_arguments(ARG "ENABLE_OPS_BACKENDS;ENABLE_SYCL_COMPILE" "" "" ${ARGN})

    target_compile_features(${target} PRIVATE cxx_std_17)
    target_link_libraries(${target} PRIVATE forge_test_harness)

    if (MSVC)
        target_compile_options(${target} PRIVATE /EHsc /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra)
    endif()

    if (ARG_ENABLE_OPS_BACKENDS)
        target_link_libraries(${target} PRIVATE
            ggml
            ggml_ops_ext
            ggml_ops_ext_cpu
        )
        if (GGML_CUDA)
            target_link_libraries(${target} PRIVATE ggml_ops_ext_cuda)
            target_compile_definitions(${target} PRIVATE
                FORGE_TEST_USE_CUDA=1
                GGML_USE_CUDA
            )
        endif()
        if (GGML_SYCL)
            target_link_libraries(${target} PRIVATE ggml_ops_ext_sycl)
            target_compile_definitions(${target} PRIVATE
                FORGE_TEST_USE_SYCL=1
                GGML_USE_SYCL
            )
        endif()
    endif()

    if (ARG_ENABLE_SYCL_COMPILE AND GGML_SYCL)
        find_package(IntelSYCL QUIET)
        if (IntelSYCL_FOUND)
            target_link_libraries(${target} PRIVATE IntelSYCL::SYCL_CXX)
        else()
            target_compile_options(${target} PRIVATE "-fsycl")
            target_link_options(${target} PRIVATE "-fsycl")
        endif()
    endif()
endfunction()

function(forge_register_ctest)
    cmake_parse_arguments(ARG "" "NAME;WORKING_DIRECTORY" "COMMAND;LABELS" ${ARGN})

    add_test(NAME ${ARG_NAME} COMMAND ${ARG_COMMAND})
    if (ARG_LABELS)
        set_tests_properties(${ARG_NAME} PROPERTIES LABELS "${ARG_LABELS}")
    endif()
    if (ARG_WORKING_DIRECTORY)
        set_tests_properties(${ARG_NAME} PROPERTIES WORKING_DIRECTORY "${ARG_WORKING_DIRECTORY}")
    endif()
    if (WIN32 AND GGML_SYCL)
        set_tests_properties(${ARG_NAME} PROPERTIES ENVIRONMENT "PATH=${FORGE_CTEST_WIN_PATH}")
    endif()
endfunction()

function(forge_add_unit_test)
    cmake_parse_arguments(
        ARG
        "ENABLE_OPS_BACKENDS;ENABLE_SYCL_COMPILE;NO_CTEST"
        "TARGET;CTEST_NAME;WORKING_DIRECTORY"
        "SOURCES;INCLUDES;LIBS;LABELS;CTEST_ARGS"
        ${ARGN}
    )

    add_executable(${ARG_TARGET} ${ARG_SOURCES})
    if (ARG_INCLUDES)
        target_include_directories(${ARG_TARGET} PRIVATE ${ARG_INCLUDES})
    endif()
    if (ARG_LIBS)
        target_link_libraries(${ARG_TARGET} PRIVATE ${ARG_LIBS})
    endif()

    set(_cfg_args)
    if (ARG_ENABLE_OPS_BACKENDS)
        list(APPEND _cfg_args ENABLE_OPS_BACKENDS)
    endif()
    if (ARG_ENABLE_SYCL_COMPILE)
        list(APPEND _cfg_args ENABLE_SYCL_COMPILE)
    endif()
    forge_configure_test_target(${ARG_TARGET} ${_cfg_args})

    if (NOT ARG_NO_CTEST)
        if (ARG_CTEST_NAME)
            set(_ctest_name "${ARG_CTEST_NAME}")
        else()
            set(_ctest_name "${ARG_TARGET}")
        endif()
        forge_register_ctest(
            NAME "${_ctest_name}"
            COMMAND ${ARG_TARGET} ${ARG_CTEST_ARGS}
            WORKING_DIRECTORY "${ARG_WORKING_DIRECTORY}"
            LABELS ${ARG_LABELS}
        )
    endif()
endfunction()

function(forge_add_python_test)
    cmake_parse_arguments(ARG "" "NAME;SCRIPT" "LABELS" ${ARGN})
    if (Python3_Interpreter_FOUND)
        forge_register_ctest(
            NAME "${ARG_NAME}"
            COMMAND ${Python3_EXECUTABLE} "${ARG_SCRIPT}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            LABELS ${ARG_LABELS}
        )
    endif()
endfunction()
