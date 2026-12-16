add_executable(test_nn_context test_nn_context.cpp)
add_executable(test_nn_execution test_nn_execution.cpp)
add_executable(test_nn_loading test_nn_loading.cpp)
add_executable(test_nn_kv_cache test_nn_kv_cache.cpp)
add_executable(test_nn_mha test_nn_mha.cpp)
add_executable(test_quantize_and_workspace test_quantize_and_workspace.cpp)

target_include_directories(test_nn_context PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)
target_include_directories(test_nn_execution PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)
target_include_directories(test_nn_loading PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)
target_include_directories(test_nn_kv_cache PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)
target_include_directories(test_nn_mha PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)
target_link_libraries(test_nn_context PRIVATE ggml_nn_ext ggml_ops_ext ggml_ops_ext_cpu ggml)
target_link_libraries(test_nn_execution PRIVATE ggml_nn_ext ggml_ops_ext ggml_ops_ext_cpu ggml)
if (GGML_CUDA)
    target_link_libraries(test_nn_execution PRIVATE ggml_ops_ext_cuda)
    target_compile_definitions(test_nn_execution PRIVATE NN_EXEC_TEST_CUDA=1)
endif()
if (GGML_SYCL)
    target_link_libraries(test_nn_execution PRIVATE ggml_ops_ext_sycl)
    target_compile_definitions(test_nn_execution PRIVATE NN_EXEC_TEST_SYCL=1)
endif()
target_link_libraries(test_nn_loading PRIVATE ggml_nn_ext ggml)
target_link_libraries(test_nn_kv_cache PRIVATE ggml_nn_ext ggml_ops_ext ggml_ops_ext_cpu ggml)
target_link_libraries(test_nn_mha PRIVATE ggml_nn_ext ggml_ops_ext ggml_ops_ext_cpu ggml)
target_include_directories(test_quantize_and_workspace PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)
target_link_libraries(test_quantize_and_workspace PRIVATE ggml_nn_ext ggml_ops_ext ggml_ops_ext_cpu ggml)
if (GGML_CUDA)
    target_link_libraries(test_quantize_and_workspace PRIVATE ggml_ops_ext_cuda)
    target_compile_definitions(test_quantize_and_workspace PRIVATE QUANT_TEST_CUDA=1)
endif()
if (GGML_SYCL)
    target_link_libraries(test_quantize_and_workspace PRIVATE ggml_ops_ext_sycl)
    target_compile_definitions(test_quantize_and_workspace PRIVATE QUANT_TEST_SYCL=1)
endif()
add_dependencies(test_quantize_and_workspace forge-quantize)

add_test(NAME nn.context COMMAND test_nn_context)
add_test(NAME nn.execution COMMAND test_nn_execution)
add_test(NAME nn.loading COMMAND test_nn_loading)
add_test(NAME nn.kv_cache COMMAND test_nn_kv_cache)
add_test(NAME nn.mha COMMAND test_nn_mha)
add_test(NAME nn.quantize_workspace COMMAND test_quantize_and_workspace)
set_tests_properties(nn.context nn.execution nn.loading nn.kv_cache nn.mha nn.quantize_workspace PROPERTIES LABELS "nn;unit")

if (INFERENCE_BUILD_TTS)
    add_executable(test_t2s_sampling test_t2s_sampling.cpp)
    target_include_directories(test_t2s_sampling PRIVATE ${CMAKE_SOURCE_DIR}/src/categories/tts)
    target_compile_features(test_t2s_sampling PRIVATE cxx_std_17)
    add_test(NAME nn.t2s_sampling COMMAND test_t2s_sampling)
    add_executable(test_gpt_sovits_frontend test_gpt_sovits_frontend.cpp)
    target_include_directories(test_gpt_sovits_frontend PRIVATE
        ${CMAKE_SOURCE_DIR}/src/categories/tts
        ${CMAKE_SOURCE_DIR}/src/categories/tts/providers/gpt_sovits/frontend
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/ggml/include
    )
    target_link_libraries(test_gpt_sovits_frontend PRIVATE gpt_sovits_frontend ggml_ops_ext_cpu)
    target_compile_features(test_gpt_sovits_frontend PRIVATE cxx_std_17)
    add_test(NAME nn.gpt_sovits_frontend
        COMMAND test_gpt_sovits_frontend
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(nn.gpt_sovits_frontend PROPERTIES LABELS "nn;unit;tts")
    add_executable(test_t2s_reference test_t2s_reference.cpp)
    target_include_directories(test_t2s_reference PRIVATE ${CMAKE_SOURCE_DIR}/src/categories/tts ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/ggml/include)
    target_link_libraries(test_t2s_reference PRIVATE gpt_sovits_models ggml_nn_ext ggml_ops_ext ggml_ops_ext_cpu ggml)
    if (GGML_CUDA)
        target_link_libraries(test_t2s_reference PRIVATE ggml_ops_ext_cuda)
        target_compile_definitions(test_t2s_reference PRIVATE T2S_TEST_CUDA=1)
    endif()
    if (GGML_SYCL)
        target_link_libraries(test_t2s_reference PRIVATE ggml_ops_ext_sycl)
        target_compile_definitions(test_t2s_reference PRIVATE T2S_TEST_SYCL=1)
    endif()
    if (MSVC)
        target_compile_options(test_t2s_reference PRIVATE /EHsc /utf-8)
    endif()
    foreach(model IN ITEMS t2s bert hubert vits)
        add_executable(test_${model}_loading test_${model}_loading.cpp)
        target_include_directories(test_${model}_loading PRIVATE
            ${CMAKE_SOURCE_DIR}/src/categories/tts
            ${CMAKE_SOURCE_DIR}/include
            ${CMAKE_SOURCE_DIR}/ggml/include
        )
        target_link_libraries(test_${model}_loading PRIVATE gpt_sovits_models ggml_nn_ext ggml)
    endforeach()
    target_link_libraries(test_bert_loading PRIVATE ggml_ops_ext ggml_ops_ext_cpu)
    if (GGML_CUDA)
        target_link_libraries(test_bert_loading PRIVATE ggml_ops_ext_cuda)
        target_compile_definitions(test_bert_loading PRIVATE BERT_TEST_CUDA=1)
    endif()
    if (GGML_SYCL)
        target_link_libraries(test_bert_loading PRIVATE ggml_ops_ext_sycl)
        target_compile_definitions(test_bert_loading PRIVATE BERT_TEST_SYCL=1)
    endif()
    add_executable(test_speaker_encoder
        test_speaker_encoder.cpp
        ${CMAKE_SOURCE_DIR}/src/categories/tts/providers/gpt_sovits/dsp.cpp)
    target_include_directories(test_speaker_encoder PRIVATE
        ${CMAKE_SOURCE_DIR}/src/categories/tts
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/ggml/include)
    target_link_libraries(test_speaker_encoder PRIVATE
        gpt_sovits_models ggml_nn_ext ggml_ops_ext ggml_ops_ext_cpu ggml forge_audio_io forge_audio_dsp)
    if (GGML_CUDA)
        target_link_libraries(test_speaker_encoder PRIVATE ggml_ops_ext_cuda)
        target_compile_definitions(test_speaker_encoder PRIVATE SPEAKER_TEST_CUDA=1)
    endif()
    if (GGML_SYCL)
        target_link_libraries(test_speaker_encoder PRIVATE ggml_ops_ext_sycl)
        target_compile_definitions(test_speaker_encoder PRIVATE SPEAKER_TEST_SYCL=1)
    endif()
    foreach(model IN ITEMS t2s bert hubert)
        add_test(NAME tts.${model}_loading COMMAND test_${model}_loading)
        set_tests_properties(tts.${model}_loading PROPERTIES LABELS "tts;provider;unit")
    endforeach()
    add_executable(test_vits_dbcache test_vits_dbcache.cpp)
    target_include_directories(test_vits_dbcache PRIVATE
        ${CMAKE_SOURCE_DIR}/src/categories/tts
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/ggml/include
    )
    target_link_libraries(test_vits_dbcache PRIVATE gpt_sovits_models ggml_nn_ext ggml)
    add_test(NAME nn.vits_dbcache COMMAND test_vits_dbcache)
    set_tests_properties(nn.vits_dbcache PROPERTIES LABELS "nn;tts;unit")
    # test_vits_loading and test_speaker_encoder require real model weights
    # (plus reference audio/embedding fixtures) passed on the command line, so
    # they are built but intentionally not registered with CTest. Run manually:
    #   test_vits_loading <vits.gguf>
    #   test_speaker_encoder <model.gguf> <reference.wav> <expected.sv.bin> [expected.fbank.bin]
endif()

if (MSVC)
    target_compile_options(test_nn_context PRIVATE /EHsc /utf-8)
    target_compile_options(test_nn_execution PRIVATE /EHsc /utf-8)
    target_compile_options(test_nn_loading PRIVATE /EHsc /utf-8)
    target_compile_options(test_nn_kv_cache PRIVATE /EHsc /utf-8)
    target_compile_options(test_nn_mha PRIVATE /EHsc /utf-8)
    target_compile_options(test_quantize_and_workspace PRIVATE /EHsc /utf-8)
    if (INFERENCE_BUILD_TTS)
        foreach(model IN ITEMS t2s bert hubert vits)
            target_compile_options(test_${model}_loading PRIVATE /EHsc /utf-8)
        endforeach()
        target_compile_options(test_speaker_encoder PRIVATE /EHsc /utf-8)
        target_compile_options(test_gpt_sovits_frontend PRIVATE /EHsc /utf-8)
        target_compile_options(test_vits_dbcache PRIVATE /EHsc /utf-8)
    endif()
else()
    target_compile_options(test_nn_context PRIVATE -Wall -Wextra)
    target_compile_options(test_nn_execution PRIVATE -Wall -Wextra)
    target_compile_options(test_nn_loading PRIVATE -Wall -Wextra)
    target_compile_options(test_nn_kv_cache PRIVATE -Wall -Wextra)
    target_compile_options(test_nn_mha PRIVATE -Wall -Wextra)
    target_compile_options(test_quantize_and_workspace PRIVATE -Wall -Wextra)
    if (INFERENCE_BUILD_TTS)
        foreach(model IN ITEMS t2s bert hubert vits)
            target_compile_options(test_${model}_loading PRIVATE -Wall -Wextra)
        endforeach()
        target_compile_options(test_speaker_encoder PRIVATE -Wall -Wextra)
        target_compile_options(test_vits_dbcache PRIVATE -Wall -Wextra)
    endif()
endif()
