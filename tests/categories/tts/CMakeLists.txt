# TTS category-level configuration and provider contract tests
forge_add_unit_test(
    TARGET test_model_config
    CTEST_NAME tts.model_config
    SOURCES
        test_model_config.cpp
        ${CMAKE_SOURCE_DIR}/src/categories/tts/model_config.cpp
    INCLUDES
        ${CMAKE_SOURCE_DIR}/src/categories/tts
        ${CMAKE_SOURCE_DIR}/include
    LABELS tts category unit
)

forge_add_unit_test(
    TARGET test_tts_provider_contract
    CTEST_NAME tts.provider_contract
    SOURCES test_provider_contract.cpp
    INCLUDES ${CMAKE_SOURCE_DIR}/src/categories/tts
    LIBS ggml_runtime
    LABELS tts category provider unit
)

# Modern TTS provider unit & parity harnesses
function(forge_add_tts_provider_test provider_name target_name ctest_name)
    cmake_parse_arguments(ARG "ENABLE_OPS_BACKENDS" "" "EXTRA_LIBS" ${ARGN})
    set(_opts)
    if (ARG_ENABLE_OPS_BACKENDS)
        list(APPEND _opts ENABLE_OPS_BACKENDS)
    endif()
    forge_add_unit_test(
        TARGET ${target_name}
        CTEST_NAME ${ctest_name}
        SOURCES providers/${provider_name}/${target_name}.cpp
        INCLUDES
            ${CMAKE_SOURCE_DIR}/src/categories/tts
            ${CMAKE_SOURCE_DIR}/src/categories/tts/providers/${provider_name}
            ${CMAKE_SOURCE_DIR}/include
            ${CMAKE_SOURCE_DIR}/ggml/include
        LIBS
            tts
            ${provider_name}_models
            forge_audio_io
            forge_audio_dsp
            ggml
            ggml_nn_ext
            ${ARG_EXTRA_LIBS}
        LABELS tts ${provider_name} category unit
        ${_opts}
    )
endfunction()

forge_add_tts_provider_test(qwen3_tts test_qwen3_tts tts.qwen3_tts_unit)
forge_add_tts_provider_test(voxcpm2 test_voxcpm2 tts.voxcpm2_unit)
forge_add_tts_provider_test(fish_speech test_fish_speech tts.fish_speech_unit)
forge_add_tts_provider_test(indextts test_indextts tts.indextts_unit
    EXTRA_LIBS ggml_runtime ggml_ops_ext)
forge_add_tts_provider_test(moss_tts_nano test_moss_tts_nano tts.moss_tts_nano_unit
    EXTRA_LIBS ggml_runtime ggml_ops_ext)
forge_add_tts_provider_test(kokoro test_kokoro tts.kokoro_unit
    EXTRA_LIBS ggml_runtime ggml_ops_ext)

# GPT-SoVITS provider tests
set(_gpt_sovits_dir providers/gpt_sovits)
set(_gpt_sovits_includes
    ${CMAKE_SOURCE_DIR}/src/categories/tts
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)

forge_add_unit_test(
    TARGET test_t2s_sampling
    CTEST_NAME tts.t2s_sampling
    SOURCES ${_gpt_sovits_dir}/test_t2s_sampling.cpp
    INCLUDES ${CMAKE_SOURCE_DIR}/src/categories/tts
    LABELS tts gpt_sovits provider unit
)

forge_add_unit_test(
    TARGET test_gpt_sovits_frontend
    CTEST_NAME tts.gpt_sovits_frontend
    SOURCES ${_gpt_sovits_dir}/test_gpt_sovits_frontend.cpp
    INCLUDES
        ${CMAKE_SOURCE_DIR}/src/categories/tts
        ${CMAKE_SOURCE_DIR}/src/categories/tts/providers/gpt_sovits/frontend
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/ggml/include
    LIBS gpt_sovits_frontend ggml_ops_ext_cpu
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    LABELS tts gpt_sovits provider unit
)

forge_add_unit_test(
    TARGET test_vits_dbcache
    CTEST_NAME tts.vits_dbcache
    SOURCES ${_gpt_sovits_dir}/test_vits_dbcache.cpp
    INCLUDES ${_gpt_sovits_includes}
    LIBS gpt_sovits_models ggml_nn_ext ggml
    LABELS tts gpt_sovits provider unit
)

foreach(model IN ITEMS t2s hubert)
    forge_add_unit_test(
        TARGET test_${model}_loading
        CTEST_NAME tts.${model}_loading
        SOURCES ${_gpt_sovits_dir}/test_${model}_loading.cpp
        INCLUDES ${_gpt_sovits_includes}
        LIBS gpt_sovits_models ggml_nn_ext ggml
        LABELS tts gpt_sovits provider unit
    )
endforeach()

forge_add_unit_test(
    TARGET test_bert_loading
    CTEST_NAME tts.bert_loading
    SOURCES ${_gpt_sovits_dir}/test_bert_loading.cpp
    INCLUDES ${_gpt_sovits_includes}
    LIBS gpt_sovits_models ggml_nn_ext
    LABELS tts gpt_sovits provider unit
    ENABLE_OPS_BACKENDS
)

# Real-weight GPT-SoVITS diagnostic binaries (built, not registered with CTest)
forge_add_unit_test(
    TARGET test_vits_loading
    SOURCES ${_gpt_sovits_dir}/test_vits_loading.cpp
    INCLUDES ${_gpt_sovits_includes}
    LIBS gpt_sovits_models ggml_nn_ext ggml
    NO_CTEST
)

forge_add_unit_test(
    TARGET test_t2s_reference
    SOURCES ${_gpt_sovits_dir}/test_t2s_reference.cpp
    INCLUDES ${_gpt_sovits_includes}
    LIBS gpt_sovits_models ggml_nn_ext
    ENABLE_OPS_BACKENDS
    NO_CTEST
)

forge_add_unit_test(
    TARGET test_speaker_encoder
    SOURCES
        ${_gpt_sovits_dir}/test_speaker_encoder.cpp
        ${CMAKE_SOURCE_DIR}/src/categories/tts/providers/gpt_sovits/dsp.cpp
    INCLUDES ${_gpt_sovits_includes}
    LIBS gpt_sovits_models ggml_nn_ext forge_audio_io forge_audio_dsp
    ENABLE_OPS_BACKENDS
    NO_CTEST
)
