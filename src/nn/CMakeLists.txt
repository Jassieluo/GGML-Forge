# src/nn/CMakeLists.txt

add_library(ggml_nn_ext STATIC
    core/module.cpp
    core/parameter.cpp
    cache/kv_cache.cpp
    diffusion/flow_matching.cpp
    functional/activation.cpp
    functional/attention.cpp
    functional/convolution.cpp
    functional/elementwise.cpp
    functional/interpolation.cpp
    functional/linear.cpp
    functional/normalization.cpp
    functional/padding.cpp
    functional/pooling.cpp
    functional/positional.cpp
    layers/activation.cpp
    layers/attention.cpp
    layers/convolution.cpp
    layers/embedding.cpp
    layers/feedforward.cpp
    layers/linear.cpp
    layers/normalization.cpp
    layers/rnn.cpp
    layers/transformer.cpp
)

set_target_properties(ggml_nn_ext PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(ggml_nn_ext PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/include
)

target_link_libraries(ggml_nn_ext PUBLIC
    ggml_tensor
    ggml_runtime_cxx
    ggml_io
    ggml_ops_ext
    ggml
)
