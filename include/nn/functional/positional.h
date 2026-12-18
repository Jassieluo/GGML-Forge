#pragma once

#include "tensor/context.h"
#include "tensor/tensor.h"

#include <cstdint>

namespace nn::functional {

tensor::Tensor sinusoidal_position_embedding(
    tensor::Context& context,
    int64_t sequence_length,
    int64_t dimension,
    float theta = 10000.0f);

} // namespace nn::functional
