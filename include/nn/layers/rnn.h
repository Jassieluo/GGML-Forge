#pragma once

#include "nn/core/module.h"
#include "nn/layers/linear.h"

namespace nn {

class GRUCell : public Module<GRUCell> {
public:
    Linear& ih = submodule<Linear>("ih");
    Linear& hh = submodule<Linear>("hh");

    GRUCell() = default;

    ggml_tensor* forward(Context& context, ggml_tensor* input, ggml_tensor* hidden);
};

} // namespace nn
