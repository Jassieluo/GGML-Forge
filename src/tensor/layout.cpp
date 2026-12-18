#include "tensor/types.h"

#include <stdexcept>
#include <vector>

namespace tensor {

Layout Layout::identity() {
    return Layout({});
}

Layout Layout::permuted(std::initializer_list<int> axes) {
    return permuted(std::vector<int>(axes));
}

Layout Layout::permuted(const std::vector<int>& axes) {
    std::vector<bool> seen(axes.size(), false);
    for (int axis : axes) {
        if (axis < 0 || static_cast<size_t>(axis) >= axes.size()) {
            throw std::invalid_argument("tensor::Layout permutation axis out of range");
        }
        if (seen[static_cast<size_t>(axis)]) {
            throw std::invalid_argument("tensor::Layout permutation contains duplicate axis");
        }
        seen[static_cast<size_t>(axis)] = true;
    }
    return Layout(axes);
}

Shape Layout::logical_shape(const Shape& storage_shape) const {
    if (is_identity()) {
        return storage_shape;
    }
    if (axes_.size() != storage_shape.size()) {
        throw std::invalid_argument("tensor::Layout permutation rank does not match tensor rank");
    }
    Shape result;
    result.reserve(axes_.size());
    for (int axis : axes_) {
        result.push_back(storage_shape[static_cast<size_t>(axis)]);
    }
    return result;
}

} // namespace tensor
