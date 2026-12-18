#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <utility>
#include <vector>

namespace tensor {

using Shape = std::vector<int64_t>;
using Strides = std::vector<size_t>;

class Layout {
public:
    static Layout identity();
    static Layout permuted(std::initializer_list<int> axes);
    static Layout permuted(const std::vector<int>& axes);

    bool is_identity() const noexcept { return axes_.empty(); }
    const std::vector<int>& axes() const noexcept { return axes_; }
    Shape logical_shape(const Shape& storage_shape) const;

private:
    explicit Layout(std::vector<int> axes) : axes_(std::move(axes)) {}
    std::vector<int> axes_;
};

namespace data {

template <typename T>
struct Borrowed {
    const T* data = nullptr;
    size_t count = 0;
};

template <typename T>
struct Copied {
    const T* data = nullptr;
    size_t count = 0;
};

template <typename T>
Borrowed<T> borrow(const T* data, size_t count = 0) {
    return {data, count};
}

template <typename T, size_t N>
Borrowed<T> borrow(const T (&data)[N]) {
    return {data, N};
}

template <typename T, size_t N>
Borrowed<T> borrow(const std::array<T, N>& data) {
    return {data.data(), N};
}

template <typename T, typename Allocator>
Borrowed<T> borrow(const std::vector<T, Allocator>& data) {
    return {data.data(), data.size()};
}

template <typename T>
Borrowed<T> borrow(std::span<const T> data) {
    return {data.data(), data.size()};
}

template <typename T, typename Allocator>
Borrowed<T> borrow(std::vector<T, Allocator>&&) = delete;

template <typename T>
Copied<T> copy(const T* data, size_t count = 0) {
    return {data, count};
}

template <typename T, size_t N>
Copied<T> copy(const T (&data)[N]) {
    return {data, N};
}

template <typename T, size_t N>
Copied<T> copy(const std::array<T, N>& data) {
    return {data.data(), N};
}

template <typename T, typename Allocator>
Copied<T> copy(const std::vector<T, Allocator>& data) {
    return {data.data(), data.size()};
}

template <typename T>
Copied<T> copy(std::span<const T> data) {
    return {data.data(), data.size()};
}

} // namespace data

} // namespace tensor
