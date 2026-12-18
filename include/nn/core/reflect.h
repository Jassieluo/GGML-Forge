#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

namespace nn {
class Module;
}

namespace nn::reflect {

struct Any {
    template <typename T>
    operator T&&() const noexcept;
};

template <typename T, typename... Args>
concept aggregate_init_with = requires { T{std::declval<Args>()...}; };

template <typename T, bool HasModuleBase, typename... Args>
consteval bool can_init_n() {
    if constexpr (HasModuleBase) {
        return aggregate_init_with<T, ::nn::Module, Args...>;
    } else {
        return aggregate_init_with<T, Args...>;
    }
}

template <typename T, bool HasModuleBase, std::size_t... Is>
consteval bool can_init_count(std::index_sequence<Is...>) {
    return can_init_n<T, HasModuleBase, decltype((void(Is), Any{}))...>();
}

template <typename T, bool HasModuleBase, std::size_t N = 0>
consteval std::size_t count_fields_impl() {
    if constexpr (N >= 32) {
        return 32;
    } else if constexpr (can_init_count<T, HasModuleBase>(std::make_index_sequence<N + 1>{})) {
        return count_fields_impl<T, HasModuleBase, N + 1>();
    } else {
        return N;
    }
}

template <typename T>
consteval std::size_t count_fields() {
    using Decayed = std::remove_cvref_t<T>;
    static_assert(std::is_aggregate_v<Decayed>, "nn::reflect::count_fields requires an aggregate type");
    constexpr bool has_base = std::is_base_of_v<::nn::Module, Decayed> &&
                              !std::is_same_v<::nn::Module, Decayed>;
    return count_fields_impl<Decayed, has_base>();
}

template <typename T>
constexpr auto tie_as_tuple(T& obj) noexcept {
    constexpr std::size_t N = count_fields<T>();
    if constexpr (N == 0) {
        return std::tuple<>{};
    } else if constexpr (N == 1) {
        auto& [f0] = obj;
        return std::forward_as_tuple(f0);
    } else if constexpr (N == 2) {
        auto& [f0, f1] = obj;
        return std::forward_as_tuple(f0, f1);
    } else if constexpr (N == 3) {
        auto& [f0, f1, f2] = obj;
        return std::forward_as_tuple(f0, f1, f2);
    } else if constexpr (N == 4) {
        auto& [f0, f1, f2, f3] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3);
    } else if constexpr (N == 5) {
        auto& [f0, f1, f2, f3, f4] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4);
    } else if constexpr (N == 6) {
        auto& [f0, f1, f2, f3, f4, f5] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5);
    } else if constexpr (N == 7) {
        auto& [f0, f1, f2, f3, f4, f5, f6] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6);
    } else if constexpr (N == 8) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7);
    } else if constexpr (N == 9) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8);
    } else if constexpr (N == 10) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9);
    } else if constexpr (N == 11) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10);
    } else if constexpr (N == 12) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11);
    } else if constexpr (N == 13) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12);
    } else if constexpr (N == 14) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13);
    } else if constexpr (N == 15) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14);
    } else if constexpr (N == 16) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15);
    } else if constexpr (N == 17) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16);
    } else if constexpr (N == 18) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17);
    } else if constexpr (N == 19) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18);
    } else if constexpr (N == 20) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19);
    } else if constexpr (N == 21) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20);
    } else if constexpr (N == 22) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21);
    } else if constexpr (N == 23) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22);
    } else if constexpr (N == 24) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23);
    } else if constexpr (N == 25) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24);
    } else if constexpr (N == 26) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25);
    } else if constexpr (N == 27) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26);
    } else if constexpr (N == 28) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27);
    } else if constexpr (N == 29) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28);
    } else if constexpr (N == 30) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29);
    } else if constexpr (N == 31) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29, f30] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29, f30);
    } else if constexpr (N == 32) {
        auto& [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29, f30, f31] = obj;
        return std::forward_as_tuple(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29, f30, f31);
    } else {
        static_assert(N <= 32, "Aggregate modules support at most 32 direct fields; use NN_MODULE(...) or nest sub-modules");
    }
}

template <typename T>
struct Wrapper {
    const T value;
};

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-var-template"
#pragma clang diagnostic ignored "-Wundefined-internal"
#endif

template <typename T>
extern const Wrapper<T> fake_wrapper;

template <typename T>
consteval const T& fake_object() noexcept {
    return fake_wrapper<T>.value;
}

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

template <auto Ptr>
consteval std::string_view raw_signature() noexcept {
#if defined(__clang__) || defined(__GNUC__)
    return __PRETTY_FUNCTION__;
#elif defined(_MSC_VER)
    return __FUNCSIG__;
#else
    return {};
#endif
}

template <auto Ptr>
consteval std::string_view parse_member_name() noexcept {
    constexpr std::string_view sig = raw_signature<Ptr>();
#if defined(__clang__)
    constexpr std::size_t end = sig.rfind(']');
#elif defined(_MSC_VER)
    constexpr std::size_t gt = sig.rfind(">(");
    constexpr std::size_t end = (gt != std::string_view::npos) ? gt : sig.rfind('>');
#else
    constexpr std::size_t end = sig.rfind(']');
#endif
    static_assert(end != std::string_view::npos);
    constexpr std::string_view sub = sig.substr(0, end);
    constexpr std::size_t dot = sub.rfind('.');
    constexpr std::size_t arrow = sub.rfind("->");
    constexpr std::size_t sep =
        (arrow != std::string_view::npos && (dot == std::string_view::npos || arrow + 1 > dot))
            ? arrow + 2
            : (dot != std::string_view::npos ? dot + 1 : 0);
    return sub.substr(sep);
}

template <typename T, std::size_t... Is>
consteval auto member_names_impl(std::index_sequence<Is...>) {
    return std::array<std::string_view, sizeof...(Is)>{
        parse_member_name<std::addressof(std::get<Is>(tie_as_tuple(fake_object<T>())))>()...
    };
}

template <typename T>
consteval auto member_names() {
    using Decayed = std::remove_cvref_t<T>;
    return member_names_impl<Decayed>(std::make_index_sequence<count_fields<Decayed>()>{});
}

} // namespace nn::reflect

#define NN_EXPAND(x) x

#define NN_VISIT_ONE(field) fn(#field, self.field);

#define NN_FOR_EACH_0(...)
#define NN_FOR_EACH_1(m, x) m(x)
#define NN_FOR_EACH_2(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_1(m, __VA_ARGS__))
#define NN_FOR_EACH_3(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_2(m, __VA_ARGS__))
#define NN_FOR_EACH_4(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_3(m, __VA_ARGS__))
#define NN_FOR_EACH_5(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_4(m, __VA_ARGS__))
#define NN_FOR_EACH_6(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_5(m, __VA_ARGS__))
#define NN_FOR_EACH_7(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_6(m, __VA_ARGS__))
#define NN_FOR_EACH_8(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_7(m, __VA_ARGS__))
#define NN_FOR_EACH_9(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_8(m, __VA_ARGS__))
#define NN_FOR_EACH_10(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_9(m, __VA_ARGS__))
#define NN_FOR_EACH_11(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_10(m, __VA_ARGS__))
#define NN_FOR_EACH_12(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_11(m, __VA_ARGS__))
#define NN_FOR_EACH_13(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_12(m, __VA_ARGS__))
#define NN_FOR_EACH_14(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_13(m, __VA_ARGS__))
#define NN_FOR_EACH_15(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_14(m, __VA_ARGS__))
#define NN_FOR_EACH_16(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_15(m, __VA_ARGS__))
#define NN_FOR_EACH_17(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_16(m, __VA_ARGS__))
#define NN_FOR_EACH_18(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_17(m, __VA_ARGS__))
#define NN_FOR_EACH_19(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_18(m, __VA_ARGS__))
#define NN_FOR_EACH_20(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_19(m, __VA_ARGS__))
#define NN_FOR_EACH_21(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_20(m, __VA_ARGS__))
#define NN_FOR_EACH_22(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_21(m, __VA_ARGS__))
#define NN_FOR_EACH_23(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_22(m, __VA_ARGS__))
#define NN_FOR_EACH_24(m, x, ...) NN_EXPAND(m(x) NN_FOR_EACH_23(m, __VA_ARGS__))

#define NN_GET_MACRO(_0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, \
                     _13, _14, _15, _16, _17, _18, _19, _20, _21, _22, _23, _24, NAME, ...) NAME

#define NN_FOR_EACH(m, ...) \
    NN_EXPAND(NN_GET_MACRO(_0, ##__VA_ARGS__, \
        NN_FOR_EACH_24, NN_FOR_EACH_23, NN_FOR_EACH_22, NN_FOR_EACH_21, \
        NN_FOR_EACH_20, NN_FOR_EACH_19, NN_FOR_EACH_18, NN_FOR_EACH_17, \
        NN_FOR_EACH_16, NN_FOR_EACH_15, NN_FOR_EACH_14, NN_FOR_EACH_13, \
        NN_FOR_EACH_12, NN_FOR_EACH_11, NN_FOR_EACH_10, NN_FOR_EACH_9, \
        NN_FOR_EACH_8, NN_FOR_EACH_7, NN_FOR_EACH_6, NN_FOR_EACH_5, \
        NN_FOR_EACH_4, NN_FOR_EACH_3, NN_FOR_EACH_2, NN_FOR_EACH_1, \
        NN_FOR_EACH_0)(m, ##__VA_ARGS__))

// Optional field declaration for non-aggregate modules (those with custom constructors).
#define NN_MODULE(...)                                                         \
    template <typename NnSelf, typename NnFn>                                  \
    void _nn_visit_fields(this NnSelf& self, NnFn&& fn) {                      \
        (void)self;                                                            \
        (void)fn;                                                              \
        NN_FOR_EACH(NN_VISIT_ONE, __VA_ARGS__)                                 \
    }
