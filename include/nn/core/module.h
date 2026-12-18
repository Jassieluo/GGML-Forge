#pragma once

#include "ggml-backend.h"
#include "io/model_schema.h"
#include "io/state_dict.h"
#include "nn/core/parameter.h"
#include "nn/core/reflect.h"
#include "tensor/context.h"

#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nn {

namespace detail {

enum class VisitMode {
    Params,
    Buffers,
    Modules,
    ToBackend,
};

struct DynamicChildThunk {
    using VisitParamsFn = void (*)(Module&, std::string_view, void*);
    using VisitConstParamsFn = void (*)(const Module&, std::string_view, void*);
    using VisitBuffersFn = void (*)(const Module&, std::string_view, void*);
    using VisitModulesFn = void (*)(Module&, std::string_view, void*);
    using VisitConstModulesFn = void (*)(const Module&, std::string_view, void*);
    using SetBackendFn = void (*)(Module&, ggml_backend_t);

    VisitParamsFn visit_params = nullptr;
    VisitConstParamsFn visit_const_params = nullptr;
    VisitBuffersFn visit_buffers = nullptr;
    VisitModulesFn visit_modules = nullptr;
    VisitConstModulesFn visit_const_modules = nullptr;
    SetBackendFn set_backend = nullptr;
};

using ErasedParamCallback = void (*)(std::string_view, Parameter&, void*);
using ErasedConstParamCallback = void (*)(std::string_view, const Parameter&, void*);
using ErasedBufferCallback = void (*)(std::string_view, ggml_tensor*, void*);
using ErasedModuleCallback = void (*)(std::string_view, Module&, void*);
using ErasedConstModuleCallback = void (*)(std::string_view, const Module&, void*);

template <typename T>
inline const void* type_tag() noexcept {
    static const char tag = 0;
    return &tag;
}

bool has_any_side_state() noexcept;
void erase_side_state(const Module* mod) noexcept;
void move_side_state(const Module* from, Module* to) noexcept;
void assign_side_state(const Module* from, Module* to) noexcept;
ggml_backend_t get_side_backend(const Module* mod, const void* type_id) noexcept;
void set_side_backend(Module* mod, const void* type_id, ggml_backend_t target);
std::shared_ptr<const io::StateDict> get_side_state_dict(
    const Module* mod, const void* type_id) noexcept;
void set_side_state_dict(
    Module* mod, const void* type_id, std::shared_ptr<const io::StateDict> state);

void register_dynamic_param(
    Module* mod,
    const void* type_id,
    std::string name,
    Parameter* ptr,
    bool is_member_offset,
    std::ptrdiff_t offset);
void register_dynamic_buffer(
    Module* mod, const void* type_id, std::string name, ggml_tensor* tensor);
void register_dynamic_child(
    Module* mod,
    const void* type_id,
    std::string name,
    Module* child_ptr,
    bool is_member_offset,
    std::ptrdiff_t offset,
    DynamicChildThunk thunks);

void visit_dynamic_params(
    Module& mod,
    const void* type_id,
    std::string_view prefix,
    ErasedParamCallback cb,
    void* user);
void visit_dynamic_const_params(
    const Module& mod,
    const void* type_id,
    std::string_view prefix,
    ErasedConstParamCallback cb,
    void* user);
void visit_dynamic_buffers(
    const Module& mod,
    const void* type_id,
    std::string_view prefix,
    ErasedBufferCallback cb,
    void* user);
void visit_dynamic_modules(
    Module& mod,
    const void* type_id,
    std::string_view prefix,
    ErasedModuleCallback cb,
    void* user);
void visit_dynamic_const_modules(
    const Module& mod,
    const void* type_id,
    std::string_view prefix,
    ErasedConstModuleCallback cb,
    void* user);
void set_dynamic_children_backend(Module& mod, const void* type_id, ggml_backend_t target);

inline std::string join_path(std::string_view prefix, std::string_view name) {
    if (prefix.empty()) return std::string(name);
    if (name.empty()) return std::string(prefix);
    std::string out;
    out.reserve(prefix.size() + 1 + name.size());
    out.append(prefix);
    out.push_back('.');
    out.append(name);
    return out;
}

template <typename T>
struct is_optional : std::false_type {};
template <typename U>
struct is_optional<std::optional<U>> : std::true_type {};

template <typename T>
struct is_vector : std::false_type {};
template <typename U, typename A>
struct is_vector<std::vector<U, A>> : std::true_type {};

template <typename T>
struct is_array : std::false_type {};
template <typename U, std::size_t N>
struct is_array<std::array<U, N>> : std::true_type {};

template <typename T>
struct is_unique_ptr : std::false_type {};
template <typename U, typename D>
struct is_unique_ptr<std::unique_ptr<U, D>> : std::true_type {};

template <typename T>
struct is_shared_ptr : std::false_type {};
template <typename U>
struct is_shared_ptr<std::shared_ptr<U>> : std::true_type {};

template <typename T>
struct is_string_map : std::false_type {};
template <typename V, typename C, typename A>
struct is_string_map<std::map<std::string, V, C, A>> : std::true_type {};
template <typename V, typename H, typename E, typename A>
struct is_string_map<std::unordered_map<std::string, V, H, E, A>> : std::true_type {};

struct ProbeVisitor {
    template <typename Field>
    void operator()(std::string_view, Field&) const noexcept {}
};

template <typename T>
concept has_nn_visit_fields = requires(T& obj, ProbeVisitor pv) {
    obj._nn_visit_fields(pv);
};

template <typename T, VisitMode Mode, typename Visitor>
concept has_nn_visit_custom = requires(T& obj, Visitor& visitor) {
    obj.template _nn_visit_custom<Mode>(std::string_view{}, visitor);
};

template <VisitMode Mode, typename Field, typename Visitor>
void visit_field(std::string_view path, Field& field, Visitor& visitor);

template <VisitMode Mode, typename Mod, typename Visitor>
void traverse_module(Mod& mod, std::string_view prefix, Visitor& visitor);

template <typename Child>
DynamicChildThunk make_child_thunks();

} // namespace detail

// Base class for all neural network modules.
// Intentionally empty (no non-static data members, no virtual functions) so
// user structs deriving from nn::Module stay C++23 aggregates with zero macros.
class Module {
public:
    Module() noexcept = default;
    ~Module() noexcept {
        detail::erase_side_state(this);
    }
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;

    Module(Module&& other) noexcept {
        detail::move_side_state(&other, this);
    }
    Module& operator=(Module&& other) noexcept {
        if (this != &other) {
            detail::assign_side_state(&other, this);
        }
        return *this;
    }

    template <typename Self, typename... Args>
    decltype(auto) operator()(this Self&& self, Args&&... args) {
        return std::forward<Self>(self).forward(std::forward<Args>(args)...);
    }

    template <typename Self, typename Fn>
    void for_each_parameter(this Self&& self, Fn&& fn) {
        auto adapter = [&](std::string_view path, auto& param) {
            fn(path, param);
        };
        if constexpr (std::is_const_v<std::remove_reference_t<Self>>) {
            struct ConstPack {
                decltype(adapter)* fn;
                static void call(std::string_view p, const Parameter& param, void* user) {
                    (*static_cast<ConstPack*>(user)->fn)(p, param);
                }
            } pack{&adapter};
            detail::traverse_module<detail::VisitMode::Params>(self, "", pack);
        } else {
            struct MutPack {
                decltype(adapter)* fn;
                static void call(std::string_view p, Parameter& param, void* user) {
                    (*static_cast<MutPack*>(user)->fn)(p, param);
                }
            } pack{&adapter};
            detail::traverse_module<detail::VisitMode::Params>(self, "", pack);
        }
    }

    template <typename Self>
    auto* find_parameter(this Self& self, std::string_view path) {
        using ParamPtr = std::conditional_t<
            std::is_const_v<std::remove_reference_t<Self>>,
            const Parameter*,
            Parameter*>;
        ParamPtr result = nullptr;
        self.for_each_parameter([&](std::string_view name, auto& param) {
            if (name == path) {
                result = &param;
            }
        });
        return result;
    }

    template <typename Self>
    size_t parameter_count(this const Self& self) {
        size_t count = 0;
        self.for_each_parameter([&](std::string_view, const Parameter&) { ++count; });
        return count;
    }

    template <typename Self, typename Fn>
    void for_each_module(this Self&& self, Fn&& fn) {
        fn(std::string_view{}, self);
        auto adapter = [&](std::string_view path, auto& mod) {
            fn(path, mod);
        };
        if constexpr (std::is_const_v<std::remove_reference_t<Self>>) {
            struct ConstPack {
                decltype(adapter)* fn;
                static void call(std::string_view p, const Module& m, void* user) {
                    (*static_cast<ConstPack*>(user)->fn)(p, m);
                }
            } pack{&adapter};
            detail::traverse_module<detail::VisitMode::Modules>(self, "", pack);
        } else {
            struct MutPack {
                decltype(adapter)* fn;
                static void call(std::string_view p, Module& m, void* user) {
                    (*static_cast<MutPack*>(user)->fn)(p, m);
                }
            } pack{&adapter};
            detail::traverse_module<detail::VisitMode::Modules>(self, "", pack);
        }
    }

    template <typename Self, typename Fn>
    void apply(this Self& self, Fn&& fn) {
        self.for_each_module([&](std::string_view, auto& mod) { fn(mod); });
    }

    template <typename Self, typename Fn>
    void for_each_buffer(this const Self& self, Fn&& fn) {
        auto adapter = [&](std::string_view path, ggml_tensor* t) {
            fn(path, t);
        };
        struct BufPack {
            decltype(adapter)* fn;
            static void call(std::string_view p, ggml_tensor* t, void* user) {
                (*static_cast<BufPack*>(user)->fn)(p, t);
            }
        } pack{&adapter};
        detail::traverse_module<detail::VisitMode::Buffers>(self, "", pack);
    }

    template <typename Self>
    ggml_tensor* find_buffer(this const Self& self, std::string_view path) {
        ggml_tensor* result = nullptr;
        self.for_each_buffer([&](std::string_view name, ggml_tensor* tensor_ptr) {
            if (name == path) {
                result = tensor_ptr;
            }
        });
        return result;
    }

    template <typename Self>
    io::ModelSchema schema(this const Self& self) {
        return io::ModelSchema::from(self);
    }

    template <typename Self>
    void to(this Self& self, ggml_backend_t target) {
        self.set_backend(target);
        struct BackendPack {
            ggml_backend_t target;
        } pack{target};
        detail::traverse_module<detail::VisitMode::ToBackend>(self, "", pack);
    }

    template <typename Self>
    ggml_backend_t backend(this const Self& self) noexcept {
        using DecayedSelf = std::remove_cvref_t<Self>;
        return detail::get_side_backend(&self, detail::type_tag<DecayedSelf>());
    }

    template <typename Self>
    void set_backend(this Self& self, ggml_backend_t target) {
        using DecayedSelf = std::remove_cvref_t<Self>;
        detail::set_side_backend(&self, detail::type_tag<DecayedSelf>(), target);
    }

    template <typename Self>
    ggml_backend_t resolve_backend(this const Self& self, const tensor::Context& context) noexcept {
        ggml_backend_t b = self.backend();
        return b ? b : context.backend();
    }

    template <typename Self>
    tensor::Context::BackendGuard enter_backend(this const Self& self, tensor::Context& context) noexcept {
        return context.use_backend(self.backend());
    }

    template <typename Self>
    std::shared_ptr<const io::StateDict> state_dict(this const Self& self) noexcept {
        using DecayedSelf = std::remove_cvref_t<Self>;
        return detail::get_side_state_dict(&self, detail::type_tag<DecayedSelf>());
    }

    template <typename Self>
    void attach_state_dict(this Self& self, std::shared_ptr<const io::StateDict> state) {
        if (!state) {
            throw std::invalid_argument("state dict cannot be null");
        }
        using DecayedSelf = std::remove_cvref_t<Self>;
        detail::set_side_state_dict(&self, detail::type_tag<DecayedSelf>(), std::move(state));
    }

    template <typename Self, typename Child>
    void register_module(this Self& self, std::string name, Child& child) {
        using DecayedSelf = std::remove_cvref_t<Self>;
        using DecayedChild = std::remove_cvref_t<Child>;
        static_assert(std::is_base_of_v<Module, DecayedChild>, "registered child must derive from nn::Module");
        const char* base_addr = reinterpret_cast<const char*>(&self);
        const char* child_addr = reinterpret_cast<const char*>(&child);
        const bool inside =
            child_addr >= base_addr && child_addr < (base_addr + sizeof(Self));
        const std::ptrdiff_t offset = inside ? (child_addr - base_addr) : 0;
        detail::register_dynamic_child(
            &self,
            detail::type_tag<DecayedSelf>(),
            std::move(name),
            static_cast<Module*>(&child),
            inside,
            offset,
            detail::make_child_thunks<DecayedChild>());
    }

    template <typename Self>
    void register_parameter(this Self& self, std::string name, Parameter& param) {
        using DecayedSelf = std::remove_cvref_t<Self>;
        const char* base_addr = reinterpret_cast<const char*>(&self);
        const char* param_addr = reinterpret_cast<const char*>(&param);
        const bool inside =
            param_addr >= base_addr && param_addr < (base_addr + sizeof(Self));
        const std::ptrdiff_t offset = inside ? (param_addr - base_addr) : 0;
        detail::register_dynamic_param(
            &self, detail::type_tag<DecayedSelf>(), std::move(name), &param, inside, offset);
    }

    template <typename Self>
    void register_buffer(this Self& self, std::string name, ggml_tensor* tensor) {
        using DecayedSelf = std::remove_cvref_t<Self>;
        detail::register_dynamic_buffer(
            &self, detail::type_tag<DecayedSelf>(), std::move(name), tensor);
    }
};

namespace detail {

template <VisitMode Mode, typename Field, typename Visitor>
void visit_field(std::string_view path, Field& field, Visitor& visitor) {
    using Decayed = std::remove_cvref_t<Field>;
    constexpr bool is_const = std::is_const_v<std::remove_reference_t<Field>>;

    if constexpr (std::is_same_v<Decayed, Parameter>) {
        if constexpr (Mode == VisitMode::Params) {
            (*visitor.fn)(path, field);
        }
    } else if constexpr (std::is_base_of_v<Module, Decayed>) {
        if constexpr (Mode == VisitMode::Modules) {
            (*visitor.fn)(path, field);
        } else if constexpr (Mode == VisitMode::ToBackend) {
            if constexpr (!is_const) {
                field.set_backend(visitor.target);
            }
        }
        traverse_module<Mode>(field, path, visitor);
    } else if constexpr (is_optional<Decayed>::value) {
        if (field.has_value()) {
            visit_field<Mode>(path, *field, visitor);
        }
    } else if constexpr (is_unique_ptr<Decayed>::value || is_shared_ptr<Decayed>::value) {
        if (field != nullptr) {
            visit_field<Mode>(path, *field, visitor);
        }
    } else if constexpr (is_vector<Decayed>::value || is_array<Decayed>::value) {
        for (std::size_t i = 0; i < field.size(); ++i) {
            visit_field<Mode>(join_path(path, std::to_string(i)), field[i], visitor);
        }
    } else if constexpr (is_string_map<Decayed>::value) {
        for (auto& kv : field) {
            visit_field<Mode>(join_path(path, kv.first), kv.second, visitor);
        }
    }
}

template <VisitMode Mode, typename Mod, typename Visitor>
void traverse_module(Mod& mod, std::string_view prefix, Visitor& visitor) {
    using Decayed = std::remove_cvref_t<Mod>;
    constexpr bool is_const = std::is_const_v<std::remove_reference_t<Mod>>;

    if constexpr (has_nn_visit_custom<Decayed, Mode, Visitor>) {
        mod.template _nn_visit_custom<Mode>(prefix, visitor);
    } else if constexpr (has_nn_visit_fields<Decayed>) {
        mod._nn_visit_fields([&](std::string_view field_name, auto& field) {
            visit_field<Mode>(join_path(prefix, field_name), field, visitor);
        });
    } else if constexpr (std::is_aggregate_v<Decayed> && !std::is_same_v<Decayed, Module>) {
        constexpr auto names = reflect::member_names<Decayed>();
        auto tup = reflect::tie_as_tuple(mod);
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            (visit_field<Mode>(join_path(prefix, names[Is]), std::get<Is>(tup), visitor), ...);
        }(std::make_index_sequence<names.size()>{});
    }

    if (has_any_side_state()) {
        const void* tid = type_tag<Decayed>();
        if constexpr (Mode == VisitMode::Params) {
            if constexpr (is_const) {
                visit_dynamic_const_params(mod, tid, prefix, &Visitor::call, &visitor);
            } else {
                visit_dynamic_params(mod, tid, prefix, &Visitor::call, &visitor);
            }
        } else if constexpr (Mode == VisitMode::Buffers) {
            visit_dynamic_buffers(mod, tid, prefix, &Visitor::call, &visitor);
        } else if constexpr (Mode == VisitMode::Modules) {
            if constexpr (is_const) {
                visit_dynamic_const_modules(mod, tid, prefix, &Visitor::call, &visitor);
            } else {
                visit_dynamic_modules(mod, tid, prefix, &Visitor::call, &visitor);
            }
        } else if constexpr (Mode == VisitMode::ToBackend) {
            if constexpr (!is_const) {
                set_dynamic_children_backend(mod, tid, visitor.target);
            }
        }
    }
}

template <typename Child>
DynamicChildThunk make_child_thunks() {
    DynamicChildThunk thunks;
    thunks.visit_params = [](Module& base, std::string_view prefix, void* visitor_ptr) {
        struct Wrapped {
            ErasedParamCallback cb;
            void* user;
        };
        struct Adapter {
            void* v;
            static void call(std::string_view p, Parameter& param, void* user) {
                Wrapped* wrapped = static_cast<Wrapped*>(static_cast<Adapter*>(user)->v);
                wrapped->cb(p, param, wrapped->user);
            }
            struct FnProxy {
                void* v;
                void operator()(std::string_view p, Parameter& param) const {
                    Wrapped* wrapped = static_cast<Wrapped*>(v);
                    wrapped->cb(p, param, wrapped->user);
                }
            } proxy;
            FnProxy* fn = &proxy;
        };
        Adapter adapter{visitor_ptr, {visitor_ptr}};
        Child& typed = static_cast<Child&>(base);
        traverse_module<VisitMode::Params>(typed, prefix, adapter);
    };
    thunks.visit_const_params = [](const Module& base, std::string_view prefix, void* visitor_ptr) {
        struct Wrapped {
            ErasedConstParamCallback cb;
            void* user;
        };
        struct Adapter {
            void* v;
            static void call(std::string_view p, const Parameter& param, void* user) {
                Wrapped* wrapped = static_cast<Wrapped*>(static_cast<Adapter*>(user)->v);
                wrapped->cb(p, param, wrapped->user);
            }
            struct FnProxy {
                void* v;
                void operator()(std::string_view p, const Parameter& param) const {
                    Wrapped* wrapped = static_cast<Wrapped*>(v);
                    wrapped->cb(p, param, wrapped->user);
                }
            } proxy;
            FnProxy* fn = &proxy;
        };
        Adapter adapter{visitor_ptr, {visitor_ptr}};
        const Child& typed = static_cast<const Child&>(base);
        traverse_module<VisitMode::Params>(typed, prefix, adapter);
    };
    thunks.visit_buffers = [](const Module& base, std::string_view prefix, void* visitor_ptr) {
        struct Wrapped {
            ErasedBufferCallback cb;
            void* user;
        };
        struct Adapter {
            void* v;
            static void call(std::string_view p, ggml_tensor* t, void* user) {
                Wrapped* wrapped = static_cast<Wrapped*>(static_cast<Adapter*>(user)->v);
                wrapped->cb(p, t, wrapped->user);
            }
        };
        Adapter adapter{visitor_ptr};
        const Child& typed = static_cast<const Child&>(base);
        traverse_module<VisitMode::Buffers>(typed, prefix, adapter);
    };
    thunks.visit_modules = [](Module& base, std::string_view prefix, void* visitor_ptr) {
        struct Wrapped {
            ErasedModuleCallback cb;
            void* user;
        };
        struct Adapter {
            void* v;
            static void call(std::string_view p, Module& m, void* user) {
                Wrapped* wrapped = static_cast<Wrapped*>(static_cast<Adapter*>(user)->v);
                wrapped->cb(p, m, wrapped->user);
            }
            struct FnProxy {
                void* v;
                void operator()(std::string_view p, Module& m) const {
                    Wrapped* wrapped = static_cast<Wrapped*>(v);
                    wrapped->cb(p, m, wrapped->user);
                }
            } proxy;
            FnProxy* fn = &proxy;
        };
        Adapter adapter{visitor_ptr, {visitor_ptr}};
        Child& typed = static_cast<Child&>(base);
        traverse_module<VisitMode::Modules>(typed, prefix, adapter);
    };
    thunks.visit_const_modules = [](const Module& base, std::string_view prefix, void* visitor_ptr) {
        struct Wrapped {
            ErasedConstModuleCallback cb;
            void* user;
        };
        struct Adapter {
            void* v;
            static void call(std::string_view p, const Module& m, void* user) {
                Wrapped* wrapped = static_cast<Wrapped*>(static_cast<Adapter*>(user)->v);
                wrapped->cb(p, m, wrapped->user);
            }
            struct FnProxy {
                void* v;
                void operator()(std::string_view p, const Module& m) const {
                    Wrapped* wrapped = static_cast<Wrapped*>(v);
                    wrapped->cb(p, m, wrapped->user);
                }
            } proxy;
            FnProxy* fn = &proxy;
        };
        Adapter adapter{visitor_ptr, {visitor_ptr}};
        const Child& typed = static_cast<const Child&>(base);
        traverse_module<VisitMode::Modules>(typed, prefix, adapter);
    };
    thunks.set_backend = [](Module& base, ggml_backend_t target) {
        struct BackendPack {
            ggml_backend_t target;
        } pack{target};
        Child& typed = static_cast<Child&>(base);
        typed.set_backend(target);
        traverse_module<VisitMode::ToBackend>(typed, "", pack);
    };
    return thunks;
}

} // namespace detail

} // namespace nn
