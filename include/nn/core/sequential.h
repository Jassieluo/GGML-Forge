#pragma once

#include "nn/core/module.h"
#include "tensor/tensor.h"

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace nn {

class Sequential final : public Module {
public:
    Sequential() = default;
    ~Sequential() = default;
    Sequential(Sequential&&) noexcept = default;
    Sequential& operator=(Sequential&&) noexcept = default;

    template <typename T, typename... Args>
    T& emplace_back(Args&&... args) {
        return add<T>(std::to_string(steps_.size()), std::forward<Args>(args)...);
    }

    template <typename T, typename... Args>
    T& add(std::string name, Args&&... args) {
        static_assert(std::is_base_of_v<Module, T>, "nn::Sequential::add<T> requires T : nn::Module");
        if (name.empty() || name.find('.') != std::string::npos) {
            throw std::invalid_argument("nn::Sequential step name must be one path segment");
        }
        std::unique_ptr<ModuleStep<T>> step =
            std::make_unique<ModuleStep<T>>(std::move(name), std::forward<Args>(args)...);
        T& ref = step->mod;
        steps_.push_back(std::move(step));
        return ref;
    }

    void emplace_back(std::function<tensor::Tensor(tensor::Context&, tensor::Tensor)> fn) {
        add(std::to_string(steps_.size()), std::move(fn));
    }

    void add(std::string name, std::function<tensor::Tensor(tensor::Context&, tensor::Tensor)> fn) {
        if (!fn) {
            throw std::invalid_argument("nn::Sequential step function cannot be null");
        }
        steps_.push_back(std::make_unique<FnStep>(std::move(name), std::move(fn)));
    }

    tensor::Tensor forward(tensor::Context& ctx, tensor::Tensor input) {
        tensor::Context::BackendGuard guard = enter_backend(ctx);
        tensor::Tensor cur = std::move(input);
        for (const std::unique_ptr<StepBase>& step : steps_) {
            cur = step->run(ctx, std::move(cur));
        }
        return cur;
    }

    size_t size() const noexcept { return steps_.size(); }
    bool empty() const noexcept { return steps_.empty(); }

    void clear() noexcept {
        steps_.clear();
    }

    template <detail::VisitMode Mode, typename Visitor>
    void _nn_visit_custom(this auto& self, std::string_view prefix, Visitor& visitor) {
        constexpr bool is_const = std::is_const_v<std::remove_reference_t<decltype(self)>>;
        for (const std::unique_ptr<StepBase>& step : self.steps_) {
            if constexpr (is_const) {
                static_cast<const StepBase*>(step.get())->template visit<Mode>(prefix, visitor);
            } else {
                step->template visit<Mode>(prefix, visitor);
            }
        }
    }

private:
    struct StepBase {
        std::string name;
        explicit StepBase(std::string n) : name(std::move(n)) {}
        virtual ~StepBase() = default;
        virtual tensor::Tensor run(tensor::Context& ctx, tensor::Tensor input) = 0;

        template <detail::VisitMode Mode, typename Visitor>
        void visit(std::string_view prefix, Visitor& visitor) {
            if constexpr (Mode == detail::VisitMode::Params) {
                if constexpr (requires { visitor.fn; }) {
                    visit_params(prefix, [&](std::string_view p, Parameter& param) {
                        (*visitor.fn)(p, param);
                    });
                }
            } else if constexpr (Mode == detail::VisitMode::Modules) {
                if constexpr (requires { visitor.fn; }) {
                    visit_modules(prefix, [&](std::string_view p, Module& m) {
                        (*visitor.fn)(p, m);
                    });
                }
            } else if constexpr (Mode == detail::VisitMode::Buffers) {
                visit_buffers(prefix, [&](std::string_view p, ggml_tensor* t) {
                    Visitor::call(p, t, &visitor);
                });
            } else if constexpr (Mode == detail::VisitMode::ToBackend) {
                set_backend(visitor.target);
            }
        }

        template <detail::VisitMode Mode, typename Visitor>
        void visit(std::string_view prefix, Visitor& visitor) const {
            if constexpr (Mode == detail::VisitMode::Params) {
                visit_const_params(prefix, [&](std::string_view p, const Parameter& param) {
                    (*visitor.fn)(p, param);
                });
            } else if constexpr (Mode == detail::VisitMode::Modules) {
                visit_const_modules(prefix, [&](std::string_view p, const Module& m) {
                    (*visitor.fn)(p, m);
                });
            } else if constexpr (Mode == detail::VisitMode::Buffers) {
                visit_buffers(prefix, [&](std::string_view p, ggml_tensor* t) {
                    Visitor::call(p, t, &visitor);
                });
            }
        }

        virtual void visit_params(
            std::string_view prefix,
            const std::function<void(std::string_view, Parameter&)>& fn) = 0;
        virtual void visit_const_params(
            std::string_view prefix,
            const std::function<void(std::string_view, const Parameter&)>& fn) const = 0;
        virtual void visit_buffers(
            std::string_view prefix,
            const std::function<void(std::string_view, ggml_tensor*)>& fn) const = 0;
        virtual void visit_modules(
            std::string_view prefix,
            const std::function<void(std::string_view, Module&)>& fn) = 0;
        virtual void visit_const_modules(
            std::string_view prefix,
            const std::function<void(std::string_view, const Module&)>& fn) const = 0;
        virtual void set_backend(ggml_backend_t target) = 0;
    };

    template <typename T>
    struct ModuleStep final : StepBase {
        T mod;

        template <typename... Args>
        explicit ModuleStep(std::string n, Args&&... args)
            : StepBase(std::move(n)), mod(std::forward<Args>(args)...) {}

        tensor::Tensor run(tensor::Context& ctx, tensor::Tensor input) override {
            tensor::Context::BackendGuard guard = mod.enter_backend(ctx);
            return mod.forward(ctx, std::move(input));
        }

        void visit_params(
            std::string_view prefix,
            const std::function<void(std::string_view, Parameter&)>& fn) override {
            const std::string child_path = detail::join_path(prefix, name);
            mod.for_each_parameter([&](std::string_view sub, Parameter& p) {
                fn(detail::join_path(child_path, sub), p);
            });
        }

        void visit_const_params(
            std::string_view prefix,
            const std::function<void(std::string_view, const Parameter&)>& fn) const override {
            const std::string child_path = detail::join_path(prefix, name);
            mod.for_each_parameter([&](std::string_view sub, const Parameter& p) {
                fn(detail::join_path(child_path, sub), p);
            });
        }

        void visit_buffers(
            std::string_view prefix,
            const std::function<void(std::string_view, ggml_tensor*)>& fn) const override {
            const std::string child_path = detail::join_path(prefix, name);
            mod.for_each_buffer([&](std::string_view sub, ggml_tensor* t) {
                fn(detail::join_path(child_path, sub), t);
            });
        }

        void visit_modules(
            std::string_view prefix,
            const std::function<void(std::string_view, Module&)>& fn) override {
            const std::string child_path = detail::join_path(prefix, name);
            mod.for_each_module([&](std::string_view sub, Module& m) {
                fn(detail::join_path(child_path, sub), m);
            });
        }

        void visit_const_modules(
            std::string_view prefix,
            const std::function<void(std::string_view, const Module&)>& fn) const override {
            const std::string child_path = detail::join_path(prefix, name);
            mod.for_each_module([&](std::string_view sub, const Module& m) {
                fn(detail::join_path(child_path, sub), m);
            });
        }

        void set_backend(ggml_backend_t target) override {
            mod.to(target);
        }
    };

    struct FnStep final : StepBase {
        std::function<tensor::Tensor(tensor::Context&, tensor::Tensor)> fn;

        FnStep(std::string n, std::function<tensor::Tensor(tensor::Context&, tensor::Tensor)> f)
            : StepBase(std::move(n)), fn(std::move(f)) {}

        tensor::Tensor run(tensor::Context& ctx, tensor::Tensor input) override {
            return fn(ctx, std::move(input));
        }

        void visit_params(std::string_view, const std::function<void(std::string_view, Parameter&)>&) override {}
        void visit_const_params(std::string_view, const std::function<void(std::string_view, const Parameter&)>&) const override {}
        void visit_buffers(std::string_view, const std::function<void(std::string_view, ggml_tensor*)>&) const override {}
        void visit_modules(std::string_view, const std::function<void(std::string_view, Module&)>&) override {}
        void visit_const_modules(std::string_view, const std::function<void(std::string_view, const Module&)>&) const override {}
        void set_backend(ggml_backend_t) override {}
    };

    std::vector<std::unique_ptr<StepBase>> steps_;
};

} // namespace nn
