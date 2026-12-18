#pragma once

#include "nn/core/module.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nn {

template <typename T>
class ModuleDict final : public Module {
public:
    ModuleDict() = default;
    ~ModuleDict() = default;
    ModuleDict(ModuleDict&&) noexcept = default;
    ModuleDict& operator=(ModuleDict&&) noexcept = default;

    template <typename... Args>
    T& emplace(std::string name, Args&&... args) {
        if (name.empty() || name.find('.') != std::string::npos) {
            throw std::invalid_argument("module dictionary key must be one path segment");
        }
        if (index_.find(name) != index_.end()) {
            throw std::invalid_argument("duplicate module dictionary key: " + name);
        }
        std::unique_ptr<T> item = std::make_unique<T>(std::forward<Args>(args)...);
        T& ref = *item;
        const size_t pos = items_.size();
        index_.emplace(name, pos);
        items_.emplace_back(std::move(name), std::move(item));
        return ref;
    }

    T& at(const std::string& name) { return *items_.at(index_.at(name)).second; }
    const T& at(const std::string& name) const { return *items_.at(index_.at(name)).second; }
    bool contains(const std::string& name) const { return index_.find(name) != index_.end(); }
    size_t size() const noexcept { return items_.size(); }
    bool empty() const noexcept { return items_.empty(); }

    void clear() noexcept {
        index_.clear();
        items_.clear();
    }

    template <typename Self, typename Fn>
    void _nn_visit_fields(this Self& self, Fn&& fn) {
        for (const std::pair<std::string, std::unique_ptr<T>>& entry : self.items_) {
            if constexpr (std::is_const_v<std::remove_reference_t<Self>>) {
                fn(entry.first, static_cast<const T&>(*entry.second));
            } else {
                fn(entry.first, *entry.second);
            }
        }
    }

private:
    std::vector<std::pair<std::string, std::unique_ptr<T>>> items_;
    std::unordered_map<std::string, size_t> index_;
};

} // namespace nn
