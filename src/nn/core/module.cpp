#include "nn/core/module.h"

#include <atomic>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nn::detail {
namespace {

struct DynamicParamEntry {
    std::string name;
    Parameter* ptr = nullptr;
    bool is_member_offset = false;
    std::ptrdiff_t offset = 0;

    Parameter* resolve(Module* owner) const noexcept {
        return is_member_offset
            ? reinterpret_cast<Parameter*>(reinterpret_cast<char*>(owner) + offset)
            : ptr;
    }
    const Parameter* resolve(const Module* owner) const noexcept {
        return is_member_offset
            ? reinterpret_cast<const Parameter*>(reinterpret_cast<const char*>(owner) + offset)
            : ptr;
    }
};

struct DynamicChildEntry {
    std::string name;
    Module* ptr = nullptr;
    bool is_member_offset = false;
    std::ptrdiff_t offset = 0;
    DynamicChildThunk thunks{};

    Module* resolve(Module* owner) const noexcept {
        return is_member_offset
            ? reinterpret_cast<Module*>(reinterpret_cast<char*>(owner) + offset)
            : ptr;
    }
    const Module* resolve(const Module* owner) const noexcept {
        return is_member_offset
            ? reinterpret_cast<const Module*>(reinterpret_cast<const char*>(owner) + offset)
            : ptr;
    }
};

struct ModuleSideState {
    ggml_backend_t backend = nullptr;
    std::shared_ptr<const io::StateDict> state_dict;
    std::vector<DynamicParamEntry> parameters;
    std::vector<std::pair<std::string, ggml_tensor*>> buffers;
    std::vector<DynamicChildEntry> children;
};

struct TypedSideEntry {
    const void* type_id = nullptr;
    ModuleSideState state;
};

struct SideRegistry {
    std::mutex mutex;
    std::atomic<size_t> active_count{0};
    std::unordered_map<const Module*, std::vector<TypedSideEntry>> entries;

    static SideRegistry& instance() {
        static SideRegistry reg;
        return reg;
    }

    void update_count() noexcept {
        active_count.store(entries.size(), std::memory_order_relaxed);
    }
};

thread_local std::pair<const Module*, const Module*> tls_last_assign{nullptr, nullptr};

void invalidate_last_assign(const Module* mod) noexcept {
    if (tls_last_assign.first == mod || tls_last_assign.second == mod) {
        tls_last_assign = {nullptr, nullptr};
    }
}

ModuleSideState* find_state(
    std::unordered_map<const Module*, std::vector<TypedSideEntry>>& entries,
    const Module* mod,
    const void* type_id) noexcept {
    const std::unordered_map<const Module*, std::vector<TypedSideEntry>>::iterator it =
        entries.find(mod);
    if (it == entries.end()) {
        return nullptr;
    }
    for (TypedSideEntry& entry : it->second) {
        if (entry.type_id == type_id) {
            return &entry.state;
        }
    }
    return nullptr;
}

ModuleSideState& find_or_create_state(
    std::unordered_map<const Module*, std::vector<TypedSideEntry>>& entries,
    const Module* mod,
    const void* type_id) {
    std::vector<TypedSideEntry>& vec = entries[mod];
    for (TypedSideEntry& entry : vec) {
        if (entry.type_id == type_id) {
            return entry.state;
        }
    }
    vec.push_back(TypedSideEntry{type_id, ModuleSideState{}});
    return vec.back().state;
}

void validate_segment_name(const std::string& name, const char* kind) {
    if (name.empty() || name.find('.') != std::string::npos) {
        throw std::invalid_argument(std::string("invalid ") + kind + " name: " + name);
    }
}

void ensure_unique_name(const ModuleSideState& state, const std::string& name) {
    for (const DynamicParamEntry& p : state.parameters) {
        if (p.name == name) throw std::invalid_argument("duplicate dynamic parameter name: " + name);
    }
    for (const DynamicChildEntry& c : state.children) {
        if (c.name == name) throw std::invalid_argument("duplicate dynamic module name: " + name);
    }
    for (const std::pair<std::string, ggml_tensor*>& b : state.buffers) {
        if (b.first == name) throw std::invalid_argument("duplicate dynamic buffer name: " + name);
    }
}

} // namespace

bool has_any_side_state() noexcept {
    return SideRegistry::instance().active_count.load(std::memory_order_relaxed) != 0;
}

void erase_side_state(const Module* mod) noexcept {
    invalidate_last_assign(mod);
    SideRegistry& reg = SideRegistry::instance();
    if (reg.active_count.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(reg.mutex);
    reg.entries.erase(mod);
    reg.update_count();
}

void move_side_state(const Module* from, Module* to) noexcept {
    invalidate_last_assign(from);
    invalidate_last_assign(to);
    SideRegistry& reg = SideRegistry::instance();
    if (reg.active_count.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(reg.mutex);
    const std::unordered_map<const Module*, std::vector<TypedSideEntry>>::iterator it =
        reg.entries.find(from);
    if (it == reg.entries.end()) {
        return;
    }
    std::vector<TypedSideEntry> moved = std::move(it->second);
    reg.entries.erase(it);
    std::vector<TypedSideEntry>& dst = reg.entries[to];
    for (TypedSideEntry& entry : moved) {
        dst.push_back(std::move(entry));
    }
    reg.update_count();
}

void assign_side_state(const Module* from, Module* to) noexcept {
    if (from == to) {
        return;
    }
    if (tls_last_assign.first == from && tls_last_assign.second == to) {
        return;
    }
    tls_last_assign = {from, to};

    SideRegistry& reg = SideRegistry::instance();
    if (reg.active_count.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(reg.mutex);
    reg.entries.erase(to);
    const std::unordered_map<const Module*, std::vector<TypedSideEntry>>::iterator it =
        reg.entries.find(from);
    if (it != reg.entries.end()) {
        std::vector<TypedSideEntry> moved = std::move(it->second);
        reg.entries.erase(it);
        reg.entries.emplace(to, std::move(moved));
    }
    reg.update_count();
}

ggml_backend_t get_side_backend(const Module* mod, const void* type_id) noexcept {
    SideRegistry& reg = SideRegistry::instance();
    if (reg.active_count.load(std::memory_order_relaxed) == 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(reg.mutex);
    const ModuleSideState* st = find_state(reg.entries, mod, type_id);
    return st == nullptr ? nullptr : st->backend;
}

void set_side_backend(Module* mod, const void* type_id, ggml_backend_t target) {
    invalidate_last_assign(mod);
    SideRegistry& reg = SideRegistry::instance();
    std::lock_guard<std::mutex> lock(reg.mutex);
    if (target == nullptr) {
        ModuleSideState* st = find_state(reg.entries, mod, type_id);
        if (st != nullptr) {
            st->backend = nullptr;
        }
        return;
    }
    find_or_create_state(reg.entries, mod, type_id).backend = target;
    reg.update_count();
}

std::shared_ptr<const io::StateDict> get_side_state_dict(
    const Module* mod, const void* type_id) noexcept {
    SideRegistry& reg = SideRegistry::instance();
    if (reg.active_count.load(std::memory_order_relaxed) == 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(reg.mutex);
    const ModuleSideState* st = find_state(reg.entries, mod, type_id);
    return st == nullptr ? nullptr : st->state_dict;
}

void set_side_state_dict(
    Module* mod, const void* type_id, std::shared_ptr<const io::StateDict> state) {
    invalidate_last_assign(mod);
    SideRegistry& reg = SideRegistry::instance();
    std::lock_guard<std::mutex> lock(reg.mutex);
    find_or_create_state(reg.entries, mod, type_id).state_dict = std::move(state);
    reg.update_count();
}

void register_dynamic_param(
    Module* mod,
    const void* type_id,
    std::string name,
    Parameter* ptr,
    bool is_member_offset,
    std::ptrdiff_t offset) {
    invalidate_last_assign(mod);
    validate_segment_name(name, "parameter");
    SideRegistry& reg = SideRegistry::instance();
    std::lock_guard<std::mutex> lock(reg.mutex);
    ModuleSideState& state = find_or_create_state(reg.entries, mod, type_id);
    ensure_unique_name(state, name);
    state.parameters.push_back(DynamicParamEntry{std::move(name), ptr, is_member_offset, offset});
    reg.update_count();
}

void register_dynamic_buffer(
    Module* mod, const void* type_id, std::string name, ggml_tensor* tensor) {
    invalidate_last_assign(mod);
    validate_segment_name(name, "buffer");
    SideRegistry& reg = SideRegistry::instance();
    std::lock_guard<std::mutex> lock(reg.mutex);
    ModuleSideState& state = find_or_create_state(reg.entries, mod, type_id);
    for (const DynamicParamEntry& p : state.parameters) {
        if (p.name == name) throw std::invalid_argument("buffer and parameter names must be unique");
    }
    for (const DynamicChildEntry& c : state.children) {
        if (c.name == name) throw std::invalid_argument("buffer and module names must be unique");
    }
    for (std::pair<std::string, ggml_tensor*>& b : state.buffers) {
        if (b.first == name) {
            b.second = tensor;
            return;
        }
    }
    state.buffers.emplace_back(std::move(name), tensor);
    reg.update_count();
}

void register_dynamic_child(
    Module* mod,
    const void* type_id,
    std::string name,
    Module* child_ptr,
    bool is_member_offset,
    std::ptrdiff_t offset,
    DynamicChildThunk thunks) {
    invalidate_last_assign(mod);
    validate_segment_name(name, "module");
    SideRegistry& reg = SideRegistry::instance();
    std::lock_guard<std::mutex> lock(reg.mutex);
    ModuleSideState& state = find_or_create_state(reg.entries, mod, type_id);
    ensure_unique_name(state, name);
    state.children.push_back(
        DynamicChildEntry{std::move(name), child_ptr, is_member_offset, offset, thunks});
    reg.update_count();
}

namespace {

template <typename EntryVec>
void snapshot_entries(
    const Module* mod,
    const void* type_id,
    std::vector<DynamicParamEntry>* params_out,
    std::vector<std::pair<std::string, ggml_tensor*>>* bufs_out,
    EntryVec* children_out) {
    SideRegistry& reg = SideRegistry::instance();
    if (reg.active_count.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(reg.mutex);
    const ModuleSideState* st = find_state(reg.entries, mod, type_id);
    if (st == nullptr) {
        return;
    }
    if (params_out) *params_out = st->parameters;
    if (bufs_out) *bufs_out = st->buffers;
    if (children_out) *children_out = st->children;
}

} // namespace

void visit_dynamic_params(
    Module& mod,
    const void* type_id,
    std::string_view prefix,
    ErasedParamCallback cb,
    void* user) {
    std::vector<DynamicParamEntry> params;
    std::vector<DynamicChildEntry> children;
    snapshot_entries(&mod, type_id, &params, nullptr, &children);
    for (const DynamicParamEntry& p : params) {
        if (Parameter* ptr = p.resolve(&mod)) {
            cb(join_path(prefix, p.name), *ptr, user);
        }
    }
    struct Wrapped {
        ErasedParamCallback cb;
        void* user;
    } wrapped{cb, user};
    for (const DynamicChildEntry& c : children) {
        if (Module* child = c.resolve(&mod); child && c.thunks.visit_params) {
            c.thunks.visit_params(*child, join_path(prefix, c.name), &wrapped);
        }
    }
}

void visit_dynamic_const_params(
    const Module& mod,
    const void* type_id,
    std::string_view prefix,
    ErasedConstParamCallback cb,
    void* user) {
    std::vector<DynamicParamEntry> params;
    std::vector<DynamicChildEntry> children;
    snapshot_entries(&mod, type_id, &params, nullptr, &children);
    for (const DynamicParamEntry& p : params) {
        if (const Parameter* ptr = p.resolve(&mod)) {
            cb(join_path(prefix, p.name), *ptr, user);
        }
    }
    struct Wrapped {
        ErasedConstParamCallback cb;
        void* user;
    } wrapped{cb, user};
    for (const DynamicChildEntry& c : children) {
        if (const Module* child = c.resolve(&mod); child && c.thunks.visit_const_params) {
            c.thunks.visit_const_params(*child, join_path(prefix, c.name), &wrapped);
        }
    }
}

void visit_dynamic_buffers(
    const Module& mod,
    const void* type_id,
    std::string_view prefix,
    ErasedBufferCallback cb,
    void* user) {
    std::vector<std::pair<std::string, ggml_tensor*>> bufs;
    std::vector<DynamicChildEntry> children;
    snapshot_entries(&mod, type_id, nullptr, &bufs, &children);
    for (const std::pair<std::string, ggml_tensor*>& b : bufs) {
        cb(join_path(prefix, b.first), b.second, user);
    }
    struct Wrapped {
        ErasedBufferCallback cb;
        void* user;
    } wrapped{cb, user};
    for (const DynamicChildEntry& c : children) {
        if (const Module* child = c.resolve(&mod); child && c.thunks.visit_buffers) {
            c.thunks.visit_buffers(*child, join_path(prefix, c.name), &wrapped);
        }
    }
}

void visit_dynamic_modules(
    Module& mod,
    const void* type_id,
    std::string_view prefix,
    ErasedModuleCallback cb,
    void* user) {
    std::vector<DynamicChildEntry> children;
    snapshot_entries(&mod, type_id, nullptr, nullptr, &children);
    struct Wrapped {
        ErasedModuleCallback cb;
        void* user;
    } wrapped{cb, user};
    for (const DynamicChildEntry& c : children) {
        if (Module* child = c.resolve(&mod)) {
            const std::string child_path = join_path(prefix, c.name);
            cb(child_path, *child, user);
            if (c.thunks.visit_modules) {
                c.thunks.visit_modules(*child, child_path, &wrapped);
            }
        }
    }
}

void visit_dynamic_const_modules(
    const Module& mod,
    const void* type_id,
    std::string_view prefix,
    ErasedConstModuleCallback cb,
    void* user) {
    std::vector<DynamicChildEntry> children;
    snapshot_entries(&mod, type_id, nullptr, nullptr, &children);
    struct Wrapped {
        ErasedConstModuleCallback cb;
        void* user;
    } wrapped{cb, user};
    for (const DynamicChildEntry& c : children) {
        if (const Module* child = c.resolve(&mod)) {
            const std::string child_path = join_path(prefix, c.name);
            cb(child_path, *child, user);
            if (c.thunks.visit_const_modules) {
                c.thunks.visit_const_modules(*child, child_path, &wrapped);
            }
        }
    }
}

void set_dynamic_children_backend(Module& mod, const void* type_id, ggml_backend_t target) {
    std::vector<DynamicChildEntry> children;
    snapshot_entries(&mod, type_id, nullptr, nullptr, &children);
    for (const DynamicChildEntry& c : children) {
        if (Module* child = c.resolve(&mod); child && c.thunks.set_backend) {
            c.thunks.set_backend(*child, target);
        }
    }
}

} // namespace nn::detail
