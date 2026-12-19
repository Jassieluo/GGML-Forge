#include "tensor/context.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace tensor {

namespace {

int64_t checked_numel(const Shape& shape) {
    int64_t total = 1;
    for (int64_t d : shape) {
        if (d < 0) {
            throw std::invalid_argument("tensor::Tensor: negative dimension in shape");
        }
        total *= d;
    }
    return total;
}

Shape infer_pt_shape(const ggml_tensor* raw) {
    const int n = ggml_n_dims(raw);
    Shape pt(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        pt[static_cast<size_t>(i)] = raw->ne[n - 1 - i];
    }
    return pt;
}

Shape to_ggml_dims_4d(const Shape& pt) {
    const int64_t total = checked_numel(pt);
    (void)total;
    if (pt.empty()) {
        return {1};
    }
    if (pt.size() <= GGML_MAX_DIMS) {
        Shape g(pt.size());
        for (size_t i = 0; i < pt.size(); ++i) {
            g[i] = pt[pt.size() - 1 - i];
        }
        return g;
    }
    const size_t n = pt.size();
    int64_t outer = 1;
    for (size_t i = 0; i <= n - 4; ++i) {
        outer *= pt[i];
    }
    return {pt[n - 1], pt[n - 2], pt[n - 3], outer};
}

ggml_tensor* reshape_raw_to_ggml_4d(
    ggml_context* ctx, ggml_tensor* raw, int64_t d0, int64_t d1, int64_t d2, int64_t d3
) {
    return ggml_reshape_4d(ctx, raw, d3, d2, d1, d0);
}

ggml_tensor* repeat_axis_raw(
    ggml_context* gctx, ggml_tensor* raw, const Shape& cur, size_t axis, int64_t count
) {
    int64_t outer = 1;
    int64_t inner = 1;
    for (size_t i = 0; i < axis; ++i) outer *= cur[i];
    for (size_t i = axis + 1; i < cur.size(); ++i) inner *= cur[i];
    const int64_t extent = cur[axis];
    ggml_tensor* r3 = ggml_reshape_3d(gctx, raw, inner, extent, outer);
    return ggml_repeat_4d(gctx, r3, inner, extent * count, outer, 1);
}

Tensor resolve_binary_shapes(const Tensor& a, const Tensor& b, int op_kind) {
    const Shape& sa = a.shape();
    const Shape& sb = b.shape();
    const size_t rank = std::max(sa.size(), sb.size());
    Shape pa(rank, 1);
    Shape pb(rank, 1);
    Shape out_shape(rank, 1);
    for (size_t i = 0; i < sa.size(); ++i) {
        pa[rank - sa.size() + i] = sa[i];
    }
    for (size_t i = 0; i < sb.size(); ++i) {
        pb[rank - sb.size() + i] = sb[i];
    }
    for (size_t i = 0; i < rank; ++i) {
        if (pa[i] != pb[i] && pa[i] != 1 && pb[i] != 1) {
            throw std::invalid_argument("tensor::Tensor binary op: incompatible broadcast shapes");
        }
        out_shape[i] = std::max(pa[i], pb[i]);
    }

    Context& ctx = *a.ctx();
    ggml_tensor* ra = a.contiguous().raw();
    ggml_tensor* rb = b.contiguous().raw();

    auto coalesce = [](Shape& la, Shape& lb, Shape& lout) {
        Shape na, nb, nout;
        for (size_t i = 0; i < lout.size(); ++i) {
            if (la[i] == 1 && lb[i] == 1) {
                continue;
            }
            const bool ba = (la[i] == 1);
            const bool bb = (lb[i] == 1);
            if (!nout.empty()) {
                const bool prev_ba = (na.back() == 1);
                const bool prev_bb = (nb.back() == 1);
                if (ba == prev_ba && bb == prev_bb) {
                    na.back() *= la[i];
                    nb.back() *= lb[i];
                    nout.back() *= lout[i];
                    continue;
                }
            }
            na.push_back(la[i]);
            nb.push_back(lb[i]);
            nout.push_back(lout[i]);
        }
        if (nout.empty()) {
            na = {1};
            nb = {1};
            nout = {1};
        }
        la = std::move(na);
        lb = std::move(nb);
        lout = std::move(nout);
    };

    Shape ca = pa;
    Shape cb = pb;
    Shape cout = out_shape;
    const bool same_shape = (pa == pb);
    if (!same_shape || rank > GGML_MAX_DIMS) {
        coalesce(ca, cb, cout);
    }

    while (cout.size() > GGML_MAX_DIMS) {
        size_t axis = 0;
        for (size_t i = 0; i < cout.size(); ++i) {
            if (ca[i] != cout[i] || cb[i] != cout[i]) {
                axis = i;
                break;
            }
        }
        if (ca[axis] == 1 && cout[axis] > 1) {
            ra = repeat_axis_raw(ctx.native_handle(), ra, ca, axis, cout[axis]);
            ca[axis] = cout[axis];
        } else {
            rb = repeat_axis_raw(ctx.native_handle(), rb, cb, axis, cout[axis]);
            cb[axis] = cout[axis];
        }
        coalesce(ca, cb, cout);
    }

    const bool commutative = (op_kind == 0 || op_kind == 2);
    bool a_covers_out = (ca == cout);
    bool b_covers_out = (cb == cout);

    if (!a_covers_out && b_covers_out && commutative) {
        std::swap(ra, rb);
        std::swap(ca, cb);
        std::swap(a_covers_out, b_covers_out);
    }

    ggml_context* gctx = ctx.native_handle();
    auto pack_to_shape = [&](ggml_tensor* raw, const Shape& s) -> ggml_tensor* {
        const size_t dim_count = s.size();
        int64_t g[4] = {1, 1, 1, 1};
        for (size_t i = 0; i < dim_count; ++i) {
            g[i] = s[dim_count - 1 - i];
        }
        if (raw->ne[0] == g[0] && raw->ne[1] == g[1] &&
            raw->ne[2] == g[2] && raw->ne[3] == g[3]) {
            return raw;
        }
        switch (dim_count) {
            case 1: return ggml_reshape_1d(gctx, raw, g[0]);
            case 2: return ggml_reshape_2d(gctx, raw, g[0], g[1]);
            case 3: return ggml_reshape_3d(gctx, raw, g[0], g[1], g[2]);
            default: return ggml_reshape_4d(gctx, raw, g[0], g[1], g[2], g[3]);
        }
    };

    const size_t M = cout.size();
    ggml_tensor* ga = pack_to_shape(ra, ca);
    ggml_tensor* gb = pack_to_shape(rb, cb);

    if (!a_covers_out) {
        int64_t gout[4] = {1, 1, 1, 1};
        for (size_t i = 0; i < M; ++i) {
            gout[i] = cout[M - 1 - i];
        }
        ga = ggml_repeat_4d(gctx, ga, gout[0], gout[1], gout[2], gout[3]);
    }

    ggml_tensor* res = nullptr;
    switch (op_kind) {
        case 0: res = ggml_add(gctx, ga, gb); break;
        case 1: res = ggml_sub(gctx, ga, gb); break;
        case 2: res = ggml_mul(gctx, ga, gb); break;
        case 3: res = ggml_div(gctx, ga, gb); break;
        default: throw std::logic_error("tensor::Tensor binary op: invalid op kind");
    }
    if (out_shape.size() <= GGML_MAX_DIMS && cout != out_shape) {
        res = pack_to_shape(res, out_shape);
    }
    return Tensor::from_ggml(ctx, res, std::move(out_shape));
}

} // namespace

Tensor::Tensor(Context* ctx, ggml_tensor* raw, Shape shape, bool contiguous)
    : raw_(raw),
      storage_(ctx != nullptr ? ctx->storage() : std::shared_ptr<detail::ContextStorage>{}),
      shape_(std::move(shape)),
      contiguous_(contiguous) {}

Context* Tensor::ctx() const noexcept {
    std::shared_ptr<detail::ContextStorage> st = storage_.lock();
    return st != nullptr ? st->owner : nullptr;
}

Tensor Tensor::from_ggml(Context& ctx, ggml_tensor* raw) {
    if (raw == nullptr) {
        throw std::invalid_argument("tensor::Tensor::from_ggml: raw tensor cannot be null");
    }
    return Tensor(&ctx, raw, infer_pt_shape(raw), ggml_is_contiguous(raw));
}

Tensor Tensor::from_ggml(Context& ctx, ggml_tensor* raw, Shape pt_shape) {
    if (raw == nullptr) {
        throw std::invalid_argument("tensor::Tensor::from_ggml: raw tensor cannot be null");
    }
    const int64_t total = checked_numel(pt_shape);
    if (total != ggml_nelements(raw)) {
        throw std::invalid_argument(
            "tensor::Tensor::from_ggml: logical shape numel (" + std::to_string(total) +
            ") does not match raw tensor elements (" + std::to_string(ggml_nelements(raw)) + ")");
    }
    return Tensor(&ctx, raw, std::move(pt_shape), ggml_is_contiguous(raw));
}

Tensor Tensor::create(Context& ctx, const std::string& name, const Shape& pt_shape, ggml_type type) {
    return ctx.empty(name, pt_shape, type);
}

Context& Tensor::require_ctx(const char* op_name) const {
    Context* c = ctx();
    if (!defined() || c == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": undefined or context-less tensor");
    }
    return *c;
}

int Tensor::normalize_dim(int dim, bool allow_end) const {
    const int limit = ndim() + (allow_end ? 1 : 0);
    int d = dim;
    if (d < 0) {
        d += limit;
    }
    if (d < 0 || d >= limit) {
        throw std::out_of_range("tensor::Tensor: dimension out of range");
    }
    return d;
}

void Tensor::check_same_context(const Tensor& a, const Tensor& b, const char* op) {
    if (!a.defined() || !b.defined() || a.ctx() == nullptr || b.ctx() == nullptr) {
        throw std::invalid_argument(std::string(op) + ": operand tensor is undefined");
    }
    if (a.ctx() != b.ctx()) {
        throw std::invalid_argument(std::string(op) + ": operands belong to different tensor::Context instances");
    }
}

int64_t Tensor::size(int dim) const {
    return shape_[static_cast<size_t>(normalize_dim(dim))];
}

int64_t Tensor::numel() const noexcept {
    if (raw_ == nullptr) {
        return 0;
    }
    int64_t total = 1;
    for (int64_t d : shape_) {
        total *= d;
    }
    return total;
}

bool Tensor::is_contiguous() const noexcept {
    return raw_ != nullptr && contiguous_ && ggml_is_contiguous(raw_);
}

Tensor Tensor::contiguous() const {
    Context& ctx = require_ctx("tensor::Tensor::contiguous");
    if (is_contiguous()) {
        return *this;
    }
    ggml_tensor* c = ggml_cont(ctx.native_handle(), raw_);
    return Tensor(&ctx, c, shape_, true);
}

Tensor Tensor::clone() const {
    Context& ctx = require_ctx("tensor::Tensor::clone");
    ggml_tensor* c = ggml_dup(ctx.native_handle(), contiguous().raw());
    return Tensor(&ctx, c, shape_, true);
}

Tensor Tensor::pin(ggml_backend_t target) const {
    Context& ctx = require_ctx("tensor::Tensor::pin");
    ctx.pin_backend(raw_, target);
    return *this;
}

ggml_tensor* Tensor::as_ggml_1d() const {
    Context& ctx = require_ctx("tensor::Tensor::as_ggml_1d");
    ggml_tensor* r = contiguous().raw();
    const int64_t n = numel();
    if (r->ne[0] == n && r->ne[1] == 1 && r->ne[2] == 1 && r->ne[3] == 1) {
        return r;
    }
    return ggml_reshape_1d(ctx.native_handle(), r, n);
}

ggml_tensor* Tensor::as_ggml_2d() const {
    Context& ctx = require_ctx("tensor::Tensor::as_ggml_2d");
    ggml_tensor* r = contiguous().raw();
    if (shape_.empty()) {
        return ggml_reshape_2d(ctx.native_handle(), r, 1, 1);
    }
    const int64_t last = shape_.back();
    const int64_t outer = numel() / std::max<int64_t>(1, last);
    if (r->ne[0] == last && r->ne[1] == outer && r->ne[2] == 1 && r->ne[3] == 1) {
        return r;
    }
    return ggml_reshape_2d(ctx.native_handle(), r, last, outer);
}

ggml_tensor* Tensor::as_ggml_3d() const {
    if (ndim() < 3) {
        throw std::invalid_argument("tensor::Tensor::as_ggml_3d: requires at least 3 dimensions");
    }
    Context& ctx = require_ctx("tensor::Tensor::as_ggml_3d");
    ggml_tensor* r = contiguous().raw();
    const size_t n = shape_.size();
    int64_t outer = 1;
    for (size_t i = 0; i <= n - 3; ++i) {
        outer *= shape_[i];
    }
    const int64_t d1 = shape_[n - 2];
    const int64_t d2 = shape_[n - 1];
    if (r->ne[0] == d2 && r->ne[1] == d1 && r->ne[2] == outer && r->ne[3] == 1) {
        return r;
    }
    return ggml_reshape_3d(ctx.native_handle(), r, d2, d1, outer);
}

ggml_tensor* Tensor::as_ggml_4d() const {
    if (ndim() < 4) {
        throw std::invalid_argument("tensor::Tensor::as_ggml_4d: requires at least 4 dimensions");
    }
    Context& ctx = require_ctx("tensor::Tensor::as_ggml_4d");
    ggml_tensor* r = contiguous().raw();
    const Shape g = to_ggml_dims_4d(shape_);
    if (r->ne[0] == g[0] && r->ne[1] == g[1] && r->ne[2] == g[2] && r->ne[3] == g[3]) {
        return r;
    }
    return ggml_reshape_4d(ctx.native_handle(), r, g[0], g[1], g[2], g[3]);
}

ggml_tensor* Tensor::as_ggml_nd() const {
    const int n = ndim();
    if (n <= 1) return as_ggml_1d();
    if (n == 2) return as_ggml_2d();
    if (n == 3) return as_ggml_3d();
    if (n == 4) return as_ggml_4d();
    throw std::invalid_argument(
        "tensor::Tensor::as_ggml_nd: tensor rank exceeds 4; flatten before lowering to ggml");
}

Tensor Tensor::reshape(Shape new_shape) const {
    Context& ctx = require_ctx("tensor::Tensor::reshape");
    const int64_t total = numel();
    int infer_idx = -1;
    int64_t known_prod = 1;
    for (size_t i = 0; i < new_shape.size(); ++i) {
        if (new_shape[i] == -1) {
            if (infer_idx != -1) {
                throw std::invalid_argument("tensor::Tensor::reshape: only one -1 dimension allowed");
            }
            infer_idx = static_cast<int>(i);
        } else if (new_shape[i] < 0) {
            throw std::invalid_argument("tensor::Tensor::reshape: negative dimension other than -1");
        } else {
            known_prod *= new_shape[i];
        }
    }
    if (infer_idx != -1) {
        if (known_prod == 0 || total % known_prod != 0) {
            throw std::invalid_argument("tensor::Tensor::reshape: cannot infer dimension cleanly");
        }
        new_shape[static_cast<size_t>(infer_idx)] = total / known_prod;
    } else if (checked_numel(new_shape) != total) {
        throw std::invalid_argument("tensor::Tensor::reshape: element count mismatch");
    }

    Tensor base = contiguous();
    return Tensor(&ctx, base.raw(), std::move(new_shape), true);
}

Tensor Tensor::view(Shape new_shape) const {
    if (!is_contiguous()) {
        throw std::logic_error("tensor::Tensor::view: tensor is not contiguous; use reshape() or contiguous()");
    }
    return reshape(std::move(new_shape));
}

Tensor Tensor::unsqueeze(int dim) const {
    (void)require_ctx("tensor::Tensor::unsqueeze");
    const int pos = normalize_dim(dim, true);
    Shape next = shape_;
    next.insert(next.begin() + pos, 1);
    return reshape(std::move(next));
}

Tensor Tensor::squeeze(int dim) const {
    (void)require_ctx("tensor::Tensor::squeeze");
    Shape next;
    if (dim == INT_MIN) {
        for (int64_t d : shape_) {
            if (d != 1) next.push_back(d);
        }
    } else {
        const int pos = normalize_dim(dim);
        next = shape_;
        if (next[static_cast<size_t>(pos)] == 1) {
            next.erase(next.begin() + pos);
        }
    }
    return reshape(std::move(next));
}

Tensor Tensor::flatten(int start_dim, int end_dim) const {
    (void)require_ctx("tensor::Tensor::flatten");
    if (shape_.empty()) {
        return reshape({1});
    }
    const int s = normalize_dim(start_dim);
    const int e = normalize_dim(end_dim);
    if (s > e) {
        throw std::invalid_argument("tensor::Tensor::flatten: start_dim > end_dim");
    }
    Shape next;
    for (int i = 0; i < s; ++i) next.push_back(shape_[static_cast<size_t>(i)]);
    int64_t merged = 1;
    for (int i = s; i <= e; ++i) merged *= shape_[static_cast<size_t>(i)];
    next.push_back(merged);
    for (int i = e + 1; i < ndim(); ++i) next.push_back(shape_[static_cast<size_t>(i)]);
    return reshape(std::move(next));
}

Tensor Tensor::unflatten(int dim, Shape sizes) const {
    (void)require_ctx("tensor::Tensor::unflatten");
    const int d = normalize_dim(dim);
    if (sizes.empty()) {
        throw std::invalid_argument("tensor::Tensor::unflatten: sizes cannot be empty");
    }
    const int64_t extent = shape_[static_cast<size_t>(d)];
    int infer_idx = -1;
    int64_t known_prod = 1;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] == -1) {
            if (infer_idx != -1) {
                throw std::invalid_argument("tensor::Tensor::unflatten: only one -1 dimension allowed");
            }
            infer_idx = static_cast<int>(i);
        } else if (sizes[i] <= 0) {
            throw std::invalid_argument("tensor::Tensor::unflatten: sizes must be positive or -1");
        } else {
            known_prod *= sizes[i];
        }
    }
    if (infer_idx != -1) {
        if (extent % known_prod != 0) {
            throw std::invalid_argument("tensor::Tensor::unflatten: dimension is not divisible by sizes");
        }
        sizes[static_cast<size_t>(infer_idx)] = extent / known_prod;
    } else if (known_prod != extent) {
        throw std::invalid_argument("tensor::Tensor::unflatten: product of sizes does not match dimension");
    }

    Shape next;
    next.reserve(shape_.size() - 1 + sizes.size());
    for (int i = 0; i < d; ++i) next.push_back(shape_[static_cast<size_t>(i)]);
    next.insert(next.end(), sizes.begin(), sizes.end());
    for (int i = d + 1; i < ndim(); ++i) next.push_back(shape_[static_cast<size_t>(i)]);
    return reshape(std::move(next));
}

Tensor Tensor::transpose(int dim0, int dim1) const {
    const int d0 = normalize_dim(dim0);
    const int d1 = normalize_dim(dim1);
    if (d0 == d1) return *this;
    Shape order(static_cast<size_t>(ndim()));
    std::iota(order.begin(), order.end(), 0);
    std::swap(order[static_cast<size_t>(d0)], order[static_cast<size_t>(d1)]);
    return permute(order);
}

Tensor Tensor::t() const {
    (void)require_ctx("tensor::Tensor::t");
    if (ndim() > 2) {
        throw std::invalid_argument("tensor::Tensor::t: expects a tensor with <= 2 dimensions");
    }
    if (ndim() <= 1) {
        return *this;
    }
    return transpose(0, 1);
}

Tensor Tensor::mT() const {
    (void)require_ctx("tensor::Tensor::mT");
    if (ndim() < 2) {
        throw std::invalid_argument("tensor::Tensor::mT: expects a tensor with at least 2 dimensions");
    }
    return transpose(-2, -1);
}

Tensor Tensor::movedim(int source, int destination) const {
    (void)require_ctx("tensor::Tensor::movedim");
    const int n = ndim();
    if (n == 0) {
        throw std::out_of_range("tensor::Tensor::movedim: cannot move dimensions on 0D tensor");
    }
    const int src = normalize_dim(source);
    const int dst = normalize_dim(destination);
    if (src == dst) {
        return *this;
    }
    Shape order;
    order.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        if (i != src) {
            order.push_back(i);
        }
    }
    order.insert(order.begin() + dst, src);
    return permute(order);
}

Tensor Tensor::permute(const Shape& raw_order) const {
    Context& ctx = require_ctx("tensor::Tensor::permute");
    const int n = ndim();
    if (static_cast<int>(raw_order.size()) != n) {
        throw std::invalid_argument("tensor::Tensor::permute: order length must match ndim()");
    }
    if (n <= 1) return *this;

    std::vector<int> order(static_cast<size_t>(n));
    std::vector<bool> seen(static_cast<size_t>(n), false);
    Shape target_shape(static_cast<size_t>(n));
    bool is_identity = true;
    for (int i = 0; i < n; ++i) {
        const int d = normalize_dim(static_cast<int>(raw_order[static_cast<size_t>(i)]));
        if (seen[static_cast<size_t>(d)]) {
            throw std::invalid_argument("tensor::Tensor::permute: duplicate axis in order");
        }
        seen[static_cast<size_t>(d)] = true;
        order[static_cast<size_t>(i)] = d;
        target_shape[static_cast<size_t>(i)] = shape_[static_cast<size_t>(d)];
        if (d != i) is_identity = false;
    }
    if (is_identity) {
        return *this;
    }

    struct Group {
        int orig_start;
        int64_t size;
    };
    std::vector<Group> seq;
    for (int i = 0; i < n; ++i) {
        const int d = order[static_cast<size_t>(i)];
        if (!seq.empty() && d == order[static_cast<size_t>(i - 1)] + 1) {
            seq.back().size *= shape_[static_cast<size_t>(d)];
        } else {
            seq.push_back({d, shape_[static_cast<size_t>(d)]});
        }
    }

    const int m = static_cast<int>(seq.size());
    std::vector<int> by_orig(static_cast<size_t>(m));
    std::iota(by_orig.begin(), by_orig.end(), 0);
    std::sort(by_orig.begin(), by_orig.end(), [&](int a, int b) {
        return seq[static_cast<size_t>(a)].orig_start < seq[static_cast<size_t>(b)].orig_start;
    });

    Shape compact_src(static_cast<size_t>(m));
    std::vector<int> compact_order(static_cast<size_t>(m));
    for (int orig_idx = 0; orig_idx < m; ++orig_idx) {
        const int target_pos = by_orig[static_cast<size_t>(orig_idx)];
        compact_src[static_cast<size_t>(orig_idx)] = seq[static_cast<size_t>(target_pos)].size;
        compact_order[static_cast<size_t>(target_pos)] = orig_idx;
    }

    ggml_tensor* cur = contiguous().raw();

    if (m <= GGML_MAX_DIMS) {
        ggml_context* gctx = ctx.native_handle();
        std::array<int64_t, 4> pt4 = {1, 1, 1, 1};
        for (int i = 0; i < m; ++i) {
            pt4[static_cast<size_t>(GGML_MAX_DIMS - m + i)] = compact_src[static_cast<size_t>(i)];
        }
        ggml_tensor* r4 = reshape_raw_to_ggml_4d(gctx, cur, pt4[0], pt4[1], pt4[2], pt4[3]);

        int ax[4] = {0, 1, 2, 3};
        for (int q = 0; q < m; ++q) {
            ax[m - 1 - compact_order[static_cast<size_t>(q)]] = m - 1 - q;
        }
        ggml_tensor* perm = ggml_permute(gctx, r4, ax[0], ax[1], ax[2], ax[3]);
        ggml_tensor* out = ggml_cont(gctx, perm);
        return Tensor(&ctx, out, std::move(target_shape), true);
    }

    std::vector<int> cur_ids(static_cast<size_t>(m));
    std::iota(cur_ids.begin(), cur_ids.end(), 0);
    Shape cur_dims = compact_src;

    for (int k = 0; k < m; ++k) {
        const int desired = compact_order[static_cast<size_t>(k)];
        int pos = k;
        while (pos < m && cur_ids[static_cast<size_t>(pos)] != desired) {
            ++pos;
        }
        if (pos == k) continue;

        int64_t b0 = 1, b1 = 1, b2 = cur_dims[static_cast<size_t>(pos)], b3 = 1;
        for (int i = 0; i < k; ++i) b0 *= cur_dims[static_cast<size_t>(i)];
        for (int i = k; i < pos; ++i) b1 *= cur_dims[static_cast<size_t>(i)];
        for (int i = pos + 1; i < m; ++i) b3 *= cur_dims[static_cast<size_t>(i)];

        ggml_context* gctx = ctx.native_handle();
        ggml_tensor* r4 = reshape_raw_to_ggml_4d(gctx, cur, b0, b1, b2, b3);
        cur = ggml_cont(gctx, ggml_permute(gctx, r4, 0, 2, 1, 3));

        std::rotate(cur_ids.begin() + k, cur_ids.begin() + pos, cur_ids.begin() + pos + 1);
        std::rotate(cur_dims.begin() + k, cur_dims.begin() + pos, cur_dims.begin() + pos + 1);
    }
    return Tensor(&ctx, cur, std::move(target_shape), true);
}

Tensor Tensor::expand(Shape sizes) const {
    Context& ctx = require_ctx("tensor::Tensor::expand");
    if (sizes.size() < shape_.size()) {
        throw std::invalid_argument("tensor::Tensor::expand: target rank must be >= tensor rank");
    }
    const size_t out_rank = sizes.size();
    const size_t pad_len = out_rank - shape_.size();
    Shape padded(out_rank, 1);
    for (size_t i = 0; i < shape_.size(); ++i) {
        padded[pad_len + i] = shape_[i];
    }

    Shape out_shape(out_rank, 1);
    for (size_t i = 0; i < out_rank; ++i) {
        if (sizes[i] == -1) {
            if (i < pad_len) {
                throw std::invalid_argument("tensor::Tensor::expand: cannot use -1 for a prepended dimension");
            }
            out_shape[i] = padded[i];
        } else if (sizes[i] <= 0) {
            throw std::invalid_argument("tensor::Tensor::expand: expanded sizes must be positive");
        } else if (padded[i] != sizes[i] && padded[i] != 1) {
            throw std::invalid_argument(
                "tensor::Tensor::expand: non-singleton dimension cannot be expanded to different size");
        } else {
            out_shape[i] = sizes[i];
        }
    }

    if (out_shape == shape_) {
        return *this;
    }

    Shape cur_shape = padded;
    ggml_tensor* cur = contiguous().raw();
    ggml_context* gctx = ctx.native_handle();
    for (size_t i = 0; i < out_rank; ++i) {
        if (cur_shape[i] == 1 && out_shape[i] > 1) {
            cur = repeat_axis_raw(gctx, cur, cur_shape, i, out_shape[i]);
            cur_shape[i] = out_shape[i];
        }
    }
    return Tensor(&ctx, cur, std::move(out_shape), true);
}

Tensor Tensor::expand_as(const Tensor& other) const {
    if (!other.defined()) {
        throw std::invalid_argument("tensor::Tensor::expand_as: other tensor is undefined");
    }
    return expand(other.shape());
}

Tensor Tensor::repeat(Shape repeats) const {
    Context& ctx = require_ctx("tensor::Tensor::repeat");
    if (repeats.size() < shape_.size()) {
        throw std::invalid_argument("tensor::Tensor::repeat: repeats rank must be >= tensor rank");
    }
    const size_t out_rank = repeats.size();
    const size_t pad_len = out_rank - shape_.size();
    Shape cur_shape(out_rank, 1);
    for (size_t i = 0; i < shape_.size(); ++i) {
        cur_shape[pad_len + i] = shape_[i];
    }

    Shape out_shape(out_rank, 1);
    for (size_t i = 0; i < out_rank; ++i) {
        if (repeats[i] <= 0) {
            throw std::invalid_argument("tensor::Tensor::repeat: repeat counts must be positive");
        }
        out_shape[i] = cur_shape[i] * repeats[i];
    }

    if (out_shape == shape_) {
        return *this;
    }

    ggml_tensor* cur = contiguous().raw();
    ggml_context* gctx = ctx.native_handle();
    for (size_t i = 0; i < out_rank; ++i) {
        if (repeats[i] > 1) {
            cur = repeat_axis_raw(gctx, cur, cur_shape, i, repeats[i]);
            cur_shape[i] = out_shape[i];
        }
    }
    return Tensor(&ctx, cur, std::move(out_shape), true);
}

Tensor Tensor::slice(int dim, int64_t start, int64_t end, int64_t step) const {
    Context& ctx = require_ctx("tensor::Tensor::slice");
    if (step <= 0) {
        throw std::invalid_argument("tensor::Tensor::slice: step must be positive");
    }
    const int d = normalize_dim(dim);
    const int64_t extent = shape_[static_cast<size_t>(d)];
    if (start < 0) start += extent;
    if (end < 0) end += extent;
    start = std::clamp<int64_t>(start, 0, extent);
    end = std::clamp<int64_t>(end, start, extent);
    const int64_t span = end - start;
    if (span <= 0) {
        throw std::invalid_argument("tensor::Tensor::slice: empty slices are not supported in ggml");
    }
    if (start == 0 && end == extent && step == 1) {
        return *this;
    }
    const int64_t slice_len = (span + step - 1) / step;

    int64_t outer = 1, inner = 1;
    for (int i = 0; i < d; ++i) outer *= shape_[static_cast<size_t>(i)];
    for (int i = d + 1; i < ndim(); ++i) inner *= shape_[static_cast<size_t>(i)];

    ggml_context* gctx = ctx.native_handle();
    ggml_tensor* t3 = ggml_reshape_3d(gctx, contiguous().raw(), inner, extent, outer);
    const size_t offset = static_cast<size_t>(start) * t3->nb[1];
    ggml_tensor* view3 = ggml_view_3d(
        gctx, t3, inner, slice_len, outer, t3->nb[1] * static_cast<size_t>(step), t3->nb[2], offset);
    ggml_tensor* out = ggml_cont(gctx, view3);

    Shape next = shape_;
    next[static_cast<size_t>(d)] = slice_len;
    return Tensor(&ctx, out, std::move(next), true);
}

Tensor Tensor::narrow(int dim, int64_t start, int64_t length) const {
    (void)require_ctx("tensor::Tensor::narrow");
    if (length <= 0) {
        throw std::invalid_argument("tensor::Tensor::narrow: length must be positive");
    }
    const int d = normalize_dim(dim);
    const int64_t extent = shape_[static_cast<size_t>(d)];
    if (start < 0) start += extent;
    if (start < 0 || start + length > extent) {
        throw std::out_of_range("tensor::Tensor::narrow: slice bounds out of range");
    }
    return slice(d, start, start + length);
}

Tensor Tensor::select(int dim, int64_t index) const {
    (void)require_ctx("tensor::Tensor::select");
    const int d = normalize_dim(dim);
    const int64_t extent = shape_[static_cast<size_t>(d)];
    if (index < 0) index += extent;
    if (index < 0 || index >= extent) {
        throw std::out_of_range("tensor::Tensor::select: index out of range");
    }
    return slice(d, index, index + 1).squeeze(d);
}

Tensor Tensor::index_select(int dim, const Tensor& index) const {
    check_same_context(*this, index, "tensor::Tensor::index_select");
    Context& ctx = require_ctx("tensor::Tensor::index_select");
    const int d = normalize_dim(dim);
    if (index.ndim() != 1 || index.numel() <= 0 || index.dtype() != GGML_TYPE_I32) {
        throw std::invalid_argument(
            "tensor::Tensor::index_select: index must be a non-empty 1D I32 tensor");
    }
    const int64_t extent = shape_[static_cast<size_t>(d)];
    const int64_t k = index.size(0);
    int64_t outer = 1, inner = 1;
    for (int i = 0; i < d; ++i) outer *= shape_[static_cast<size_t>(i)];
    for (int i = d + 1; i < ndim(); ++i) inner *= shape_[static_cast<size_t>(i)];

    ggml_context* gctx = ctx.native_handle();
    ggml_tensor* a3 = ggml_reshape_3d(gctx, contiguous().raw(), inner, extent, outer);
    ggml_tensor* idx_raw = index.as_ggml_1d();
    if (outer > 1) {
        idx_raw = ggml_repeat_4d(gctx, idx_raw, k, outer, 1, 1);
    }
    ggml_tensor* res = ggml_get_rows(gctx, a3, idx_raw);
    Shape out_shape = shape_;
    out_shape[static_cast<size_t>(d)] = k;
    return Tensor(&ctx, res, std::move(out_shape), true);
}

std::vector<Tensor> Tensor::chunk(int chunks, int dim) const {
    (void)require_ctx("tensor::Tensor::chunk");
    if (chunks <= 0) {
        throw std::invalid_argument("tensor::Tensor::chunk: chunks must be positive");
    }
    const int d = normalize_dim(dim);
    const int64_t extent = shape_[static_cast<size_t>(d)];
    const int64_t step = (extent + chunks - 1) / chunks;
    std::vector<Tensor> parts;
    parts.reserve(static_cast<size_t>(chunks));
    for (int64_t start = 0; start < extent; start += step) {
        parts.push_back(slice(d, start, std::min(start + step, extent)));
    }
    return parts;
}

std::vector<Tensor> Tensor::split(int64_t split_size, int dim) const {
    (void)require_ctx("tensor::Tensor::split");
    if (split_size <= 0) {
        throw std::invalid_argument("tensor::Tensor::split: split_size must be positive");
    }
    const int d = normalize_dim(dim);
    const int64_t extent = shape_[static_cast<size_t>(d)];
    std::vector<Tensor> parts;
    for (int64_t start = 0; start < extent; start += split_size) {
        parts.push_back(slice(d, start, std::min(start + split_size, extent)));
    }
    return parts;
}

std::vector<Tensor> Tensor::split(const std::vector<int64_t>& sections, int dim) const {
    (void)require_ctx("tensor::Tensor::split");
    if (sections.empty()) {
        throw std::invalid_argument("tensor::Tensor::split: sections cannot be empty");
    }
    const int d = normalize_dim(dim);
    const int64_t extent = shape_[static_cast<size_t>(d)];
    int64_t total = 0;
    for (int64_t sec : sections) {
        if (sec <= 0) {
            throw std::invalid_argument("tensor::Tensor::split: section sizes must be positive");
        }
        total += sec;
    }
    if (total != extent) {
        throw std::invalid_argument("tensor::Tensor::split: sections do not sum to dimension extent");
    }
    std::vector<Tensor> parts;
    parts.reserve(sections.size());
    int64_t offset = 0;
    for (int64_t sec : sections) {
        parts.push_back(slice(d, offset, offset + sec));
        offset += sec;
    }
    return parts;
}

std::vector<Tensor> Tensor::unbind(int dim) const {
    (void)require_ctx("tensor::Tensor::unbind");
    const int d = normalize_dim(dim);
    const int64_t extent = shape_[static_cast<size_t>(d)];
    std::vector<Tensor> parts;
    parts.reserve(static_cast<size_t>(extent));
    for (int64_t i = 0; i < extent; ++i) {
        parts.push_back(select(d, i));
    }
    return parts;
}

Tensor Tensor::roll(int64_t shift, int dim) const {
    (void)require_ctx("tensor::Tensor::roll");
    const int d = normalize_dim(dim);
    const int64_t extent = shape_[static_cast<size_t>(d)];
    if (extent <= 1) {
        return *this;
    }
    int64_t s = shift % extent;
    if (s < 0) s += extent;
    if (s == 0) {
        return *this;
    }
    const int64_t split_at = extent - s;
    return Tensor::cat({slice(d, split_at, extent), slice(d, 0, split_at)}, d);
}

Tensor Tensor::flip(const std::vector<int>& dims) const {
    Context& ctx = require_ctx("tensor::Tensor::flip");
    if (dims.empty()) {
        return contiguous();
    }
    const int n = ndim();
    std::vector<bool> seen(static_cast<size_t>(n), false);
    std::vector<int> norm_dims;
    norm_dims.reserve(dims.size());
    for (int raw_d : dims) {
        const int d = normalize_dim(raw_d);
        if (seen[static_cast<size_t>(d)]) {
            throw std::invalid_argument("tensor::Tensor::flip: duplicate dimension in dims");
        }
        seen[static_cast<size_t>(d)] = true;
        norm_dims.push_back(d);
    }

    const ggml_type orig_dtype = dtype();
    Tensor cur = *this;
    for (int d : norm_dims) {
        const int64_t extent = cur.size(d);
        if (extent <= 1) {
            continue;
        }
        std::vector<int32_t> rev(static_cast<size_t>(extent));
        for (int64_t i = 0; i < extent; ++i) {
            rev[static_cast<size_t>(i)] = static_cast<int32_t>(extent - 1 - i);
        }
        const Tensor idx = ctx.constant<int32_t>("", {extent}, rev);
        cur = cur.index_select(d, idx);
    }
    if (cur.dtype() != orig_dtype) {
        cur = cur.cast(orig_dtype);
    }
    return cur.contiguous();
}

Tensor Tensor::cat(const std::vector<Tensor>& tensors, int dim) {
    if (tensors.empty()) {
        throw std::invalid_argument("tensor::Tensor::cat: empty tensor list");
    }
    if (tensors.size() == 1) {
        return tensors.front();
    }
    const Tensor& first = tensors.front();
    Context& ctx = first.require_ctx("tensor::Tensor::cat");
    const int n = first.ndim();
    const int d = first.normalize_dim(dim);
    int64_t outer = 1, inner = 1;
    for (int i = 0; i < d; ++i) outer *= first.size(i);
    for (int i = d + 1; i < n; ++i) inner *= first.size(i);

    Shape out_shape = first.shape();
    out_shape[static_cast<size_t>(d)] = 0;

    ggml_context* gctx = ctx.native_handle();
    ggml_tensor* acc = nullptr;
    for (const Tensor& t : tensors) {
        check_same_context(first, t, "tensor::Tensor::cat");
        if (t.ndim() != n) {
            throw std::invalid_argument("tensor::Tensor::cat: all tensors must have the same rank");
        }
        for (int i = 0; i < n; ++i) {
            if (i != d && t.size(i) != first.size(i)) {
                throw std::invalid_argument("tensor::Tensor::cat: mismatched non-cat dimension");
            }
        }
        const int64_t ext = t.size(d);
        out_shape[static_cast<size_t>(d)] += ext;
        ggml_tensor* t3 = ggml_reshape_3d(gctx, t.contiguous().raw(), inner, ext, outer);
        acc = acc ? ggml_concat(gctx, acc, t3, 1) : t3;
    }
    return Tensor(&ctx, acc, std::move(out_shape), true);
}

Tensor Tensor::stack(const std::vector<Tensor>& tensors, int dim) {
    if (tensors.empty()) {
        throw std::invalid_argument("tensor::Tensor::stack: empty tensor list");
    }
    const Tensor& first = tensors.front();
    (void)first.require_ctx("tensor::Tensor::stack");
    const int d = first.normalize_dim(dim, true);
    std::vector<Tensor> expanded;
    expanded.reserve(tensors.size());
    for (const Tensor& t : tensors) {
        check_same_context(first, t, "tensor::Tensor::stack");
        if (t.shape() != first.shape()) {
            throw std::invalid_argument("tensor::Tensor::stack: all tensors must have the same shape");
        }
        expanded.push_back(t.unsqueeze(d));
    }
    return Tensor::cat(expanded, d);
}

Tensor Tensor::unary_op(ggml_tensor* (*fn)(ggml_context*, ggml_tensor*), const char* op_name) const {
    Context& ctx = require_ctx(op_name);
    ggml_tensor* out = fn(ctx.native_handle(), as_ggml_1d());
    return Tensor(&ctx, out, shape_, true);
}

Tensor Tensor::silu() const { return unary_op(&ggml_silu, "tensor::Tensor::silu"); }
Tensor Tensor::gelu() const { return unary_op(&ggml_gelu, "tensor::Tensor::gelu"); }
Tensor Tensor::gelu_erf() const { return unary_op(&ggml_gelu_erf, "tensor::Tensor::gelu_erf"); }
Tensor Tensor::gelu_quick() const { return unary_op(&ggml_gelu_quick, "tensor::Tensor::gelu_quick"); }
Tensor Tensor::relu() const { return unary_op(&ggml_relu, "tensor::Tensor::relu"); }

Tensor Tensor::leaky_relu(float negative_slope) const {
    Context& ctx = require_ctx("tensor::Tensor::leaky_relu");
    ggml_tensor* out = ggml_leaky_relu(ctx.native_handle(), as_ggml_1d(), negative_slope, false);
    return Tensor(&ctx, out, shape_, true);
}

Tensor Tensor::elu() const { return unary_op(&ggml_elu, "tensor::Tensor::elu"); }
Tensor Tensor::sigmoid() const { return unary_op(&ggml_sigmoid, "tensor::Tensor::sigmoid"); }
Tensor Tensor::tanh() const { return unary_op(&ggml_tanh, "tensor::Tensor::tanh"); }
Tensor Tensor::neg() const { return -(*this); }
Tensor Tensor::exp() const { return unary_op(&ggml_exp, "tensor::Tensor::exp"); }
Tensor Tensor::log() const { return unary_op(&ggml_log, "tensor::Tensor::log"); }
Tensor Tensor::log1p() const { return ((*this) + 1.0f).log(); }
Tensor Tensor::sin() const { return unary_op(&ggml_sin, "tensor::Tensor::sin"); }
Tensor Tensor::cos() const { return unary_op(&ggml_cos, "tensor::Tensor::cos"); }
Tensor Tensor::sqrt() const { return unary_op(&ggml_sqrt, "tensor::Tensor::sqrt"); }
Tensor Tensor::rsqrt() const { return 1.0f / sqrt(); }
Tensor Tensor::square() const { return unary_op(&ggml_sqr, "tensor::Tensor::square"); }

Tensor Tensor::pow(float exponent) const {
    Context& ctx = require_ctx("tensor::Tensor::pow");
    if (exponent == 0.0f) {
        Tensor ones_t = ctx.ones<float>("", shape_);
        return dtype() == GGML_TYPE_F32 ? ones_t : ones_t.cast(dtype());
    }
    if (exponent == 1.0f) {
        return contiguous();
    }
    if (exponent == 2.0f) {
        return square();
    }
    if (exponent == 0.5f) {
        return sqrt();
    }
    if (exponent == -1.0f) {
        return 1.0f / (*this);
    }
    if (exponent == -0.5f) {
        return rsqrt();
    }
    return (log() * exponent).exp();
}

Tensor Tensor::abs() const { return unary_op(&ggml_abs, "tensor::Tensor::abs"); }
Tensor Tensor::round() const { return unary_op(&ggml_round, "tensor::Tensor::round"); }
Tensor Tensor::floor() const { return unary_op(&ggml_floor, "tensor::Tensor::floor"); }
Tensor Tensor::ceil() const { return unary_op(&ggml_ceil, "tensor::Tensor::ceil"); }
Tensor Tensor::sign() const { return unary_op(&ggml_sgn, "tensor::Tensor::sign"); }

Tensor Tensor::clamp(float min_val, float max_val) const {
    Context& ctx = require_ctx("tensor::Tensor::clamp");
    if (std::isnan(min_val) || std::isnan(max_val)) {
        throw std::invalid_argument("tensor::Tensor::clamp: NaN bounds are not allowed");
    }
    ggml_tensor* out = ggml_clamp(ctx.native_handle(), as_ggml_1d(), min_val, max_val);
    return Tensor(&ctx, out, shape_, true);
}

Tensor Tensor::clamp_min(float min_val) const {
    return clamp(min_val, std::numeric_limits<float>::infinity());
}

Tensor Tensor::clamp_max(float max_val) const {
    return clamp(-std::numeric_limits<float>::infinity(), max_val);
}

Tensor Tensor::cast(ggml_type target_type) const {
    Context& ctx = require_ctx("tensor::Tensor::cast");
    if (dtype() == target_type && is_contiguous()) {
        return *this;
    }
    ggml_tensor* out = ggml_cast(ctx.native_handle(), as_ggml_1d(), target_type);
    return Tensor(&ctx, out, shape_, true);
}

Tensor Tensor::softmax(int dim) const {
    Context& ctx = require_ctx("tensor::Tensor::softmax");
    if (shape_.empty()) {
        ggml_tensor* out = ggml_soft_max(ctx.native_handle(), as_ggml_1d());
        return Tensor(&ctx, out, shape_, true);
    }
    const int d = normalize_dim(dim);
    if (d == ndim() - 1) {
        ggml_tensor* out = ggml_soft_max(ctx.native_handle(), as_ggml_2d());
        return Tensor(&ctx, out, shape_, true);
    }
    Tensor moved = transpose(d, ndim() - 1);
    ggml_tensor* sm = ggml_soft_max(ctx.native_handle(), moved.as_ggml_2d());
    return Tensor(&ctx, sm, moved.shape(), true).transpose(d, ndim() - 1);
}

Tensor Tensor::log_softmax(int dim) const {
    return softmax(dim).log();
}

Tensor Tensor::reduce_dim_op(
    int dim,
    bool keepdim,
    ggml_tensor* (*fn)(ggml_context*, ggml_tensor*),
    const char* op_name
) const {
    Context& ctx = require_ctx(op_name);
    if (shape_.empty()) {
        if (dim != 0 && dim != -1) {
            throw std::out_of_range("tensor::Tensor: dimension out of range");
        }
        ggml_tensor* out = fn(ctx.native_handle(), as_ggml_2d());
        return Tensor(&ctx, out, Shape{}, true);
    }
    const int d = normalize_dim(dim);
    Shape out_shape = shape_;
    if (keepdim) {
        out_shape[static_cast<size_t>(d)] = 1;
    } else {
        out_shape.erase(out_shape.begin() + d);
    }
    Tensor target = (d == ndim() - 1) ? *this : movedim(d, ndim() - 1);
    ggml_tensor* out = fn(ctx.native_handle(), target.as_ggml_2d());
    return Tensor(&ctx, out, std::move(out_shape), true);
}

Tensor Tensor::sum() const {
    Context& ctx = require_ctx("tensor::Tensor::sum");
    ggml_tensor* out = ggml_sum(ctx.native_handle(), as_ggml_1d());
    return Tensor(&ctx, out, Shape{}, true);
}

Tensor Tensor::sum(int dim, bool keepdim) const {
    return reduce_dim_op(dim, keepdim, &ggml_sum_rows, "tensor::Tensor::sum");
}

Tensor Tensor::mean() const {
    return sum() / static_cast<float>(std::max<int64_t>(1, numel()));
}

Tensor Tensor::mean(int dim, bool keepdim) const {
    return reduce_dim_op(dim, keepdim, &ggml_mean, "tensor::Tensor::mean");
}

Tensor Tensor::var(bool unbiased) const {
    return flatten().var(0, unbiased, false);
}

Tensor Tensor::var(int dim, bool unbiased, bool keepdim) const {
    (void)require_ctx("tensor::Tensor::var");
    const int64_t extent = shape_.empty() ? 1 : size(normalize_dim(dim));
    const int64_t denom = unbiased ? (extent - 1) : extent;
    if (denom <= 0) {
        throw std::invalid_argument(
            "tensor::Tensor::var: degrees of freedom <= 0 (need size > 1 when unbiased=true)");
    }
    const Tensor centered = (*this) - mean(dim, true);
    return centered.square().sum(dim, keepdim) / static_cast<float>(denom);
}

Tensor Tensor::std(bool unbiased) const {
    return var(unbiased).sqrt();
}

Tensor Tensor::std(int dim, bool unbiased, bool keepdim) const {
    return var(dim, unbiased, keepdim).sqrt();
}

Tensor Tensor::argmax() const {
    return flatten().argmax(0, false);
}

Tensor Tensor::argmax(int dim, bool keepdim) const {
    Context& ctx = require_ctx("tensor::Tensor::argmax");
    if (shape_.empty()) {
        if (dim != 0 && dim != -1) {
            throw std::out_of_range("tensor::Tensor::argmax: dimension out of range");
        }
        return ctx.zeros<int32_t>("", {});
    }
    return reduce_dim_op(dim, keepdim, &ggml_argmax, "tensor::Tensor::argmax");
}

Tensor Tensor::cumsum(int dim) const {
    Context& ctx = require_ctx("tensor::Tensor::cumsum");
    const ggml_type orig_dtype = dtype();
    if (shape_.empty()) {
        if (dim != 0 && dim != -1) {
            throw std::out_of_range("tensor::Tensor::cumsum: dimension out of range");
        }
        return contiguous();
    }
    const int d = normalize_dim(dim);
    Tensor src = orig_dtype == GGML_TYPE_F32 ? *this : cast(GGML_TYPE_F32);
    Tensor res;
    if (d == ndim() - 1) {
        ggml_tensor* out = ggml_cumsum(ctx.native_handle(), src.as_ggml_2d());
        res = Tensor(&ctx, out, shape_, true);
    } else {
        Tensor moved = src.movedim(d, ndim() - 1);
        ggml_tensor* out = ggml_cumsum(ctx.native_handle(), moved.as_ggml_2d());
        res = Tensor(&ctx, out, moved.shape(), true).movedim(ndim() - 1, d);
    }
    return orig_dtype == GGML_TYPE_F32 ? res : res.cast(orig_dtype);
}

Tensor Tensor::matmul(const Tensor& other) const {
    check_same_context(*this, other, "tensor::Tensor::matmul");
    const int r1 = ndim();
    const int r2 = other.ndim();
    if (r1 == 0 || r2 == 0) {
        throw std::invalid_argument("tensor::Tensor::matmul: 0D tensors are not supported");
    }
    if (r1 == 1 && r2 == 1) {
        return unsqueeze(0).matmul(other.unsqueeze(-1)).reshape({});
    }
    if (r1 == 1 && r2 >= 2) {
        return unsqueeze(0).matmul(other).squeeze(-2);
    }
    if (r1 >= 2 && r2 == 1) {
        return matmul(other.unsqueeze(-1)).squeeze(-1);
    }
    const int64_t M = size(-2);
    const int64_t K = size(-1);
    const int64_t Kb = other.size(-2);
    const int64_t N = other.size(-1);
    if (K != Kb) {
        throw std::invalid_argument("tensor::Tensor::matmul: inner dimension mismatch");
    }

    const size_t ba_len = static_cast<size_t>(ndim() - 2);
    const size_t bb_len = static_cast<size_t>(other.ndim() - 2);
    const size_t brank = std::max(ba_len, bb_len);
    Shape b_out(brank, 1);
    Shape pa(brank, 1), pb(brank, 1);
    for (size_t i = 0; i < ba_len; ++i) pa[brank - ba_len + i] = shape_[i];
    for (size_t i = 0; i < bb_len; ++i) pb[brank - bb_len + i] = other.shape_[i];
    int64_t b_prod = 1;
    for (size_t i = 0; i < brank; ++i) {
        if (pa[i] != pb[i] && pa[i] != 1 && pb[i] != 1) {
            throw std::invalid_argument("tensor::Tensor::matmul: incompatible batch dimensions");
        }
        b_out[i] = std::max(pa[i], pb[i]);
        b_prod *= b_out[i];
    }

    Context& ctx = require_ctx("tensor::Tensor::matmul");
    ggml_context* gctx = ctx.native_handle();
    Tensor b_t = other.transpose(-2, -1);

    int64_t ba_prod = 1, bb_prod = 1;
    for (int64_t d : pa) ba_prod *= d;
    for (int64_t d : pb) bb_prod *= d;

    ggml_tensor* ga = ggml_reshape_3d(gctx, contiguous().raw(), K, M, ba_prod);
    ggml_tensor* gb = ggml_reshape_3d(gctx, b_t.contiguous().raw(), K, N, bb_prod);

    if (pa != b_out) {
        if (ba_prod == 1 && b_prod > 1) {
            ga = ggml_repeat_4d(gctx, ga, K, M, b_prod, 1);
        } else {
            Shape cur = pa;
            ggml_tensor* r = contiguous().raw();
            for (size_t i = 0; i < brank; ++i) {
                if (cur[i] == 1 && b_out[i] > 1) {
                    int64_t outer = 1, inner = M * K;
                    for (size_t j = 0; j < i; ++j) outer *= cur[j];
                    for (size_t j = i + 1; j < brank; ++j) inner *= cur[j];
                    r = ggml_repeat_4d(gctx, ggml_reshape_3d(gctx, r, inner, 1, outer), inner, b_out[i], outer, 1);
                    cur[i] = b_out[i];
                }
            }
            ga = ggml_reshape_3d(gctx, r, K, M, b_prod);
        }
    }
    if (pb != b_out) {
        if (bb_prod == 1 && b_prod > 1) {
            gb = ggml_repeat_4d(gctx, gb, K, N, b_prod, 1);
        } else {
            Shape cur = pb;
            ggml_tensor* r = b_t.contiguous().raw();
            for (size_t i = 0; i < brank; ++i) {
                if (cur[i] == 1 && b_out[i] > 1) {
                    int64_t outer = 1, inner = N * K;
                    for (size_t j = 0; j < i; ++j) outer *= cur[j];
                    for (size_t j = i + 1; j < brank; ++j) inner *= cur[j];
                    r = ggml_repeat_4d(gctx, ggml_reshape_3d(gctx, r, inner, 1, outer), inner, b_out[i], outer, 1);
                    cur[i] = b_out[i];
                }
            }
            gb = ggml_reshape_3d(gctx, r, K, N, b_prod);
        }
    }
    if (ga->type != GGML_TYPE_F32) {
        ga = ggml_cast(gctx, ga, GGML_TYPE_F32);
    }

    ggml_tensor* res = ggml_mul_mat(gctx, gb, ga);
    Shape res_shape = std::move(b_out);
    res_shape.push_back(M);
    res_shape.push_back(N);
    return Tensor(&ctx, res, std::move(res_shape), true);
}

Tensor Tensor::bmm(const Tensor& other) const {
    check_same_context(*this, other, "tensor::Tensor::bmm");
    if (ndim() != 3 || other.ndim() != 3) {
        throw std::invalid_argument("tensor::Tensor::bmm: both tensors must be 3-dimensional");
    }
    if (size(0) != other.size(0)) {
        throw std::invalid_argument("tensor::Tensor::bmm: batch dimension mismatch");
    }
    return matmul(other);
}

Tensor Tensor::binary_op(const Tensor& other, int op_kind) const {
    check_same_context(*this, other, "tensor::Tensor binary op");
    return resolve_binary_shapes(*this, other, op_kind);
}

Tensor Tensor::operator-() const {
    Context& ctx = require_ctx("tensor::Tensor::operator-");
    ggml_tensor* base = ndim() <= GGML_MAX_DIMS ? as_ggml_nd() : as_ggml_1d();
    return Tensor(&ctx, ggml_scale(ctx.native_handle(), base, -1.0f), shape_, true);
}

Tensor Tensor::operator+(const Tensor& other) const { return binary_op(other, 0); }
Tensor Tensor::operator-(const Tensor& other) const { return binary_op(other, 1); }
Tensor Tensor::operator*(const Tensor& other) const { return binary_op(other, 2); }
Tensor Tensor::operator/(const Tensor& other) const { return binary_op(other, 3); }

Tensor Tensor::operator+(float scalar) const {
    Context& ctx = require_ctx("tensor::Tensor::operator+");
    ggml_tensor* base = ndim() <= GGML_MAX_DIMS ? as_ggml_nd() : as_ggml_1d();
    ggml_tensor* out = ggml_scale_bias(ctx.native_handle(), base, 1.0f, scalar);
    return Tensor(&ctx, out, shape_, true);
}

Tensor Tensor::operator-(float scalar) const {
    return (*this) + (-scalar);
}

Tensor Tensor::operator*(float scalar) const {
    Context& ctx = require_ctx("tensor::Tensor::operator*");
    ggml_tensor* base = ndim() <= GGML_MAX_DIMS ? as_ggml_nd() : as_ggml_1d();
    ggml_tensor* out = ggml_scale(ctx.native_handle(), base, scalar);
    return Tensor(&ctx, out, shape_, true);
}

Tensor Tensor::operator/(float scalar) const {
    if (scalar == 0.0f) {
        throw std::invalid_argument("tensor::Tensor::operator/: division by zero");
    }
    return (*this) * (1.0f / scalar);
}

Tensor operator-(float scalar, const Tensor& tensor_val) {
    if (!tensor_val.defined() || tensor_val.ctx() == nullptr) {
        throw std::invalid_argument("tensor::operator-: undefined or context-less tensor");
    }
    Context& ctx = *tensor_val.ctx();
    ggml_tensor* out = ggml_scale_bias(ctx.native_handle(), tensor_val.as_ggml_1d(), -1.0f, scalar);
    return Tensor::from_ggml(ctx, out, tensor_val.shape());
}

Tensor operator/(float scalar, const Tensor& tensor_val) {
    if (!tensor_val.defined() || tensor_val.ctx() == nullptr) {
        throw std::invalid_argument("tensor::operator/: undefined or context-less tensor");
    }
    Context& ctx = *tensor_val.ctx();
    Tensor s = ctx.full<float>("", {1}, scalar);
    if (tensor_val.dtype() != GGML_TYPE_F32) {
        s = s.cast(tensor_val.dtype());
    }
    return s / tensor_val;
}

} // namespace tensor
