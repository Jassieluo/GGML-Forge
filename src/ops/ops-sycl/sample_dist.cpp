#include "common.hpp"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "ops/ops.h"
#include "ops_sycl.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>

namespace ggml_ops_ext {
namespace sycl {

class SampleDistSYCLKernel;
class SampleDistInitLocalSortSYCLKernel;
class SampleDistGlobalStepSYCLKernel;
class SampleDistLocalMergeSYCLKernel;
class SampleDistSelectSYCLKernel;
class SampleDistTopKStage1SYCLKernel;
class SampleDistTopKStage2SYCLKernel;

namespace {

inline bool sample_comes_before_sycl(float value_a, int32_t index_a, float value_b,
                                     int32_t index_b) {
    return value_a > value_b || (value_a == value_b && index_a < index_b);
}

inline int32_t sample_select_sorted_sycl(float* vals, const int32_t* idxs, int64_t vocab,
                                         float raw_u, int32_t top_k, float top_p,
                                         float temperature) {
    const float u = ::sycl::fmin(::sycl::fmax(raw_u, 0.0f), 0.999999f);
    const int64_t keep = top_k > 0 ? (top_k < vocab ? top_k : vocab) : vocab;
    const float max_logit = vals[0];
    float total = 0.0f;
    for (int64_t i = 0; i < keep; ++i) {
        const float p = ::sycl::exp((vals[i] - max_logit) / temperature);
        vals[i] = p;
        total += p;
    }
    for (int64_t i = 0; i < keep; ++i) {
        vals[i] /= total;
    }

    int64_t kept = keep;
    if (top_p < 1.0f) {
        float cumulative = 0.0f;
        for (int64_t i = 0; i < keep; ++i) {
            cumulative += vals[i];
            if (cumulative >= top_p) {
                kept = i + 1;
                break;
            }
        }
    }

    float kept_total = 0.0f;
    for (int64_t i = 0; i < kept; ++i) {
        kept_total += vals[i];
    }
    const float threshold = u * kept_total;
    float cumulative = 0.0f;
    int32_t selected = idxs[kept - 1];
    for (int64_t i = 0; i < kept; ++i) {
        cumulative += vals[i];
        if (cumulative > threshold) {
            selected = idxs[i];
            break;
        }
    }
    return selected;
}

} // namespace

// Deterministic fused top-k/top-p/temperature sampling (batched).
// Small vocabs (<= ops_sycl_sample_dist_max_vocab) run in one work-group per
// batch item using SLM. Larger vocabs use a tiled global-memory bitonic sort
// backed by ops_sycl_pool_alloc with 2048-element SLM tiles.
bool ggml_sycl_op_sample_dist_entry(ggml_backend_t backend, struct ggml_tensor* node) {
    try {
        if (!node || !node->src[0] || !node->src[1]) {
            return false;
        }
        const ggml_tensor* logits = node->src[0];
        const ggml_tensor* uniform = node->src[1];
        if (logits->type != GGML_TYPE_F32 || uniform->type != GGML_TYPE_F32 ||
            node->type != GGML_TYPE_I32) {
            return false;
        }

        ops_sample_dist_params params;
        std::memcpy(&params, node->op_params, sizeof(params));

        const int64_t vocab = logits->ne[0];
        const int64_t batch = logits->ne[1];
        if (vocab <= 0 || batch <= 0) {
            return false;
        }

        ::sycl::queue* queue =
            static_cast<::sycl::queue*>(ggml_ops_ext_bridge_sycl_get_queue(backend));
        if (!queue) {
            return false;
        }

        int64_t padded = 2;
        while (padded < vocab) {
            padded <<= 1;
        }

        constexpr size_t workgroup_size = 256;
        const float* logits_data = static_cast<const float*>(logits->data);
        const float* uniform_data = static_cast<const float*>(uniform->data);
        int32_t* out_data = static_cast<int32_t*>(node->data);
        const int32_t top_k = params.top_k;
        const float top_p = params.top_p;
        const float temperature = params.temperature;

        if (vocab <= ops_sycl_sample_dist_max_vocab) {
            const size_t n = static_cast<size_t>(padded);
            const size_t global_size = static_cast<size_t>(batch) * workgroup_size;
            queue->submit([&](::sycl::handler& handler) {
                ::sycl::local_accessor<float, 1> value_l(::sycl::range<1>(n), handler);
                ::sycl::local_accessor<int32_t, 1> index_l(::sycl::range<1>(n), handler);
                handler.parallel_for<SampleDistSYCLKernel>(
                    ::sycl::nd_range<1>(global_size, workgroup_size),
                    [=](::sycl::nd_item<1> item) {
                        const size_t tid = item.get_local_linear_id();
                        const int64_t batch_idx = static_cast<int64_t>(item.get_group_linear_id());
                        const float* row_logits = logits_data + batch_idx * vocab;

                        for (size_t i = tid; i < n; i += workgroup_size) {
                            if (i < static_cast<size_t>(vocab)) {
                                value_l[i] = row_logits[i];
                                index_l[i] = static_cast<int32_t>(i);
                            } else {
                                value_l[i] = -std::numeric_limits<float>::infinity();
                                index_l[i] = std::numeric_limits<int32_t>::max();
                            }
                        }
                        item.barrier(::sycl::access::fence_space::local_space);

                        for (size_t k = 2; k <= n; k <<= 1) {
                            for (size_t j = k >> 1; j > 0; j >>= 1) {
                                for (size_t i = tid; i < n; i += workgroup_size) {
                                    const size_t partner = i ^ j;
                                    if (partner > i) {
                                        const float value_a = value_l[i];
                                        const float value_b = value_l[partner];
                                        const int32_t index_a = index_l[i];
                                        const int32_t index_b = index_l[partner];
                                        const bool out_of_order =
                                            sample_comes_before_sycl(value_b, index_b, value_a,
                                                                     index_a);
                                        const bool ascending = (i & k) == 0;
                                        if (out_of_order == ascending) {
                                            value_l[i] = value_b;
                                            value_l[partner] = value_a;
                                            index_l[i] = index_b;
                                            index_l[partner] = index_a;
                                        }
                                    }
                                }
                                item.barrier(::sycl::access::fence_space::local_space);
                            }
                        }

                        if (tid == 0) {
                            out_data[batch_idx] = sample_select_sorted_sycl(
                                value_l.get_multi_ptr<::sycl::access::decorated::no>().get(),
                                index_l.get_multi_ptr<::sycl::access::decorated::no>().get(),
                                vocab, uniform_data[batch_idx], top_k, top_p, temperature);
                        }
                    });
            });
            return true;
        }

        // Fast exact deterministic 2-stage top-k reduction when top_k <= 256.
        if (top_k > 0 && top_k <= 256) {
            constexpr int64_t kBlockCap = 256;
            const int64_t max_chunks_by_cand =
                std::max<int64_t>(1, 2048 / static_cast<int64_t>(top_k));
            const int64_t max_chunks_by_vocab = (vocab + kBlockCap - 1) / kBlockCap;
            const int64_t num_chunks =
                std::min<int64_t>(64, std::min(max_chunks_by_cand, max_chunks_by_vocab));
            const int64_t chunk_elems = (vocab + num_chunks - 1) / num_chunks;
            const int64_t total_cand = num_chunks * static_cast<int64_t>(top_k);
            int64_t cand_pad = 2;
            while (cand_pad < total_cand) {
                cand_pad <<= 1;
            }
            ops_sycl_pool_alloc<float> cand_vals_alloc(backend);
            ops_sycl_pool_alloc<int32_t> cand_idxs_alloc(backend);
            if (!cand_vals_alloc.alloc(static_cast<size_t>(batch * total_cand)) ||
                !cand_idxs_alloc.alloc(static_cast<size_t>(batch * total_cand))) {
                return false;
            }
            float* cand_vals = cand_vals_alloc.get();
            int32_t* cand_idxs = cand_idxs_alloc.get();

            const ::sycl::range<2> stage1_global(static_cast<size_t>(batch),
                                                 static_cast<size_t>(num_chunks) * workgroup_size);
            const ::sycl::range<2> stage1_local(1, workgroup_size);
            queue->submit([&](::sycl::handler& handler) {
                ::sycl::local_accessor<float, 1> s_vals(::sycl::range<1>(512), handler);
                ::sycl::local_accessor<int32_t, 1> s_idxs(::sycl::range<1>(512), handler);
                handler.parallel_for<SampleDistTopKStage1SYCLKernel>(
                    ::sycl::nd_range<2>(stage1_global, stage1_local),
                    [=](::sycl::nd_item<2> item) {
                        const int64_t batch_idx = static_cast<int64_t>(item.get_group(0));
                        const int64_t chunk_idx = static_cast<int64_t>(item.get_group(1));
                        const size_t tid = item.get_local_id(1);
                        const int64_t chunk_start = chunk_idx * chunk_elems;
                        const int64_t chunk_end = ::sycl::min(vocab, chunk_start + chunk_elems);
                        const float* row_logits = logits_data + batch_idx * vocab;

                        s_vals[tid] = -std::numeric_limits<float>::infinity();
                        s_idxs[tid] = std::numeric_limits<int32_t>::max();
                        item.barrier(::sycl::access::fence_space::local_space);

                        for (int64_t base = chunk_start; base < chunk_end; base += 256) {
                            const int64_t g = base + static_cast<int64_t>(tid);
                            s_vals[256 + tid] = g < chunk_end
                                ? row_logits[g]
                                : -std::numeric_limits<float>::infinity();
                            s_idxs[256 + tid] = g < chunk_end
                                ? static_cast<int32_t>(g)
                                : std::numeric_limits<int32_t>::max();
                            item.barrier(::sycl::access::fence_space::local_space);

                            // Bitonic sort s[256..511] ascending (worst-first).
                            for (size_t k = 2; k <= 256; k <<= 1) {
                                for (size_t j = k >> 1; j > 0; j >>= 1) {
                                    const size_t ixj = tid ^ j;
                                    if (ixj > tid) {
                                        const bool best_first = (tid & k) != 0;
                                        const float vi = s_vals[256 + tid];
                                        const int32_t ii = s_idxs[256 + tid];
                                        const float vx = s_vals[256 + ixj];
                                        const int32_t ix = s_idxs[256 + ixj];
                                        const bool out_of_order = best_first
                                            ? sample_comes_before_sycl(vx, ix, vi, ii)
                                            : sample_comes_before_sycl(vi, ii, vx, ix);
                                        if (out_of_order) {
                                            s_vals[256 + tid] = vx;
                                            s_idxs[256 + tid] = ix;
                                            s_vals[256 + ixj] = vi;
                                            s_idxs[256 + ixj] = ii;
                                        }
                                    }
                                    item.barrier(::sycl::access::fence_space::local_space);
                                }
                            }

                            // Bitonic merge [desc(0..255), asc(256..511)] keeping top 256.
                            if (sample_comes_before_sycl(s_vals[256 + tid], s_idxs[256 + tid],
                                                         s_vals[tid], s_idxs[tid])) {
                                s_vals[tid] = s_vals[256 + tid];
                                s_idxs[tid] = s_idxs[256 + tid];
                            }
                            item.barrier(::sycl::access::fence_space::local_space);

                            for (size_t j = 128; j > 0; j >>= 1) {
                                const size_t ixj = tid ^ j;
                                if (ixj > tid) {
                                    const float vi = s_vals[tid];
                                    const int32_t ii = s_idxs[tid];
                                    const float vx = s_vals[ixj];
                                    const int32_t ix = s_idxs[ixj];
                                    if (sample_comes_before_sycl(vx, ix, vi, ii)) {
                                        s_vals[tid] = vx;
                                        s_idxs[tid] = ix;
                                        s_vals[ixj] = vi;
                                        s_idxs[ixj] = ii;
                                    }
                                }
                                item.barrier(::sycl::access::fence_space::local_space);
                            }
                        }

                        if (static_cast<int32_t>(tid) < top_k) {
                            const int64_t out_off = batch_idx * total_cand +
                                                    chunk_idx * static_cast<int64_t>(top_k) +
                                                    static_cast<int64_t>(tid);
                            cand_vals[out_off] = s_vals[tid];
                            cand_idxs[out_off] = s_idxs[tid];
                        }
                    });
            });

            const size_t n_cand = static_cast<size_t>(cand_pad);
            queue->submit([&](::sycl::handler& handler) {
                ::sycl::local_accessor<float, 1> s_vals(::sycl::range<1>(n_cand), handler);
                ::sycl::local_accessor<int32_t, 1> s_idxs(::sycl::range<1>(n_cand), handler);
                handler.parallel_for<SampleDistTopKStage2SYCLKernel>(
                    ::sycl::nd_range<1>(static_cast<size_t>(batch) * workgroup_size,
                                        workgroup_size),
                    [=](::sycl::nd_item<1> item) {
                        const size_t tid = item.get_local_linear_id();
                        const int64_t batch_idx = static_cast<int64_t>(item.get_group_linear_id());
                        const float* row_vals = cand_vals + batch_idx * total_cand;
                        const int32_t* row_idxs = cand_idxs + batch_idx * total_cand;

                        for (size_t i = tid; i < n_cand; i += workgroup_size) {
                            if (static_cast<int64_t>(i) < total_cand) {
                                s_vals[i] = row_vals[i];
                                s_idxs[i] = row_idxs[i];
                            } else {
                                s_vals[i] = -std::numeric_limits<float>::infinity();
                                s_idxs[i] = std::numeric_limits<int32_t>::max();
                            }
                        }
                        item.barrier(::sycl::access::fence_space::local_space);

                        for (size_t k = 2; k <= n_cand; k <<= 1) {
                            for (size_t j = k >> 1; j > 0; j >>= 1) {
                                for (size_t i = tid; i < n_cand; i += workgroup_size) {
                                    const size_t ixj = i ^ j;
                                    if (ixj > i) {
                                        const float vi = s_vals[i];
                                        const int32_t ii = s_idxs[i];
                                        const float vx = s_vals[ixj];
                                        const int32_t ix = s_idxs[ixj];
                                        const bool best_first = (i & k) == 0;
                                        const bool out_of_order = best_first
                                            ? sample_comes_before_sycl(vx, ix, vi, ii)
                                            : sample_comes_before_sycl(vi, ii, vx, ix);
                                        if (out_of_order) {
                                            s_vals[i] = vx;
                                            s_idxs[i] = ix;
                                            s_vals[ixj] = vi;
                                            s_idxs[ixj] = ii;
                                        }
                                    }
                                }
                                item.barrier(::sycl::access::fence_space::local_space);
                            }
                        }

                        if (tid == 0) {
                            out_data[batch_idx] = sample_select_sorted_sycl(
                                s_vals.get_multi_ptr<::sycl::access::decorated::no>().get(),
                                s_idxs.get_multi_ptr<::sycl::access::decorated::no>().get(),
                                total_cand, uniform_data[batch_idx], top_k, top_p, temperature);
                        }
                    });
            });
            return true;
        }

        constexpr int64_t tile_size = 2048;
        const size_t total_padded = static_cast<size_t>(padded) * static_cast<size_t>(batch);
        ops_sycl_pool_alloc<float> vals_alloc(backend);
        ops_sycl_pool_alloc<int32_t> idxs_alloc(backend);
        if (!vals_alloc.alloc(total_padded) || !idxs_alloc.alloc(total_padded)) {
            return false;
        }
        float* g_vals = vals_alloc.get();
        int32_t* g_idxs = idxs_alloc.get();
        const int64_t num_tiles = padded / tile_size;
        const ::sycl::range<2> tile_global(static_cast<size_t>(batch),
                                           static_cast<size_t>(num_tiles) * workgroup_size);
        const ::sycl::range<2> tile_local(1, workgroup_size);

        queue->submit([&](::sycl::handler& handler) {
            ::sycl::local_accessor<float, 1> s_vals(::sycl::range<1>(tile_size), handler);
            ::sycl::local_accessor<int32_t, 1> s_idxs(::sycl::range<1>(tile_size), handler);
            handler.parallel_for<SampleDistInitLocalSortSYCLKernel>(
                ::sycl::nd_range<2>(tile_global, tile_local),
                [=](::sycl::nd_item<2> item) {
                    const int64_t batch_idx = static_cast<int64_t>(item.get_group(0));
                    const int64_t tile_base = static_cast<int64_t>(item.get_group(1)) * tile_size;
                    const size_t tid = item.get_local_id(1);
                    const float* row_logits = logits_data + batch_idx * vocab;
                    float* out_vals = g_vals + batch_idx * padded + tile_base;
                    int32_t* out_idxs = g_idxs + batch_idx * padded + tile_base;

                    for (size_t i = tid; i < static_cast<size_t>(tile_size); i += workgroup_size) {
                        const int64_t global_i = tile_base + static_cast<int64_t>(i);
                        s_vals[i] = global_i < vocab ? row_logits[global_i]
                                                     : -std::numeric_limits<float>::infinity();
                        s_idxs[i] = global_i < vocab ? static_cast<int32_t>(global_i)
                                                     : std::numeric_limits<int32_t>::max();
                    }
                    item.barrier(::sycl::access::fence_space::local_space);

                    for (int64_t k = 2; k <= tile_size; k <<= 1) {
                        for (int64_t j = k >> 1; j > 0; j >>= 1) {
                            for (size_t i = tid; i < static_cast<size_t>(tile_size);
                                 i += workgroup_size) {
                                const size_t ixj = i ^ static_cast<size_t>(j);
                                if (ixj > i) {
                                    const int64_t global_i = tile_base + static_cast<int64_t>(i);
                                    const bool ascending = (global_i & k) == 0;
                                    const float vi = s_vals[i];
                                    const int32_t ii = s_idxs[i];
                                    const float vx = s_vals[ixj];
                                    const int32_t ix = s_idxs[ixj];
                                    const bool out_of_order = ascending
                                        ? sample_comes_before_sycl(vx, ix, vi, ii)
                                        : sample_comes_before_sycl(vi, ii, vx, ix);
                                    if (out_of_order) {
                                        s_vals[i] = vx;
                                        s_idxs[i] = ix;
                                        s_vals[ixj] = vi;
                                        s_idxs[ixj] = ii;
                                    }
                                }
                            }
                            item.barrier(::sycl::access::fence_space::local_space);
                        }
                    }

                    for (size_t i = tid; i < static_cast<size_t>(tile_size); i += workgroup_size) {
                        out_vals[i] = s_vals[i];
                        out_idxs[i] = s_idxs[i];
                    }
                });
        });

        const int64_t half_padded = padded >> 1;
        const size_t pair_global_x =
            static_cast<size_t>((half_padded + static_cast<int64_t>(workgroup_size) - 1) /
                                static_cast<int64_t>(workgroup_size)) *
            workgroup_size;
        const ::sycl::range<2> pair_global(static_cast<size_t>(batch), pair_global_x);

        for (int64_t k = tile_size << 1; k <= padded; k <<= 1) {
            for (int64_t j = k >> 1; j >= tile_size; j >>= 1) {
                queue->submit([&](::sycl::handler& handler) {
                    handler.parallel_for<SampleDistGlobalStepSYCLKernel>(
                        ::sycl::nd_range<2>(pair_global, tile_local),
                        [=](::sycl::nd_item<2> item) {
                            const int64_t pair_idx = static_cast<int64_t>(item.get_global_id(1));
                            if (pair_idx >= half_padded) {
                                return;
                            }
                            const int64_t batch_idx = static_cast<int64_t>(item.get_group(0));
                            float* vals = g_vals + batch_idx * padded;
                            int32_t* idxs = g_idxs + batch_idx * padded;

                            const int64_t i = (pair_idx / j) * (j << 1) + (pair_idx & (j - 1));
                            const int64_t ixj = i + j;
                            const bool ascending = (i & k) == 0;
                            const float vi = vals[i];
                            const int32_t ii = idxs[i];
                            const float vx = vals[ixj];
                            const int32_t ix = idxs[ixj];
                            const bool out_of_order = ascending
                                ? sample_comes_before_sycl(vx, ix, vi, ii)
                                : sample_comes_before_sycl(vi, ii, vx, ix);
                            if (out_of_order) {
                                vals[i] = vx;
                                idxs[i] = ix;
                                vals[ixj] = vi;
                                idxs[ixj] = ii;
                            }
                        });
                });
            }

            queue->submit([&](::sycl::handler& handler) {
                ::sycl::local_accessor<float, 1> s_vals(::sycl::range<1>(tile_size), handler);
                ::sycl::local_accessor<int32_t, 1> s_idxs(::sycl::range<1>(tile_size), handler);
                handler.parallel_for<SampleDistLocalMergeSYCLKernel>(
                    ::sycl::nd_range<2>(tile_global, tile_local),
                    [=](::sycl::nd_item<2> item) {
                        const int64_t batch_idx = static_cast<int64_t>(item.get_group(0));
                        const int64_t tile_base =
                            static_cast<int64_t>(item.get_group(1)) * tile_size;
                        const size_t tid = item.get_local_id(1);
                        float* vals = g_vals + batch_idx * padded + tile_base;
                        int32_t* idxs = g_idxs + batch_idx * padded + tile_base;
                        const bool ascending = (tile_base & k) == 0;

                        for (size_t i = tid; i < static_cast<size_t>(tile_size);
                             i += workgroup_size) {
                            s_vals[i] = vals[i];
                            s_idxs[i] = idxs[i];
                        }
                        item.barrier(::sycl::access::fence_space::local_space);

                        for (int64_t j = tile_size >> 1; j > 0; j >>= 1) {
                            for (size_t i = tid; i < static_cast<size_t>(tile_size);
                                 i += workgroup_size) {
                                const size_t ixj = i ^ static_cast<size_t>(j);
                                if (ixj > i) {
                                    const float vi = s_vals[i];
                                    const int32_t ii = s_idxs[i];
                                    const float vx = s_vals[ixj];
                                    const int32_t ix = s_idxs[ixj];
                                    const bool out_of_order = ascending
                                        ? sample_comes_before_sycl(vx, ix, vi, ii)
                                        : sample_comes_before_sycl(vi, ii, vx, ix);
                                    if (out_of_order) {
                                        s_vals[i] = vx;
                                        s_idxs[i] = ix;
                                        s_vals[ixj] = vi;
                                        s_idxs[ixj] = ii;
                                    }
                                }
                            }
                            item.barrier(::sycl::access::fence_space::local_space);
                        }

                        for (size_t i = tid; i < static_cast<size_t>(tile_size);
                             i += workgroup_size) {
                            vals[i] = s_vals[i];
                            idxs[i] = s_idxs[i];
                        }
                    });
            });
        }

        queue->submit([&](::sycl::handler& handler) {
            handler.parallel_for<SampleDistSelectSYCLKernel>(
                ::sycl::range<1>(static_cast<size_t>(batch)),
                [=](::sycl::id<1> id) {
                    const int64_t batch_idx = static_cast<int64_t>(id[0]);
                    out_data[batch_idx] = sample_select_sorted_sycl(
                        g_vals + batch_idx * padded, g_idxs + batch_idx * padded, vocab,
                        uniform_data[batch_idx], top_k, top_p, temperature);
                });
        });
        return true;
    } catch (const ::sycl::exception& e) {
        std::fprintf(stderr, "SYCL SampleDist Exception: %s\n", e.what());
        return false;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "SYCL SampleDist Exception: %s\n", e.what());
        return false;
    }
}

} // namespace sycl
} // namespace ggml_ops_ext
