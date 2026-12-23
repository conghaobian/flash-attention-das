// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_ROUTER_ROUTER_H
#define PAGED_ATTENTION_ROUTER_ROUTER_H

// Single source of truth for PA backend routing (priority-ordered function-pointer table).
// Eliminates scattered routing decisions and enum-based if/else chains. Every backend
// is a peer, validated against real workspace capacity, and populates LaunchPlan with
// the actual partition count launched.

#include "../common/core/partition.h"
#include "../common/funcs_declare.h"
#include "../common/structs.h"
#include "problem.h"

#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdio>
#include <functional>

namespace pa
{
namespace router
{

using LaunchFn = bool (*)(const ProblemDesc &desc,
                          const DeviceInfo &dev,
                          int base_partitions,
                          Paged_attention_params &params,
                          const std::function<void()> &prepare_fallback_query,
                          cudaStream_t stream);

struct BackendEntry
{
    const char *name;
    bool (*eligible)(const ProblemDesc &desc, const DeviceInfo &dev);
    LaunchFn launch;
};

inline bool eligible_base_fast(const ProblemDesc &desc)
{
    // Arch and generic kernels always apply a causal mask when mtp > 1.
    // Non-causal calls with mtp > 1 must route to fallback (simple).
    return can_use_opt_dims(desc) && (desc.is_causal || desc.mtp == 1) && !has_special_features(desc);
}

inline bool eligible_gfx938(const ProblemDesc &desc, const DeviceInfo &dev)
{
    return PA_ENABLE_GFX938 != 0 && dev.arch == Arch::Gfx938 && eligible_base_fast(desc) &&
           desc.layout != Layout::Custom && desc.cache_dtype == Dtype::E4m3 &&
           desc.query_dtype == desc.out_dtype && desc.head_dim_qk == desc.head_dim_v;
}

inline bool eligible_gfx936(const ProblemDesc &desc, const DeviceInfo &dev)
{
    return PA_ENABLE_GFX936 != 0 && dev.arch == Arch::Gfx936 && eligible_base_fast(desc) &&
           desc.layout != Layout::Custom && desc.cache_dtype != Dtype::E4m3 &&
           desc.query_dtype == desc.out_dtype && desc.head_dim_qk == desc.head_dim_v;
}

inline bool eligible_gfx92a(const ProblemDesc &desc, const DeviceInfo &dev)
{
    return PA_ENABLE_GFX92A != 0 && dev.arch == Arch::Gfx92a && eligible_base_fast(desc) &&
           desc.layout != Layout::Custom && desc.query_dtype == desc.out_dtype &&
           desc.head_dim_qk == desc.head_dim_v;
}

inline bool eligible_generic(const ProblemDesc &desc, const DeviceInfo &)
{
    return eligible_base_fast(desc);
}

inline bool eligible_fallback(const ProblemDesc &, const DeviceInfo &)
{
    return true;
}

template <bool (*ArchFn)(Paged_attention_params &, cudaStream_t)>
inline bool launch_arch(const ProblemDesc &,
                        const DeviceInfo &,
                        int base_partitions,
                        Paged_attention_params &params,
                        const std::function<void()> &,
                        cudaStream_t stream)
{
    params.balanced_seq_len_tile = base_partitions;
    return ArchFn(params, stream);
}

inline bool launch_generic(const ProblemDesc &desc,
                           const DeviceInfo &,
                           int base_partitions,
                           Paged_attention_params &params,
                           const std::function<void()> &,
                           cudaStream_t stream)
{
    const int safe_parts = clamp_partitions_to_workspace(
        desc.batch, desc.num_heads, base_partitions, desc.head_dim_v, params.workspace_bytes);
    params.balanced_seq_len_tile = safe_parts;
    run_paged_attention_generic(params, stream);
    return true;
}

inline bool launch_fallback(const ProblemDesc &desc,
                            const DeviceInfo &,
                            int base_partitions,
                            Paged_attention_params &params,
                            const std::function<void()> &prepare_fallback_query,
                            cudaStream_t stream)
{
    int parts = base_partitions;
    if (desc.window_size_left >= 0)
    {
        const int64_t window_pages =
            (static_cast<int64_t>(desc.window_size_left) + desc.mtp + 63 + 63) / 64;
        const int64_t table_tiles = static_cast<int64_t>(desc.max_num_blocks_per_seq) * (desc.page_size / 64);
        parts = get_valid_num_partitions(static_cast<int>(std::min(window_pages, table_tiles)), parts);
    }
    const int safe_parts = clamp_partitions_to_workspace(
        desc.batch, desc.num_heads, parts, desc.head_dim_v, params.workspace_bytes);
    params.balanced_seq_len_tile = safe_parts;
    prepare_fallback_query();
    run_paged_attention_simple(params, stream);
    return true;
}

// Explicit priority table: first matching backend that accepts the problem wins.
inline constexpr BackendEntry kBackends[] = {
    {"arch_gfx938", eligible_gfx938, launch_arch<run_paged_attention_gfx938>},
    {"arch_gfx936", eligible_gfx936, launch_arch<run_paged_attention_gfx936>},
    {"arch_gfx92a", eligible_gfx92a, launch_arch<run_paged_attention_gfx92a>},
    {"generic", eligible_generic, launch_generic},
    {"fallback", eligible_fallback, launch_fallback},
};

inline int compute_base_partitions(const ProblemDesc &desc, const DeviceInfo &dev)
{
    const int64_t target_blocks = 4LL * dev.num_cus;
    const int64_t groups = static_cast<int64_t>(desc.batch) * desc.num_kv_heads;
    const int64_t div = groups > 0 ? (target_blocks + groups - 1) / groups : 1;
    return static_cast<int>(std::max<int64_t>(1, div));
}

inline void log_dispatch(const ProblemDesc &desc, const LaunchPlan &plan)
{
    std::printf("PA_ROUTER backend=%s layout=%d qk=%d v=%d page=%d b=%d mtp=%d hq=%d hkv=%d causal=%d "
                "win=[%d,%d] parts=%d ws=%lld\n",
                plan.backend,
                static_cast<int>(desc.layout),
                desc.head_dim_qk,
                desc.head_dim_v,
                desc.page_size,
                desc.batch,
                desc.mtp,
                desc.q_heads,
                desc.num_kv_heads,
                static_cast<int>(desc.is_causal),
                desc.window_size_left,
                desc.effective_window_right,
                plan.partitions,
                static_cast<long long>(plan.workspace_bytes));
}

inline LaunchPlan dispatch(const ProblemDesc &desc,
                           const DeviceInfo &dev,
                           Paged_attention_params &params,
                           const std::function<void()> &prepare_fallback_query,
                           cudaStream_t stream)
{
    const int base_partitions = compute_base_partitions(desc, dev);
    for (const auto &entry : kBackends)
    {
        if (!entry.eligible(desc, dev))
            continue;
        if (!entry.launch(desc, dev, base_partitions, params, prepare_fallback_query, stream))
            continue;

        const LaunchPlan plan{entry.name, params.balanced_seq_len_tile, params.workspace_bytes};
        if (desc.print_param)
            log_dispatch(desc, plan);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return plan;
    }
    TORCH_CHECK(false, "No PA backend supports this configuration");
}

} // namespace router
} // namespace pa

#endif // PAGED_ATTENTION_ROUTER_ROUTER_H
