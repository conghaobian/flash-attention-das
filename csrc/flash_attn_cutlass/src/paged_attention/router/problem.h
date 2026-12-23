// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_ROUTER_PROBLEM_H
#define PAGED_ATTENTION_ROUTER_PROBLEM_H

// Pure C++ host-side problem description, device info, and launch plan.
// Zero PyTorch / c10 / ATen dependencies.

#include "../common/core/config.h"

#include <cstdint>
#include <string>

namespace pa
{

enum class Arch
{
    Unknown,
    Gfx928,
    Gfx92a,
    Gfx936,
    Gfx938
};

enum class Layout
{
    Custom = PA_LAYOUT_CUSTOM,
    Bhsd = PA_LAYOUT_BHSD,
    Bshd = PA_LAYOUT_BSHD
};

enum class Dtype
{
    Bf16 = PA_DTYPE_BF16,
    Fp16 = PA_DTYPE_FP16,
    E5m2 = PA_DTYPE_E5M2,
    E4m3 = PA_DTYPE_E4M3
};

struct DeviceInfo
{
    int device_id = 0;
    Arch arch = Arch::Unknown;
    int num_cus = 0;
};

struct ProblemDesc
{
    Layout layout = Layout::Custom;
    Dtype out_dtype = Dtype::Bf16;
    Dtype query_dtype = Dtype::Bf16;
    Dtype cache_dtype = Dtype::Bf16;
    int batch = 0;
    int mtp = 1;
    int q_heads = 0;
    int num_heads = 0; // mtp * q_heads
    int num_kv_heads = 0;
    int head_dim_qk = 0;
    int head_dim_v = 0;
    int page_size = 64;
    int max_num_blocks_per_seq = 0;
    int reuse_kv = 4;
    int window_size_left = -1;
    int raw_window_right = -1;
    int effective_window_right = -1; // 0 when is_causal is true
    float scale = 1.0f;
    bool is_causal = true;
    bool has_alibi = false;
    bool has_sink = false;
    bool sink_per_head = false;
    bool native_fp8 = false;
    bool print_param = false;
};

struct LaunchPlan
{
    const char *backend = nullptr;
    int partitions = 1;
    int64_t workspace_bytes = 0;
};

inline Arch parse_arch(const std::string &arch_prefix)
{
    if (arch_prefix == "gfx928")
        return Arch::Gfx928;
    if (arch_prefix == "gfx92a")
        return Arch::Gfx92a;
    if (arch_prefix == "gfx936")
        return Arch::Gfx936;
    if (arch_prefix == "gfx938")
        return Arch::Gfx938;
    return Arch::Unknown;
}

inline bool arch_supports_e4m3(Arch a) { return a == Arch::Gfx92a || a == Arch::Gfx938; }
inline bool arch_supports_e5m2(Arch a) { return a == Arch::Gfx928 || a == Arch::Gfx936; }
inline bool arch_prefers_parallel_custom_combine(Arch a) { return a == Arch::Gfx936; }

inline bool can_use_opt_dims(const ProblemDesc &desc)
{
    return (desc.head_dim_qk == 128 || desc.head_dim_qk == 256) &&
           (desc.head_dim_v == 128 || desc.head_dim_v == 256) &&
           desc.page_size == 64;
}

inline bool has_special_features(const ProblemDesc &desc)
{
    return desc.window_size_left >= 0 || desc.raw_window_right >= 0 || desc.has_alibi || desc.has_sink;
}

inline int clamp_partitions_to_workspace(int batch,
                                         int num_heads,
                                         int partitions,
                                         int head_dim_v,
                                         int64_t workspace_bytes)
{
    int p = partitions < 1 ? 1 : partitions;
    while (p > 1 && !pa::core::workspace_fits_dims(batch, num_heads, p, head_dim_v, workspace_bytes))
    {
        p = p > 2 ? p / 2 : 1;
    }
    return p;
}

} // namespace pa

#endif // PAGED_ATTENTION_ROUTER_PROBLEM_H
