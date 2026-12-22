// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_DIRECT_POLICY_H
#define PAGED_ATTENTION_DIRECT_POLICY_H

#include "../core/config.h"
#include "../core/params.h"
#include "../core/types.h"

#include <cstdint>

namespace pa
{
namespace direct
{

struct PagedAttentionOptPolicy
{
    static constexpr int stages = 2;
    static constexpr int block_size = 64;
    static constexpr int num_threads = 256;
    static constexpr int q_lds_pad = 8;
    static constexpr int reduce_lds_pad = 4;
    static constexpr int max_q_rows_per_tile = 32;
};

template <int D>
struct DefaultScale
{
    static_assert(D == 64 || D == 128 || D == 192 || D == 256,
                  "DefaultScale supports head sizes 64, 128, 192 and 256");
    static constexpr float value = D == 64 ? 0.125f
        : (D == 128 ? 0.0883883476f : (D == 192 ? 0.0721687836f : 0.0625f));

    __host__ __device__ __forceinline__ static bool matches(const Paged_attention_kernel_params &p)
    {
        return p.scale == value && p.q_scale == nullptr &&
               p.k_scale == nullptr && p.v_scale == nullptr;
    }

    __device__ __forceinline__ static void apply(Paged_attention_kernel_params &p)
    {
        p.scale = value;
        p.q_scale = nullptr;
        p.k_scale = nullptr;
        p.v_scale = nullptr;
    }
};

// 16-byte buffer loads: K/V base addresses and per-page strides must be 16-byte
// aligned, and Q/O are read and written in 16 bytes as well.
__host__ __forceinline__ inline bool direct_operands_aligned(const Paged_attention_kernel_params &p,
                                                             int kv_element_bytes,
                                                             int out_element_bytes)
{
    auto aligned = [](const void *q) { return (reinterpret_cast<uintptr_t>(q) & 15u) == 0; };
    return aligned(p.out) && aligned(p.out_tmp) && aligned(p.q) &&
           aligned(p.k_cache) && aligned(p.v_cache) &&
           (static_cast<int64_t>(p.k_block_stride) * kv_element_bytes) % 16 == 0 &&
           (static_cast<int64_t>(p.v_block_stride) * kv_element_bytes) % 16 == 0 &&
           (static_cast<int64_t>(p.q_stride) * out_element_bytes) % 16 == 0;
}

// Unified direct-path work decomposition policy.
// Explicit template flags eliminate the semantic drift between gfx92a
// (ONE_PAGE_SLICE=true, RESIDENT_CAP=true) and gfx936 (both false).
template <int CTAS_PER_CU, bool ONE_PAGE_SLICE = false>
__device__ __forceinline__ bool use_direct_slice_mode(int valid_num_block_pages, int balanced_seq_len_tile)
{
    const int slice_cap = MAX_T(1, balanced_seq_len_tile / CTAS_PER_CU);
    if constexpr (ONE_PAGE_SLICE)
        return valid_num_block_pages <= slice_cap;
    else
        return valid_num_block_pages <= 2 * slice_cap;
}

template <int CTAS_PER_CU,
          bool LONG_SINGLE_STREAM = false,
          bool RESIDENT_CAP = false,
          bool ONE_PAGE_SLICE = false>
__device__ __forceinline__ int get_direct_num_partitions(int valid_num_block_pages, int balanced_seq_len_tile)
{
    constexpr int MAIN_KERNEL_NUM_WARPS = 4;
    if (use_direct_slice_mode<CTAS_PER_CU, ONE_PAGE_SLICE>(valid_num_block_pages, balanced_seq_len_tile))
    {
        return MAX_T(1, MIN_T(MAX_T(1, balanced_seq_len_tile / CTAS_PER_CU), valid_num_block_pages));
    }
    const int resident_seq_len_tile = MAX_T(1, balanced_seq_len_tile / CTAS_PER_CU);
    if constexpr (LONG_SINGLE_STREAM)
    {
        const int single_stream_tile = MAX_T(1, balanced_seq_len_tile / 2);
        if (DIVIDE_ROUND_UP(valid_num_block_pages, MAIN_KERNEL_NUM_WARPS * single_stream_tile) > 4)
        {
            balanced_seq_len_tile = single_stream_tile;
        }
    }
    const int max_seq_len_tile = MAX_T(1, DIVIDE_ROUND_UP(valid_num_block_pages, MAIN_KERNEL_NUM_WARPS));
    if (max_seq_len_tile <= balanced_seq_len_tile)
    {
        if constexpr (RESIDENT_CAP)
            return max_seq_len_tile < resident_seq_len_tile ? resident_seq_len_tile : max_seq_len_tile;
        else
            return max_seq_len_tile;
    }
    const int pages_per_warp = DIVIDE_ROUND_UP(valid_num_block_pages, MAIN_KERNEL_NUM_WARPS * balanced_seq_len_tile);
    const int parts = DIVIDE_ROUND_UP(valid_num_block_pages, MAIN_KERNEL_NUM_WARPS * pages_per_warp);
    if constexpr (RESIDENT_CAP)
        return parts < resident_seq_len_tile ? resident_seq_len_tile : parts;
    else
        return parts;
}

// Pure host-side workspace capacity check against the real buffer geometry
// (kMaxTmpOffset for float stats, workspace_bytes for kOutTmpOffset + partials).
__host__ inline bool workspace_fits_dims(int batch,
                                         int num_heads,
                                         int partitions,
                                         int head_size_v,
                                         int64_t workspace_bytes)
{
    if (partitions <= 1)
        return true;
    if (workspace_bytes <= 0)
        return false;
    const int64_t partial_slots = static_cast<int64_t>(batch) * num_heads * partitions;
    if (partial_slots * static_cast<int64_t>(sizeof(float)) >
        static_cast<int64_t>(pa::core::kMaxTmpOffset) * static_cast<int64_t>(sizeof(uint16_t)))
        return false;
    if (static_cast<int64_t>(pa::core::kOutTmpOffset) * static_cast<int64_t>(sizeof(uint16_t)) +
            partial_slots * head_size_v * static_cast<int64_t>(sizeof(uint16_t)) >
        workspace_bytes)
        return false;
    return true;
}

// Unified host-side workspace capacity check for all arch backends
// (gfx92a / gfx936 / gfx938). Does not artificially clamp by a precomputed
// generic partition estimate.
__host__ inline bool workspace_fits(const Paged_attention_kernel_params &p,
                                    const pa::ArchLaunchContext &ctx,
                                    int partitions,
                                    int head_size_v)
{
    if (partitions <= 1)
        return true;
    if (p.out_tmp == nullptr)
        return false;
    return workspace_fits_dims(p.batch, p.num_heads, partitions, head_size_v, ctx.workspace_bytes);
}

} // namespace direct
} // namespace pa

#endif // PAGED_ATTENTION_DIRECT_POLICY_H
