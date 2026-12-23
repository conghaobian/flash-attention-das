// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_CORE_PARAMS_H
#define PAGED_ATTENTION_CORE_PARAMS_H

// Pure POD device parameter ABI and compile-time kernel configuration.
// Zero PyTorch / c10 / ATen dependencies.

#include "config.h"
#include "types.h"

#include <cstdint>
#include <type_traits>

namespace pa
{
struct ArchLaunchContext
{
    int num_cus;
    int64_t workspace_bytes;
    int *used_partitions = nullptr;
};
} // namespace pa

// Device parameter ABI shared by the per-arch native kernels.
// Kept verbatim: arch kernels depend on the exact layout and field names.
struct Paged_attention_kernel_params
{
    void *__restrict__ out;
    void *__restrict__ out_tmp;
    const void *__restrict__ q;
    const void *__restrict__ k_cache;
    const void *__restrict__ v_cache;
    const int num_heads;
    const int num_kv_heads;
    const int *__restrict__ block_tables;
    const int *__restrict__ seq_lens;
    const int max_num_blocks_per_seq;
    const float *__restrict__ alibi_slopes;
    const int q_stride;
    const int k_block_stride;
    const int v_block_stride;
    int balanced_seq_len_tile;
    const void *__restrict__ s_aux_ptr;
    int mtp;

    int batch;
    bool print_param;

    float scale;
    const float *q_scale;
    const float *k_scale;
    const float *v_scale;
};

template <int HEAD_SIZE_,
          int HEAD_SIZE_V_,
          typename scalar_t_, // out dtype
          typename query_t_,  // query dtype
          typename cache_t_,  // kv dtype
          int REUSE_KV_TIMES_,
          int LAYOUT_,
          bool SINK_ENABLE_,
          bool ALIBI_ENABLE_,
          int NUM_THREADS_,
          int NUM_WARPS_,
          int BLOCK_SIZE_,
          bool is_e4m3_,
          int Q_LDS_PAD_,
          int REDUCE_LDS_PAD_,
          int NUM_Q_TILES_,
          int Q_TILE_>
struct PA_kernel_traits
{
    static constexpr int HEAD_SIZE = HEAD_SIZE_;
    static constexpr int HEAD_SIZE_V = HEAD_SIZE_V_;
    static constexpr int REUSE_KV_TIMES = REUSE_KV_TIMES_;

    static constexpr int LAYOUT = LAYOUT_;
    static constexpr bool SINK_ENABLE = SINK_ENABLE_;
    static constexpr bool ALIBI_ENABLE = ALIBI_ENABLE_;
    static constexpr int NUM_THREADS = NUM_THREADS_;
    static constexpr int NUM_WARPS = NUM_WARPS_;
    static constexpr int BLOCK_SIZE = BLOCK_SIZE_;

    static constexpr bool is_e4m3 = is_e4m3_;
    static constexpr int Q_LDS_PAD = Q_LDS_PAD_;
    static constexpr int REDUCE_LDS_PAD = REDUCE_LDS_PAD_;
    static constexpr int NUM_Q_TILES = NUM_Q_TILES_;
    static constexpr int Q_TILE = Q_TILE_;

    using scalar_t = scalar_t_;
    using query_t = query_t_;
    using cache_t = cache_t_;
};

// E5M2 queries are expanded to the output's 16-bit type for LDS and MMAC.
template <typename Out, typename Query, bool IsE4M3>
using PA_query_compute_t = std::conditional_t<!IsE4M3 && sizeof(Query) == sizeof(uint8_t), Out, Query>;

template <typename Kernel_traits>
struct PA_kernel_config
{
    using Traits = Kernel_traits;
    static constexpr bool IS_CUSTOM = Traits::LAYOUT == PA_LAYOUT_CUSTOM;
    static constexpr bool IS_BHSD = Traits::LAYOUT == PA_LAYOUT_BHSD;
    static constexpr bool IS_BSHD = Traits::LAYOUT == PA_LAYOUT_BSHD;
    static constexpr bool IS_E4M3 = Traits::is_e4m3;

    static constexpr int SMEM_SIZE_Q_BYTE = []() constexpr {
        using q_compute_t = PA_query_compute_t<typename Traits::scalar_t, typename Traits::query_t, IS_E4M3>;
        constexpr int element_bytes = IS_E4M3 ? sizeof(uint8_t) : sizeof(q_compute_t);

        constexpr int raw_bytes = Traits::Q_TILE * (Traits::HEAD_SIZE + Traits::Q_LDS_PAD) * element_bytes;

        // The token-major E4M3 PV matrix load on gfx92a needs a 2 KB-aligned LDS destination.
        constexpr int alignment = IS_E4M3 && !IS_CUSTOM ? 32 * 64 : 128;
        return (raw_bytes + alignment - 1) / alignment * alignment;
    }();

    static constexpr int SMEM_SIZE_V_BYTE = []() constexpr {
        if constexpr (IS_CUSTOM)
        {
            return 0;
        }
        else if constexpr (IS_E4M3)
        {
            // gfx938 / gfx92a: matrix_load_64x32_b8
            return Traits::NUM_WARPS * 32 * 64 * sizeof(uint8_t);
        }
        else
        {
            // gfx936: two matrix_load_b8 instructions
            return Traits::NUM_WARPS * 2 * 8 * 128 * sizeof(uint8_t);
        }
    }();

    static constexpr int SMEM_SIZE_REDUCE_BYTE =
        Traits::NUM_WARPS * 16 * (16 * 4 + Traits::REDUCE_LDS_PAD) * sizeof(float);

    static constexpr int SMEM_SIZE_TOTAL_BYTE = []() constexpr {
        if constexpr (IS_CUSTOM)
        {
            return SMEM_SIZE_Q_BYTE > SMEM_SIZE_REDUCE_BYTE ? SMEM_SIZE_Q_BYTE : SMEM_SIZE_REDUCE_BYTE;
        }
        else
        {
            constexpr int QV_SIZE = SMEM_SIZE_Q_BYTE + SMEM_SIZE_V_BYTE;
            return QV_SIZE > SMEM_SIZE_REDUCE_BYTE ? QV_SIZE : SMEM_SIZE_REDUCE_BYTE;
        }
    }();

    PA_kernel_config(int num_kv_heads, int balanced_seq_len_tile, int batch)
        : grid_size(num_kv_heads * Traits::NUM_Q_TILES, balanced_seq_len_tile, batch)
        , block_size(Traits::NUM_THREADS)
    {
        static_assert(IS_CUSTOM || IS_BHSD || IS_BSHD, "PA_kernel_config: invalid LAYOUT");
    }

    dim3 grid_size;
    dim3 block_size;
};

#endif // PAGED_ATTENTION_CORE_PARAMS_H
