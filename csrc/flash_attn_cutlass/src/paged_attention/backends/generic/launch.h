// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_OPT_LAUNCH_H
#define PAGED_ATTENTION_OPT_LAUNCH_H

#include "../../common/core/combine.h"
#include "../../common/core/config.h"
#include "../../common/core/params.h"
#include "../../common/funcs_declare.h"
#include "../../common/structs.h"
#include "custom_pv_hook.h"
#include "kernel.h"

#include <type_traits>

template <typename scalar_t,
          typename query_t,
          typename cache_t,
          bool is_e4m3,
          int HEAD_SIZE,
          int HEAD_SIZE_V,
          int LAYOUT>
void paged_attention_generic_launcher(Paged_attention_params &params, cudaStream_t stream)
{
    constexpr int BLOCK_SIZE = 64;
    constexpr int NUM_THREADS = 256;
    constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;

    constexpr int Q_LDS_PAD = is_e4m3 ? 16 : 8;
    constexpr int REDUCE_LDS_PAD = 4;

    constexpr bool SINK_ENABLE = false;
    constexpr bool ALIBI_ENABLE = false;

    constexpr bool fixed_page_partitions = PA_USE_FIXED_PAGE_PARTITIONS != 0;

    REUSEKV_SWITCH(params.reuse_kv, [&] {
        constexpr int NUM_Q_TILES = DIVIDE_ROUND_UP(REUSE_KV_TIMES, 32);
        constexpr int Q_TILE = DIVIDE_ROUND_UP(REUSE_KV_TIMES, NUM_Q_TILES);

        using Kernel_traits = PA_kernel_traits<HEAD_SIZE,
                                               HEAD_SIZE_V,
                                               scalar_t,
                                               query_t,
                                               cache_t,
                                               REUSE_KV_TIMES,
                                               LAYOUT,
                                               SINK_ENABLE,
                                               ALIBI_ENABLE,
                                               NUM_THREADS,
                                               NUM_WARPS,
                                               BLOCK_SIZE,
                                               is_e4m3,
                                               Q_LDS_PAD,
                                               REDUCE_LDS_PAD,
                                               NUM_Q_TILES,
                                               Q_TILE>;

        using Config = PA_kernel_config<Kernel_traits>;
        Config kernel_config(params.num_kv_heads, params.balanced_seq_len_tile, params.batch);

        using CustomPvHook = std::conditional_t<
            LAYOUT == PA_LAYOUT_CUSTOM && !is_e4m3 && std::is_same<cache_t, uint8_t>::value,
            pa::opt::CustomE5m2PvHook,
            pa::opt::DefaultCustomPvHook>;

        pa::opt::paged_attention_opt_kernel<scalar_t,
                                            query_t,
                                            cache_t,
                                            is_e4m3,
                                            HEAD_SIZE,
                                            HEAD_SIZE_V,
                                            BLOCK_SIZE,
                                            NUM_THREADS,
                                            Q_TILE,
                                            Q_LDS_PAD,
                                            REDUCE_LDS_PAD,
                                            SINK_ENABLE,
                                            ALIBI_ENABLE,
                                            NUM_Q_TILES,
                                            LAYOUT,
                                            Config::SMEM_SIZE_Q_BYTE,
                                            Config::SMEM_SIZE_V_BYTE,
                                            Config::SMEM_SIZE_REDUCE_BYTE,
                                            CustomPvHook>
            <<<kernel_config.grid_size, kernel_config.block_size, Config::SMEM_SIZE_TOTAL_BYTE, stream>>>(
                reinterpret_cast<scalar_t *>(params.out_ptr),
                reinterpret_cast<scalar_t *>(params.out_tmp),
                reinterpret_cast<query_t *>(params.query_ptr),
                reinterpret_cast<cache_t *>(params.key_cache_ptr),
                reinterpret_cast<cache_t *>(params.value_cache_ptr),
                params.num_heads,
                params.num_kv_heads,
                params.block_tables_ptr,
                params.seq_lens_ptr,
                params.max_num_blocks_per_seq,
                reinterpret_cast<const float *>(params.alibi_slopes_ptr),
                params.q_stride,
                params.k_block_stride,
                params.v_block_stride,
                params.balanced_seq_len_tile,
                reinterpret_cast<const scalar_t *>(params.s_aux_ptr),
                params.mtp,
                fixed_page_partitions);

        if (params.balanced_seq_len_tile > 1)
        {
            dim3 reduce_grid_size(params.num_heads, params.batch);
            if constexpr (LAYOUT == PA_LAYOUT_CUSTOM && !is_e4m3 && std::is_same<cache_t, uint8_t>::value &&
                          !fixed_page_partitions)
            {
                if (params.prefer_parallel_combine && params.balanced_seq_len_tile <= 512)
                {
                    const int smem = (2 * params.balanced_seq_len_tile + 4 * HEAD_SIZE_V + 4) * sizeof(float);
                    paged_attention_combine_parallel<scalar_t, HEAD_SIZE_V, BLOCK_SIZE>
                        <<<reduce_grid_size, 256, smem, stream>>>(reinterpret_cast<scalar_t *>(params.out_ptr),
                                                                  reinterpret_cast<const scalar_t *>(params.out_tmp),
                                                                  params.seq_lens_ptr,
                                                                  params.balanced_seq_len_tile,
                                                                  params.num_heads);
                    return;
                }
            }
            dim3 reduce_block_size(64);
            int reduce_smem_size = params.balanced_seq_len_tile * 2 * sizeof(float);
            paged_attention_combine_opt<scalar_t, HEAD_SIZE_V, 64, BLOCK_SIZE>
                <<<reduce_grid_size, reduce_block_size, reduce_smem_size, stream>>>(
                    reinterpret_cast<scalar_t *>(params.out_ptr),
                    reinterpret_cast<scalar_t *>(params.out_tmp),
                    params.seq_lens_ptr,
                    params.balanced_seq_len_tile,
                    params.num_heads,
                    fixed_page_partitions ? params.mtp : 0);
        }
    });
}

#endif // PAGED_ATTENTION_OPT_LAUNCH_H
