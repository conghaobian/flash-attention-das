// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_OPT_KERNEL_H
#define PAGED_ATTENTION_OPT_KERNEL_H

#include "../../common/core/config.h"
#include "../../common/core/convert.h"
#include "../../common/core/arch_caps.h"
#include "../../common/core/features.h"
#include "../../common/core/intrinsics.h"
#include "../../common/core/params.h"
#include "../../common/core/partition.h"
#include "../../common/core/softmax.h"
#include "../../common/core/types.h"
#include "pv_gemm.h"
#include "qk_gemm.h"
#include "query_deal.h"

#include <cmath>
#include <type_traits>

namespace pa
{
namespace opt
{

template <typename scalar_t, bool is_kv_fp8, bool is_e4m3, int LAYOUT>
struct EpiloguePolicy
{
    static constexpr bool is_gfx936_custom_e5m2()
    {
#if PA_ARCH_HAS_CUSTOM_E5M2_FASTPATH
        return LAYOUT == PA_LAYOUT_CUSTOM && is_kv_fp8 && !is_e4m3 &&
               std::is_same<scalar_t, uint16_t>::value && PA_USE_FIXED_PAGE_PARTITIONS == 0;
#else
        return false;
#endif
    }

    __device__ __forceinline__ static int output_row(int row, int num_kv_heads, int q_heads_per_kv_head)
    {
        if constexpr (is_gfx936_custom_e5m2())
        {
            if (num_kv_heads == 1)
                return row;
        }
        return (row / q_heads_per_kv_head) * (num_kv_heads * q_heads_per_kv_head) + row % q_heads_per_kv_head;
    }

    __device__ __forceinline__ static void sync_reduction_tile(bool reuse_lds)
    {
        if constexpr (is_gfx936_custom_e5m2())
        {
            if (reuse_lds)
                lds_barrier();
            return;
        }
        __syncthreads();
    }
};

template <typename scalar_t,
          typename query_t,
          typename cache_t,
          bool is_e4m3,
          int HEAD_SIZE,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_THREADS,
          int REUSE_KV_TIMES,
          int Q_LDS_PAD,
          int REDUCE_LDS_PAD,
          bool SINK_ENABLE,
          bool ALIBI_ENABLE,
          int NUM_Q_TILES,
          int LAYOUT,
          int SMEM_SIZE_Q_BYTE,
          int SMEM_SIZE_V_BYTE,
          int SMEM_SIZE_REDUCE_BYTE,
          typename CustomPvHook = DefaultCustomPvHook>
__launch_bounds__(NUM_THREADS) __global__ void paged_attention_opt_kernel(scalar_t *__restrict__ out,
                                                                          scalar_t *__restrict__ out_tmp,
                                                                          const query_t *__restrict__ q,
                                                                          const cache_t *__restrict__ k_cache,
                                                                          const cache_t *__restrict__ v_cache,
                                                                          const int num_heads,
                                                                          const int num_kv_heads,
                                                                          const int *__restrict__ block_tables,
                                                                          const int *__restrict__ seq_lens,
                                                                          const int max_num_blocks_per_seq,
                                                                          const float *__restrict__ alibi_slopes,
                                                                          const int q_stride,
                                                                          const int k_block_stride,
                                                                          const int v_block_stride,
                                                                          int balanced_seq_len_tile,
                                                                          const scalar_t *__restrict__ s_aux_ptr,
                                                                          int mtp,
                                                                          bool fixed_page_partitions)
{
    extern __shared__ char shared_mem[];
    char *smem_q = shared_mem;
    float *smem_max = (float *)shared_mem;
    float *smem_sum = (float *)shared_mem + REUSE_KV_TIMES * (NUM_THREADS / WARP_SIZE);
    cache_t *smem_v = (cache_t *)(shared_mem + SMEM_SIZE_Q_BYTE);

    const int q_tile_idx = blockIdx.x % NUM_Q_TILES;
    const int kv_head_idx = blockIdx.x / NUM_Q_TILES;
    const int local_num_heads = num_heads / NUM_Q_TILES;

    const int partition_idx = blockIdx.y;
    const int batch_idx = blockIdx.z;

    int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    int valid_num_block_pages = DIVIDE_ROUND_UP(valid_seqlen_kv, BLOCK_SIZE);
    const int partition_pages = fixed_page_partitions ? kFixedPartitionPages : kMinPartitionPages;
    const int valid_num_partition = get_valid_num_partitions(valid_num_block_pages, balanced_seq_len_tile, partition_pages);

    if (partition_idx >= valid_num_partition)
    {
        return;
    }

    using q_compute_t = PA_query_compute_t<scalar_t, query_t, is_e4m3>;
    constexpr bool is_query_fp16 = std::is_same<q_compute_t, _Float16>::value;
    constexpr bool is_kv_fp8 = std::is_same<cache_t, uint8_t>::value;

    constexpr float scale_softmax =
        (HEAD_SIZE == 64 ? 0.125f : (HEAD_SIZE == 128 ? 0.0883883476f : (HEAD_SIZE == 192 ? 0.0721687836f : 0.0625f)));
    constexpr float scale_softmax_log2 = scale_softmax * M_LOG2E;
    constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;
    int tid = threadIdx.x;
    int warp_id = __builtin_amdgcn_readfirstlane(tid / WARP_SIZE);
    int lane_id = threadIdx.x % WARP_SIZE;

    smem_v += warp_id * (SMEM_SIZE_V_BYTE / NUM_WARPS);

    constexpr int Mloop = DIVIDE_ROUND_UP(REUSE_KV_TIMES, 16);

    float alibi_slope[Mloop];
    if constexpr (ALIBI_ENABLE)
    {
        set_alibi_slope(
            alibi_slope, alibi_slopes, num_heads, num_kv_heads, mtp, kv_head_idx, q_tile_idx, lane_id, scale_softmax);
    }

    prefetch_q_to_lds<query_t, q_compute_t, is_e4m3, HEAD_SIZE, NUM_THREADS, Q_LDS_PAD, NUM_Q_TILES>(
        q, smem_q, num_heads, num_kv_heads, mtp, kv_head_idx, batch_idx, q_stride, q_tile_idx);

    float scores_max[Mloop];
    float scores_sum[Mloop];
    float4_t acc_o[Mloop][HEAD_SIZE_V / 16];
    attention_initialize<Mloop, HEAD_SIZE_V>(scores_max, scores_sum, acc_o);

    const int start_block_idx = fixed_page_partitions
        ? partition_idx * kFixedPartitionPages
        : static_cast<int>(static_cast<int64_t>(partition_idx) * valid_num_block_pages / valid_num_partition);
    const int end_block_idx = fixed_page_partitions
        ? valid_num_block_pages
        : static_cast<int>(static_cast<int64_t>(partition_idx + 1) * valid_num_block_pages / valid_num_partition);
    const int next_group_step = (balanced_seq_len_tile - 1) * kFixedPartitionPages + NUM_WARPS;

    constexpr int k_head_stride = (PA_LAYOUT_BSHD == LAYOUT) ? HEAD_SIZE : BLOCK_SIZE * HEAD_SIZE;
    constexpr int v_head_stride = (PA_LAYOUT_BSHD == LAYOUT) ? HEAD_SIZE_V : BLOCK_SIZE * HEAD_SIZE_V;
    const cache_t *k_ptr_base = k_cache + kv_head_idx * k_head_stride;
    const cache_t *v_ptr_base = v_cache + kv_head_idx * v_head_stride;
    const int *block_table = block_tables + batch_idx * max_num_blocks_per_seq;

    for (int block_idx = start_block_idx + warp_id; block_idx < end_block_idx;
         block_idx += fixed_page_partitions && block_idx % kFixedPartitionPages >= NUM_WARPS
             ? next_group_step
             : NUM_WARPS)
    {
        const int64_t physical_block_number = static_cast<int64_t>(block_table[block_idx]);
        const cache_t *k_ptr = k_ptr_base + physical_block_number * k_block_stride;
        const cache_t *v_ptr = v_ptr_base + physical_block_number * v_block_stride;

        float4_t s_reg[Mloop][BLOCK_SIZE / 16];
        for (int m = 0; m < Mloop; m++)
        {
            for (int i = 0; i < (BLOCK_SIZE / 16); i++)
            {
                s_reg[m][i] = {0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        qk_gemm<q_compute_t, cache_t, is_query_fp16, is_kv_fp8, is_e4m3, LAYOUT, Mloop, HEAD_SIZE, BLOCK_SIZE, Q_LDS_PAD>(
            k_ptr, smem_q, local_num_heads / num_kv_heads, s_reg, block_idx, valid_seqlen_kv, num_kv_heads);

        if constexpr (ALIBI_ENABLE)
        {
            alibi_apply<Mloop, BLOCK_SIZE, NUM_Q_TILES>(s_reg,
                                                        alibi_slope,
                                                        num_heads,
                                                        num_kv_heads,
                                                        mtp,
                                                        kv_head_idx,
                                                        q_tile_idx,
                                                        lane_id,
                                                        valid_seqlen_kv,
                                                        block_idx);
        }

        apply_mtp<Mloop, BLOCK_SIZE, NUM_Q_TILES>(
            s_reg, num_heads, num_kv_heads, mtp, kv_head_idx, q_tile_idx, lane_id, valid_seqlen_kv, block_idx);

        softmax_rescale_o<Mloop, HEAD_SIZE_V, BLOCK_SIZE>(s_reg, scores_max, scores_sum, acc_o, scale_softmax_log2);

        pv_gemm<q_compute_t,
                cache_t,
                is_query_fp16,
                is_kv_fp8,
                is_e4m3,
                LAYOUT,
                Mloop,
                HEAD_SIZE_V,
                BLOCK_SIZE,
                CustomPvHook>(smem_v, v_ptr, s_reg, acc_o, block_idx, valid_seqlen_kv, num_kv_heads);
    }

    __syncthreads();

    if constexpr (SINK_ENABLE)
    {
        if (0 == partition_idx && 0 == warp_id)
        {
            apply_attention_sink<scalar_t, Mloop, HEAD_SIZE_V, NUM_Q_TILES>(scores_max,
                                                                            scores_sum,
                                                                            acc_o,
                                                                            s_aux_ptr,
                                                                            scale_softmax,
                                                                            scale_softmax_log2,
                                                                            warp_id,
                                                                            partition_idx,
                                                                            mtp,
                                                                            num_heads,
                                                                            num_kv_heads,
                                                                            kv_head_idx,
                                                                            q_tile_idx);
        }
    }

    float scores_max_new[Mloop];
    float scores_sum_new[Mloop];
    epilogue_rescale_acco<Mloop, HEAD_SIZE_V, NUM_WARPS>(scores_max,
                                                         scores_sum,
                                                         acc_o,
                                                         scores_max_new,
                                                         scores_sum_new,
                                                         smem_max,
                                                         smem_sum,
                                                         scale_softmax_log2,
                                                         warp_id,
                                                         local_num_heads,
                                                         num_kv_heads);

    using EpiPolicy = EpiloguePolicy<scalar_t, is_kv_fp8, is_e4m3, LAYOUT>;
    const int acc_row = lane_id & 15;
    const int acc_col = lane_id >> 4;
    const auto range = pa::core::make_q_tile_range<NUM_Q_TILES>(num_heads, num_kv_heads, mtp, kv_head_idx, q_tile_idx);

    scalar_t *out_ptr_base = nullptr;
    int out_head_stride = 0;
    if (1 == valid_num_partition)
    {
        out_head_stride = HEAD_SIZE_V;
        out_ptr_base = out + batch_idx * num_heads * HEAD_SIZE_V + range.q_head_begin * HEAD_SIZE_V;
    }
    else
    {
        out_head_stride = balanced_seq_len_tile * HEAD_SIZE_V;
        out_ptr_base = out_tmp + pa::core::kOutTmpOffset + batch_idx * num_heads * out_head_stride +
                       range.q_head_begin * out_head_stride + partition_idx * HEAD_SIZE_V;
    }

    constexpr int num_16x64_tiles = Mloop * (HEAD_SIZE_V / 64);
    float *smem_reduce = (float *)shared_mem;
    for (int tile_idx = 0; tile_idx < num_16x64_tiles; tile_idx++)
    {
        const int tile_idx_row = tile_idx / (HEAD_SIZE_V / 64);
        const int tile_idx_col = tile_idx % (HEAD_SIZE_V / 64);
        for (int j = 0; j < 4; j++)
        {
            *(smem_reduce + warp_id * 16 * (64 + REDUCE_LDS_PAD) + acc_row * (64 + REDUCE_LDS_PAD) + acc_col +
              4 * j + 16 * 0) = (acc_o[tile_idx_row][tile_idx_col * 4 + 0])[j];
            *(smem_reduce + warp_id * 16 * (64 + REDUCE_LDS_PAD) + acc_row * (64 + REDUCE_LDS_PAD) + acc_col +
              4 * j + 16 * 1) = (acc_o[tile_idx_row][tile_idx_col * 4 + 1])[j];
            *(smem_reduce + warp_id * 16 * (64 + REDUCE_LDS_PAD) + acc_row * (64 + REDUCE_LDS_PAD) + acc_col +
              4 * j + 16 * 2) = (acc_o[tile_idx_row][tile_idx_col * 4 + 2])[j];
            *(smem_reduce + warp_id * 16 * (64 + REDUCE_LDS_PAD) + acc_row * (64 + REDUCE_LDS_PAD) + acc_col +
              4 * j + 16 * 3) = (acc_o[tile_idx_row][tile_idx_col * 4 + 3])[j];
        }
        EpiPolicy::sync_reduction_tile(true);

        const int out_r2g_row = threadIdx.x >> 4;
        const int out_r2g_col = threadIdx.x & 15;
        const int local_row = tile_idx_row * 16 + out_r2g_row;
        if (local_row < range.tile_rows)
        {
            const int global_row = range.tile_start + local_row;
            const int out_row = EpiPolicy::output_row(global_row, num_kv_heads, range.q_heads_per_kv_head);
            const int our_col = tile_idx_col * 64 + out_r2g_col * 4;
            float4_t sums = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < NUM_WARPS; i++)
            {
                const float4_t temp_value = *((float4_t *)(smem_reduce + i * 16 * (64 + REDUCE_LDS_PAD) +
                                                           out_r2g_row * (64 + REDUCE_LDS_PAD) + out_r2g_col * 4));
                sums[0] += temp_value[0];
                sums[1] += temp_value[1];
                sums[2] += temp_value[2];
                sums[3] += temp_value[3];
            }

            using scalarx4_t = __attribute__((__vector_size__(4 * sizeof(scalar_t)))) scalar_t;
            scalarx4_t out_sums = {from_float<scalar_t>(sums[0]),
                                   from_float<scalar_t>(sums[1]),
                                   from_float<scalar_t>(sums[2]),
                                   from_float<scalar_t>(sums[3])};
            *((scalarx4_t *)(out_ptr_base + out_row * out_head_stride + our_col)) = out_sums;
        }
        EpiPolicy::sync_reduction_tile(tile_idx + 1 < num_16x64_tiles);
    }

    if (valid_num_partition > 1 && warp_id == 0 && acc_col == 0)
    {
        for (int m = 0; m < Mloop; m++)
        {
            const int local_row = m * 16 + acc_row;
            if (local_row < range.tile_rows)
            {
                const int global_row = range.tile_start + local_row;
                const int out_row = EpiPolicy::output_row(global_row, num_kv_heads, range.q_heads_per_kv_head);
                const int offset = batch_idx * num_heads * balanced_seq_len_tile +
                                   (range.q_head_begin + out_row) * balanced_seq_len_tile + partition_idx;
                float *exp_sums = reinterpret_cast<float *>(out_tmp);
                float *max = reinterpret_cast<float *>(out_tmp + pa::core::kMaxTmpOffset);
                exp_sums[offset] = scores_sum_new[m];
                max[offset] = scores_max_new[m] * scale_softmax_log2;
            }
        }
    }
}

} // namespace opt
} // namespace pa

#endif // PAGED_ATTENTION_OPT_KERNEL_H
