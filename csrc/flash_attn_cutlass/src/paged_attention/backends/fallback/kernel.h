// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_SIMPLE_KERNEL_H
#define PAGED_ATTENTION_SIMPLE_KERNEL_H

#include "../../common/core/arch_caps.h"
#include "../../common/core/features.h"
#include "../../common/core/softmax.h"
#include "gemm_b16.h"
#include "gemm_fp8.h"
#include "types.h"

#include <cfloat>
#include <cmath>
#include <type_traits>

namespace pa
{
namespace simple
{

// Main and combine partition 64-token tiles, independently of physical page size.
// One CTA handles one Q tile and one KV tile partition.
template <int Layout,
          typename Out,
          typename Query,
          typename Cache,
          bool NativeFp8,
          bool E4M3,
          int Dim,
          int ValueDim,
          int QueryRows,
          int QueryTiles,
          int SmemQBytes,
          int SmemVBytes>
__global__ __launch_bounds__(kThreads) void paged_attention_simple_kernel(Out *out,
                                                                          Out *out_tmp,
                                                                          const Query *q,
                                                                          const Cache *k_cache,
                                                                          const Cache *v_cache,
                                                                          int num_heads,
                                                                          int num_kv_heads,
                                                                          const int *block_tables,
                                                                          const int *seq_lens,
                                                                          int max_num_blocks_per_seq,
                                                                          int q_stride,
                                                                          int k_block_stride,
                                                                          int v_block_stride,
                                                                          int balanced_seq_len_tile,
                                                                          int mtp,
                                                                          int page_size,
                                                                          Window window,
                                                                          const float *alibi_slopes,
                                                                          const Out *sinks,
                                                                          bool sink_per_head)
{
    extern __shared__ char shared_mem[];
#if !PA_ARCH_HAS_NATIVE_FP8
    if constexpr (NativeFp8)
        return;
    else
#endif
    {
        using scalar_t = Out;
        using cache_t = Cache;
        using scalarx4_t = __attribute__((vector_size(4 * sizeof(Out)))) Out;
        using scalarx8_t = __attribute__((vector_size(8 * sizeof(Out)))) Out;
        using query_vec = __attribute__((vector_size(8 * sizeof(Query)))) Query;
        using query_lds_t = std::conditional_t<NativeFp8, uint8_t, Out>;

        auto *smem_q = reinterpret_cast<query_lds_t *>(shared_mem);
        auto *smem_v = reinterpret_cast<Cache *>(smem_q + SmemQBytes / sizeof(query_lds_t));
        auto *smem_max = reinterpret_cast<float *>(shared_mem);
        auto *smem_sum = smem_max + QueryRows * kWarps;
        const int q_tile_idx = blockIdx.x % QueryTiles;

        const int kv_head_idx = blockIdx.x / QueryTiles;

        const int rows_per_kv = num_heads / num_kv_heads;
        const int q_heads_per_kv = rows_per_kv / mtp;
        const int tile_rows = rows_per_kv / QueryTiles;
        const int tile_start = q_tile_idx * tile_rows;

        const int partition_idx = blockIdx.y;
        const int batch_idx = blockIdx.z;

        int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
        if (valid_seqlen_kv <= 0)
        {
            if (blockIdx.x == 0 && blockIdx.y == 0)
            {
                auto *dst = out + int64_t(batch_idx) * num_heads * ValueDim;
                for (int i = threadIdx.x; i < num_heads * ValueDim; i += kThreads)
                {
                    dst[i] = 0;
                }
            }
            return;
        }
        const int first_page = window.first_page(valid_seqlen_kv, mtp);
        const int valid_num_block_pages = ceil_div(valid_seqlen_kv, kPageSize) - first_page;
        int valid_num_partition = get_valid_num_partitions(valid_num_block_pages, balanced_seq_len_tile);

        if (partition_idx >= valid_num_partition)
        {
            return;
        }

        constexpr bool is_query_fp16 = std::is_same<scalar_t, _Float16>::value;

        constexpr bool is_kv_fp8 = std::is_same<cache_t, uint8_t>::value;

        constexpr float scale_softmax =
            (Dim == 64 ? 0.125f : (Dim == 128 ? 0.0883883476f : (Dim == 192 ? 0.0721687836f : 0.0625f)));
        constexpr float scale_softmax_log2 = scale_softmax * M_LOG2E;
        int tid = threadIdx.x;
        int warp_id = __builtin_amdgcn_readfirstlane(tid / WARP_SIZE);
        int lane_id = threadIdx.x % WARP_SIZE;

        smem_v += warp_id * (SmemVBytes / sizeof(Cache) / kWarps);

        constexpr int Mloop = ceil_div(QueryRows, 16);

        // Flatten query tokens and heads that share a KV head into one LDS tile.
        for (int i = tid * 8; i < tile_rows * Dim; i += kThreads * 8)
        {
            const int row = tile_start + i / Dim;
            const int col = i % Dim;
            const int head =
                row / q_heads_per_kv * (num_heads / mtp) + kv_head_idx * q_heads_per_kv + row % q_heads_per_kv;
            const auto *src = q + batch_idx * q_stride + head * Dim + col;
            auto *dst = smem_q + (i / Dim) * (Dim + kQueryPad) + col;
            if constexpr (NativeFp8)
            {
                intx2 packed;
                if constexpr (std::is_same<Query, uint8_t>::value)
                {
                    packed = *reinterpret_cast<const intx2 *>(src);
                }
                else
                {
                    const auto values = *reinterpret_cast<const query_vec *>(src);
                    packed[0] = to_f8_from_f32<E4M3>(
                        to_float(values[0]), to_float(values[1]), to_float(values[2]), to_float(values[3]));
                    packed[1] = to_f8_from_f32<E4M3>(
                        to_float(values[4]), to_float(values[5]), to_float(values[6]), to_float(values[7]));
                }
                *reinterpret_cast<intx2 *>(dst) = packed;
            }
            else
            {
                *reinterpret_cast<scalarx8_t *>(dst) = *reinterpret_cast<const scalarx8_t *>(src);
            }
        }
        __syncthreads();

        float scores_max[Mloop];
        float scores_sum[Mloop];
        float4_t acc_o[Mloop][ValueDim / 16];
        attention_initialize<Mloop, ValueDim>(scores_max, scores_sum, acc_o);

        float alibi_slope[Mloop];
        if (alibi_slopes != nullptr)
        {
            set_alibi_slope<Mloop, QueryTiles>(
                alibi_slope, alibi_slopes, num_heads, num_kv_heads, mtp, kv_head_idx, q_tile_idx, lane_id,
                scale_softmax);
        }

        const int start_block_idx =
            first_page + int(int64_t(partition_idx) * valid_num_block_pages / valid_num_partition);
        const int end_block_idx =
            first_page + int(int64_t(partition_idx + 1) * valid_num_block_pages / valid_num_partition);
        const int first_query_pos = valid_seqlen_kv - mtp + tile_start / q_heads_per_kv;
        const int last_query_pos = valid_seqlen_kv - mtp + (tile_start + tile_rows - 1) / q_heads_per_kv;

        const int k_head_stride = (Layout == 2 ? 1 : page_size) * Dim;
        const int v_head_stride = (Layout == 2 ? 1 : page_size) * ValueDim;
        const int page_shift = page_size == 2 * kPageSize ? 1 : 0;
        const int k_token_stride = (Layout == 2 ? num_kv_heads : 1) * Dim;
        const int v_token_stride = Layout == 0 ? 1 : (Layout == 2 ? num_kv_heads : 1) * ValueDim;
        const cache_t *k_ptr_base = k_cache + kv_head_idx * k_head_stride;
        const cache_t *v_ptr_base = v_cache + kv_head_idx * v_head_stride;

        const int *block_table = block_tables + batch_idx * max_num_blocks_per_seq;

        for (int block_idx = (start_block_idx + warp_id); block_idx < end_block_idx; block_idx += kWarps)
        {
            // block_idx counts 64-token tiles. Two tiles share one 128-token page.
            const int table_idx = block_idx >> page_shift;
            const int token_offset = (block_idx & page_shift) * kPageSize;
            const int64_t physical_block_number = block_table[table_idx];
            const cache_t *k_ptr =
                k_ptr_base + physical_block_number * k_block_stride + int64_t(token_offset) * k_token_stride;
            const cache_t *v_ptr =
                v_ptr_base + physical_block_number * v_block_stride + int64_t(token_offset) * v_token_stride;

            float4_t s_reg[Mloop][kPageSize / 16];
            for (int m = 0; m < Mloop; m++)
            {
                for (int i = 0; i < (kPageSize / 16); i++)
                {
                    s_reg[m][i] = {0.0f, 0.0f, 0.0f, 0.0f};
                }
            }

            if constexpr (NativeFp8)
            {
                if constexpr (Dim == 256)
                {
                    qk_gemm_func_single_buffer_k_fp8<Layout,
                                                     Mloop,
                                                     Dim,
                                                     kPageSize,
                                                     kPageSize,
                                                     E4M3,
                                                     kQueryPad,
                                                     QueryTiles>(
                        k_ptr, smem_q, tile_rows, s_reg, block_idx, valid_seqlen_kv);
                }
                else
                {
                    qk_gemm_func_with_prefetch_k_fp8<Layout,
                                                     Mloop,
                                                     Dim,
                                                     kPageSize,
                                                     kPageSize,
                                                     kStages,
                                                     E4M3,
                                                     kQueryPad,
                                                     QueryTiles>(
                        k_ptr, smem_q, tile_rows, s_reg, block_idx, valid_seqlen_kv);
                }
            }
            else if constexpr (Layout == 0)
            {
                qk_gemm_func_with_prefetch_k<scalarx8_t,
                                             scalarx4_t,
                                             Out,
                                             Cache,
                                             Mloop,
                                             Dim,
                                             kPageSize,
                                             kPageSize,
                                             is_query_fp16,
                                             kStages,
                                             is_kv_fp8,
                                             E4M3,
                                             kQueryPad>(k_ptr, smem_q, tile_rows, s_reg, block_idx, valid_seqlen_kv);
            }
            else
            {
                qk_gemm_func_single_buffer_token_major<Layout,
                                                       scalarx8_t,
                                                       scalarx4_t,
                                                       Out,
                                                       Cache,
                                                       Mloop,
                                                       Dim,
                                                       kPageSize,
                                                       kPageSize,
                                                       is_query_fp16,
                                                       kStages,
                                                       is_kv_fp8,
                                                       E4M3,
                                                       kQueryPad,
                                                       QueryTiles>(
                    k_ptr, smem_q, tile_rows, s_reg, block_idx, valid_seqlen_kv);
            }

            // ALiBi applies to every visible key; without it only boundary pages need this loop.
            const int page_start = block_idx * kPageSize;
            const int64_t page_end = int64_t(page_start) + kPageSize - 1;
            if (alibi_slopes != nullptr || page_end >= valid_seqlen_kv ||
                (window.left >= 0 && page_start < int64_t(last_query_pos) - window.left) ||
                (window.right >= 0 && page_end > int64_t(first_query_pos) + window.right))
            {
                for (int m = 0; m < Mloop; ++m)
                {
                    const int row = m * 16 + (lane_id & 15);
                    if (row >= tile_rows)
                        continue;
                    const int64_t query_pos = valid_seqlen_kv - mtp + (tile_start + row) / q_heads_per_kv;
                    const int64_t left = window.left >= 0 ? MAX_T<int64_t>(0, query_pos - window.left) : 0;
                    const int64_t right = window.right >= 0
                                              ? MIN_T<int64_t>(valid_seqlen_kv - 1, query_pos + window.right)
                                              : valid_seqlen_kv - 1;
                    for (int i = 0; i < kPageSize / 16; ++i)
                    {
                        for (int j = 0; j < 4; ++j)
                        {
                            const int64_t token = int64_t(page_start) + j * 16 + (lane_id >> 4) * 4 + i;
                            if (token < left || token > right)
                                s_reg[m][i][j] = -INFINITY;
                            else if (alibi_slopes != nullptr)
                            {
                                const auto distance = token >= query_pos ? token - query_pos : query_pos - token;
                                s_reg[m][i][j] -= alibi_slope[m] * static_cast<float>(distance);
                            }
                        }
                    }
                }
            }
            softmax_rescale_o<Mloop, ValueDim, kPageSize>(s_reg, scores_max, scores_sum, acc_o, scale_softmax_log2);

            if constexpr (NativeFp8)
            {
                intx2 p_reg[Mloop][kPageSize / 32];
                for (int m = 0; m < Mloop; ++m)
                {
                    for (int i = 0; i < kPageSize / 32; ++i)
                    {
                        for (int j = 0; j < 2; ++j)
                        {
                            const int e = 2 * i + j;
                            p_reg[m][i][j] =
                                to_f8_from_f32<E4M3>(s_reg[m][0][e], s_reg[m][1][e], s_reg[m][2][e], s_reg[m][3][e]);
                        }
                    }
                }
                if constexpr (Layout == 0)
                {
                    pv_gemm_func_with_prefetch_v_fp8<Mloop, ValueDim, kPageSize, kPageSize, kStages, E4M3>(
                        v_ptr, p_reg, acc_o, block_idx, valid_seqlen_kv, page_size);
                }
                else
                {
                    pv_gemm_func_single_buffer_token_major_fp8<Layout,
                                                               Mloop,
                                                               ValueDim,
                                                               kPageSize,
                                                               kPageSize,
                                                               kStages,
                                                               E4M3,
                                                               QueryTiles>(
                        smem_v, v_ptr, p_reg, acc_o, block_idx, valid_seqlen_kv, num_kv_heads);
                }
            }
            else
            {
                scalarx4_t p_reg[Mloop][kPageSize / 16];
                for (int m = 0; m < Mloop; ++m)
                {
                    for (int i = 0; i < kPageSize / 16; ++i)
                    {
                        for (int j = 0; j < 4; ++j)
                        {
                            p_reg[m][i][j] = from_float<Out>(s_reg[m][i][j]);
                        }
                    }
                }
                if constexpr (Layout == 0)
                {
                    pv_gemm_func_with_prefetch_v<scalarx4_t,
                                                 Out,
                                                 Cache,
                                                 Mloop,
                                                 ValueDim,
                                                 kPageSize,
                                                 kPageSize,
                                                 is_query_fp16,
                                                 kStages,
                                                 is_kv_fp8,
                                                 E4M3>(v_ptr, p_reg, acc_o, block_idx, valid_seqlen_kv, page_size);
                }
                else
                {
#if PA_ARCH_HAS_FP8_MLS_B16
                    if constexpr (is_kv_fp8 && ValueDim % 128 == 0)
                    {
                        pv_gemm_func_single_buffer_fp8_token_major<Layout,
                                                                   scalarx4_t,
                                                                   Out,
                                                                   Cache,
                                                                   Mloop,
                                                                   ValueDim,
                                                                   kPageSize,
                                                                   kPageSize,
                                                                   is_query_fp16,
                                                                   kStages,
                                                                   is_kv_fp8,
                                                                   E4M3,
                                                                   QueryTiles>(
                            smem_v, v_ptr, p_reg, acc_o, block_idx, valid_seqlen_kv, num_kv_heads);
                    }
                    else
#endif
                    {
                        pv_gemm_func_single_buffer_token_major<Layout,
                                                               scalarx4_t,
                                                               Out,
                                                               Cache,
                                                               Mloop,
                                                               ValueDim,
                                                               kPageSize,
                                                               kPageSize,
                                                               is_query_fp16,
                                                               kStages,
                                                               is_kv_fp8,
                                                               E4M3,
                                                               QueryTiles>(
                            v_ptr, p_reg, acc_o, block_idx, valid_seqlen_kv);
                    }
                }
            }
        }

        // Only the first warp of partition zero adds the sink, even with a sliding window.
        apply_attention_sink<Out, Mloop, ValueDim, QueryTiles>(
            scores_max, scores_sum, acc_o, sinks, scale_softmax, scale_softmax_log2,
            warp_id, partition_idx, mtp, num_heads, num_kv_heads, kv_head_idx, q_tile_idx, sink_per_head);

        // Reuse the LDS tile to merge the four waves and transpose vector stores.
        __syncthreads();
        float partition_max[Mloop], partition_sum[Mloop];
        epilogue_rescale_acco<Mloop, ValueDim, kWarps>(scores_max,
                                                       scores_sum,
                                                       acc_o,
                                                       partition_max,
                                                       partition_sum,
                                                       smem_max,
                                                       smem_sum,
                                                       scale_softmax_log2,
                                                       warp_id,
                                                       tile_rows);

        const bool split = valid_num_partition > 1;
        const ScratchOffsets offsets{int64_t(gridDim.z) * num_heads * balanced_seq_len_tile};
        const int output_stride = split ? balanced_seq_len_tile * ValueDim : ValueDim;
        auto *output = split ? out_tmp + offsets.partials() + partition_idx * ValueDim : out;
        const auto output_row = [&](int local_row) {
            const int row = tile_start + local_row;
            return batch_idx * num_heads + row / q_heads_per_kv * (num_heads / mtp) + kv_head_idx * q_heads_per_kv +
                   row % q_heads_per_kv;
        };

        constexpr int lds_stride = 64 + kReducePad;
        constexpr int wave_stride = 16 * lds_stride;
        const int acc_row = lane_id & 15;
        const int acc_col = lane_id >> 4;
        auto *reduce_lds = reinterpret_cast<float *>(shared_mem);
        auto *lane_lds = reduce_lds + warp_id * wave_stride + acc_row * lds_stride + acc_col;
        for (int m = 0; m < Mloop; ++m)
        {
            for (int col = 0; col < ValueDim; col += 64)
            {
                for (int group = 0; group < 4; ++group)
                {
                    for (int i = 0; i < 4; ++i)
                    {
                        lane_lds[group * 16 + 4 * i] = acc_o[m][col / 16 + group][i];
                    }
                }
                __syncthreads();
                const int store_row = m * 16 + tid / 16;
                const int store_col = (tid % 16) * 4;
                if (store_row < tile_rows)
                {
                    float4_t result{};
                    const auto *src = reduce_lds + (tid / 16) * lds_stride + store_col;
                    for (int wave = 0; wave < kWarps; ++wave)
                    {
                        result += *reinterpret_cast<const float4_t *>(src + wave * wave_stride);
                    }
                    const scalarx4_t packed{from_float<Out>(result[0]),
                                            from_float<Out>(result[1]),
                                            from_float<Out>(result[2]),
                                            from_float<Out>(result[3])};
                    auto *dst = output + output_row(store_row) * output_stride + col + store_col;
                    *reinterpret_cast<scalarx4_t *>(dst) = packed;
                }
                __syncthreads();
            }
        }

        if (split && warp_id == 0 && acc_col == 0)
        {
            auto *sums = reinterpret_cast<float *>(out_tmp);
            auto *maxima = reinterpret_cast<float *>(out_tmp + offsets.maxima());
            for (int m = 0; m < Mloop; ++m)
            {
                const int row = m * 16 + acc_row;
                if (row < tile_rows)
                {
                    const int i = output_row(row) * balanced_seq_len_tile + partition_idx;
                    sums[i] = partition_sum[m];
                    maxima[i] = partition_max[m] * scale_softmax_log2;
                }
            }
        }
    }
}

} // namespace simple
} // namespace pa

#endif // PAGED_ATTENTION_SIMPLE_KERNEL_H