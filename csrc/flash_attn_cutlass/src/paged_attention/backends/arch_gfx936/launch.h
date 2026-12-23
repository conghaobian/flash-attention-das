// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX936_LAUNCH_H
#define PAGED_ATTENTION_GFX936_LAUNCH_H

// Host-side admission and launch layer for all gfx936 paths:
//   bhsd::launch_direct      (Page-64 BHSD 16-bit & E5M2)
//   bshd::b16::launch_direct (Chunk-32 BSHD 16-bit)
//   bshd::e5::launch_direct  (Page-64 variable-length BSHD E5M2)
// Matching gfx92a/launch.h and gfx938/launch.h, kernel headers remain pure device code.

#include "../../common/core/config.h"
#include "../../common/core/params.h"
#include "../../common/direct/policy.h"
#include "../../common/funcs_declare.h"
#include "../../common/structs.h"
#include "../../common/workspace.h"
#include "bshd_b16.h"
#include "bshd_e5.h"
#include "kernel.h"

#include <cstdio>
#include <type_traits>

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace pa
{
namespace arch
{
namespace gfx936
{

namespace bhsd
{
// Entry for the generic launcher. The direct path keeps the original fixed
// 1/sqrt(D) scaling, does not read device Q/K/V scales and implements neither
// ALiBi nor attention sinks, so those cases stay on the generic kernel.
template <typename scalar_t, typename cache_t, bool is_e4m3,
          int HEAD_SIZE, int HEAD_SIZE_V, int REUSE_KV_TIMES, int LAYOUT>
inline bool launch_direct(const Paged_attention_kernel_params &p,
                          const pa::ArchLaunchContext &ctx,
                          cudaStream_t stream)
{
    const int num_cus = ctx.num_cus;
    constexpr bool SUPPORTED = LAYOUT == PA_LAYOUT_BHSD && sizeof(scalar_t) == 2 && !is_e4m3 &&
        HEAD_SIZE == HEAD_SIZE_V &&
        (std::is_same<cache_t, scalar_t>::value || std::is_same<cache_t, uint8_t>::value);
    if constexpr (!SUPPORTED)
    {
        return false;
    }
    else
    {
        if (p.alibi_slopes != nullptr || p.s_aux_ptr != nullptr) return false;
        if (!DefaultScale<HEAD_SIZE>::matches(p)) return false;
        if (!direct_operands_aligned(p, sizeof(cache_t), sizeof(scalar_t))) return false;

        constexpr bool SINK_ENABLE = false;
        constexpr bool ALIBI_ENABLE = false;
        constexpr bool MTP_ENABLE = true;
        constexpr int STAGES = 2;
        constexpr int BLOCK_SIZE = 64;
        constexpr int NUM_THREADS = 256;
        constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;
        constexpr int Q_LDS_PAD = 8;
        constexpr int REDUCE_LDS_PAD = 4;
        constexpr bool is_query_fp16 = std::is_same<scalar_t, _Float16>::value;

        const int batch = p.batch;
        const int num_heads = p.num_heads;
        const int num_kv_heads = p.num_kv_heads;
        const int real_reuse_times = num_heads / num_kv_heads;
        const int nums_simd = 4 * num_cus;
        const int base_blocks = batch * num_kv_heads;
        int balanced_seq_len_tile = MAX_T(1, DIVIDE_ROUND_UP(nums_simd, base_blocks));
        if constexpr (std::is_same<scalar_t, uint16_t>::value &&
                      std::is_same<cache_t, uint8_t>::value)
        {
            // Scale the split budget with the device and batch/KV-head count.
            // Power-of-two splits balance the common power-of-two page counts.
            // Q tiles also produce CTAs; include them in the total scheduling budget.
            constexpr int num_q_tiles = (REUSE_KV_TIMES > 32 ||
                (HEAD_SIZE == 256 && REUSE_KV_TIMES > 16)) ? 2 : 1;
            if constexpr (HEAD_SIZE == 64 || HEAD_SIZE == 128 || HEAD_SIZE == 256)
            {
                // FP8 direct-load path: each warp pipelines across pages, so one
                // block per CU already comes close to saturation. When the MMA work
                // per page (Mloop * head_dim) is large, two blocks per CU let MMA
                // overlap the other block's memory access and decoding. The block
                // count is a multiple of the CU count to avoid a tail, and the
                // device side then clamps the effective partitions by the pages per
                // warp.
                const int mloop = DIVIDE_ROUND_UP(DIVIDE_ROUND_UP(REUSE_KV_TIMES, num_q_tiles), 16);
                const int ctas_per_cu = MIN_T(2, MAX_T(1, mloop * HEAD_SIZE / 128));
                balanced_seq_len_tile = MAX_T(1, ctas_per_cu * num_cus / (base_blocks * num_q_tiles));
            }
            else
            {
                const int budget = MAX_T(1, DIVIDE_ROUND_UP(2 * nums_simd, base_blocks * num_q_tiles));
                balanced_seq_len_tile = 1;
                while (balanced_seq_len_tile <= budget / 2) balanced_seq_len_tile *= 2;
            }
        }

        if (!pa::direct::workspace_fits(p, ctx, balanced_seq_len_tile, HEAD_SIZE_V))
            return false;

        // The direct-load path merges partitions inside the same launch by
        // appending combine blocks to the grid's partition dimension, which removes
        // the combine kernel. It falls back to that kernel once the group count
        // exceeds the counter capacity.
        constexpr bool direct_path = std::is_same<cache_t, uint8_t>::value &&
            DirectFp8Config<HEAD_SIZE, HEAD_SIZE_V, 1>::enabled;
        // Split the Q work when its output accumulator alone would occupy 128 VGPRs.
        constexpr bool prefer_split_q = std::is_same<scalar_t, uint16_t>::value && direct_path &&
            DIVIDE_ROUND_UP(REUSE_KV_TIMES, 16) * HEAD_SIZE_V >= 512;
        const bool single_q_tile = REUSE_KV_TIMES <= 32 && !(prefer_split_q && real_reuse_times % 2 == 0);
        const int launch_q_tiles = single_q_tile ? 1 : 2;
        if (!single_q_tile && real_reuse_times % 2 != 0) return false;

        auto *out_ptr = static_cast<scalar_t *>(p.out);
        auto *out_tmp = static_cast<scalar_t *>(p.out_tmp);
        auto *query_ptr = const_cast<scalar_t *>(static_cast<const scalar_t *>(p.q));
        auto *k_ptr = const_cast<cache_t *>(static_cast<const cache_t *>(p.k_cache));
        auto *v_ptr = const_cast<cache_t *>(static_cast<const cache_t *>(p.v_cache));
        auto *block_tables = const_cast<int *>(p.block_tables);
        auto *seq_lens = const_cast<int *>(p.seq_lens);

        unsigned int *combine_counters = nullptr;
        if (direct_path && balanced_seq_len_tile > 1 &&
            batch * num_kv_heads * launch_q_tiles <= DIRECT_COMBINE_MAX_GROUPS)
        {
            int device = 0;
            if (cudaGetDevice(&device) != cudaSuccess) return false;
            combine_counters = direct_combine_counters(device, stream);
        }
        const int combine_ctas = combine_counters != nullptr
            ? DIVIDE_ROUND_UP(real_reuse_times, launch_q_tiles) : 0;

        if constexpr (REUSE_KV_TIMES <= 32)
        {
            if (single_q_tile)
            {
                const int smem_q_size = REUSE_KV_TIMES * (HEAD_SIZE + Q_LDS_PAD) * sizeof(scalar_t);
                // Four 16x16 acc results per iteration; smem_reduce has the shape
                // [NUM_WARPS, 16 * 16 * 4].
                const int smem_reduce_size = NUM_WARPS * 16 * (16 * 4 + REDUCE_LDS_PAD) * sizeof(float);
                const int smem_v_size = direct_path ? 0 : NUM_WARPS * 2 * 8 * 128 * sizeof(uint8_t);
                // The two smem areas are reused, so take the larger of them.
                int smem_size = MAX_T(smem_q_size + smem_v_size, smem_reduce_size);
                if constexpr (direct_path)
                {
                    smem_size = DirectEpilogueShape<DIVIDE_ROUND_UP(REUSE_KV_TIMES, 16), HEAD_SIZE_V,
                                                    NUM_WARPS>::smem_bytes(smem_q_size, REUSE_KV_TIMES);
                }
                const dim3 grid_size(num_kv_heads, balanced_seq_len_tile + combine_ctas, batch);
                if (p.print_param)
                {
                    printf("PA_BHSD_936 is_query_fp16 [%d], HEAD_SIZE [%d], REUSE_KV_TIMES [%d], batch [%d], "
                           "mtp [%d], num_kv_heads [%d], max_num_blocks_per_seq [%d], "
                           "balanced_seq_len_tile [%d], grid_size [%d] [%d] [%d]\n",
                           is_query_fp16, HEAD_SIZE, REUSE_KV_TIMES, batch, p.mtp, num_kv_heads,
                           p.max_num_blocks_per_seq, balanced_seq_len_tile,
                           grid_size.x, grid_size.y, grid_size.z);
                }
                // Single tile is the Q-tile kernel with NUM_Q_TILES == 1: Q_TILE is
                // every Q row of that kv head.
                paged_attention_kernel_qtile_bhsd_opt<scalar_t, cache_t, is_e4m3, HEAD_SIZE, HEAD_SIZE_V,
                        BLOCK_SIZE, NUM_THREADS, REUSE_KV_TIMES, STAGES, Q_LDS_PAD, REDUCE_LDS_PAD,
                        SINK_ENABLE, ALIBI_ENABLE, MTP_ENABLE, 1, REUSE_KV_TIMES>
                    <<<grid_size, dim3(NUM_THREADS), smem_size, stream>>>(
                        out_ptr, out_tmp, query_ptr, k_ptr, v_ptr, num_heads, num_kv_heads,
                        block_tables, seq_lens, p.max_num_blocks_per_seq, p.alibi_slopes,
                        p.q_stride, p.k_block_stride, p.v_block_stride, balanced_seq_len_tile,
                        static_cast<const scalar_t *>(p.s_aux_ptr), p.mtp, combine_counters);
                if (balanced_seq_len_tile > 1 && combine_counters == nullptr)
                {
                    constexpr int combine_ctas_per_cu =
                        DirectFp8Config<HEAD_SIZE, HEAD_SIZE_V, DIVIDE_ROUND_UP(REUSE_KV_TIMES, 16)>::CTAS_PER_CU;
                    constexpr bool combine_long_single_stream = combine_ctas_per_cu == 2 &&
                        DIVIDE_ROUND_UP(REUSE_KV_TIMES, 16) * HEAD_SIZE <= 256;
                    launch_paged_attention_combine<scalar_t, HEAD_SIZE_V, BLOCK_SIZE, direct_path,
                            combine_ctas_per_cu, combine_long_single_stream, false, false>(
                        out_ptr, out_tmp, seq_lens, balanced_seq_len_tile, num_heads, batch, stream);
                }
                if (ctx.used_partitions != nullptr)
                    *ctx.used_partitions = balanced_seq_len_tile;
                return true;
            }
        }
        if constexpr (REUSE_KV_TIMES > 32 || prefer_split_q)
        {
            // REUSE_KV_TIMES handled by each block along the Q dimension
            constexpr int NUM_Q_TILES = 2;
            constexpr int Q_TILE = DIVIDE_ROUND_UP(REUSE_KV_TIMES, NUM_Q_TILES);
            const int smem_q_size = Q_TILE * (HEAD_SIZE + Q_LDS_PAD) * sizeof(scalar_t);
            const int smem_reduce_size = NUM_WARPS * 16 * (16 * 4 + REDUCE_LDS_PAD) * sizeof(float);
            const int smem_v_size = direct_path ? 0 : NUM_WARPS * 2 * 8 * 128 * sizeof(uint8_t);
            int tile_smem_size = MAX_T(smem_q_size + smem_v_size, smem_reduce_size);
            if constexpr (direct_path)
            {
                tile_smem_size = DirectEpilogueShape<DIVIDE_ROUND_UP(Q_TILE, 16), HEAD_SIZE_V,
                                                     NUM_WARPS>::smem_bytes(smem_q_size, Q_TILE);
            }
            const dim3 grid_qtiles(num_kv_heads * NUM_Q_TILES, balanced_seq_len_tile + combine_ctas, batch);
            if (p.print_param)
            {
                printf("PA_BHSD_936 is_query_fp16 [%d], HEAD_SIZE [%d], REUSE_KV_TIMES [%d], batch [%d], "
                       "mtp [%d], num_kv_heads [%d], max_num_blocks_per_seq [%d], "
                       "balanced_seq_len_tile [%d], grid_size [%d] [%d] [%d]\n",
                       is_query_fp16, HEAD_SIZE, REUSE_KV_TIMES, batch, p.mtp, num_kv_heads,
                       p.max_num_blocks_per_seq, balanced_seq_len_tile,
                       grid_qtiles.x, grid_qtiles.y, grid_qtiles.z);
            }
            paged_attention_kernel_qtile_bhsd_opt<scalar_t, cache_t, is_e4m3, HEAD_SIZE, HEAD_SIZE_V,
                    BLOCK_SIZE, NUM_THREADS, Q_TILE, STAGES, Q_LDS_PAD, REDUCE_LDS_PAD,
                    SINK_ENABLE, ALIBI_ENABLE, MTP_ENABLE, NUM_Q_TILES, Q_TILE>
                <<<grid_qtiles, dim3(NUM_THREADS), tile_smem_size, stream>>>(
                    out_ptr, out_tmp, query_ptr, k_ptr, v_ptr, num_heads, num_kv_heads,
                    block_tables, seq_lens, p.max_num_blocks_per_seq, p.alibi_slopes,
                    p.q_stride, p.k_block_stride, p.v_block_stride, balanced_seq_len_tile,
                    static_cast<const scalar_t *>(p.s_aux_ptr), p.mtp, combine_counters);
            if (balanced_seq_len_tile > 1 && combine_counters == nullptr)
            {
                constexpr int combine_ctas_per_cu =
                    DirectFp8Config<HEAD_SIZE, HEAD_SIZE_V, DIVIDE_ROUND_UP(Q_TILE, 16)>::CTAS_PER_CU;
                launch_paged_attention_combine<scalar_t, HEAD_SIZE_V, BLOCK_SIZE, direct_path,
                        combine_ctas_per_cu, false, false, false>(
                    out_ptr, out_tmp, seq_lens, balanced_seq_len_tile, num_heads, batch, stream);
            }
            if (ctx.used_partitions != nullptr)
                *ctx.used_partitions = balanced_seq_len_tile;
            return true;
        }
        return false;
    }
}

} // namespace bhsd

namespace bshd
{
namespace b16
{
// Entry for the generic launcher. The kernel scales QK by a fixed 1/sqrt(D)
// and implements neither ALiBi nor attention sinks, so those stay generic.
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int HEAD_SIZE_V, int LAYOUT>
inline bool launch_direct(const Paged_attention_kernel_params &p,
                          const pa::ArchLaunchContext &ctx,
                          cudaStream_t stream)
{
    const int num_cus = ctx.num_cus;
    constexpr bool SUPPORTED = LAYOUT == PA_LAYOUT_BSHD && sizeof(scalar_t) == 2 &&
        std::is_same<cache_t, scalar_t>::value && HEAD_SIZE == HEAD_SIZE_V &&
        (HEAD_SIZE == 64 || HEAD_SIZE == 128 || HEAD_SIZE == 192 || HEAD_SIZE == 256);
    if constexpr (!SUPPORTED)
    {
        return false;
    }
    else
    {
        if (p.alibi_slopes != nullptr || p.s_aux_ptr != nullptr) return false;
        if (!DefaultScale<HEAD_SIZE>::matches(p)) return false;
        if (!direct_operands_aligned(p, sizeof(cache_t), sizeof(scalar_t))) return false;

        constexpr int D = HEAD_SIZE;
        const int batch = p.batch;
        const int num_heads = p.num_heads;
        const int num_kv_heads = p.num_kv_heads;
        const int num_q_heads = num_heads / p.mtp;
        // Above 16 query rows per KV head, group in 32 rows (MW = 2); otherwise
        // group in 16.
        const int group_rows = num_heads / num_kv_heads;
        const bool wide = group_rows > 16;
        const int row_groups = DIVIDE_ROUND_UP(group_rows, wide ? 32 : 16);
        const int base_ctas = batch * num_kv_heads * row_groups;
        constexpr int S = 4;
        const int one_wave_parts = MAX_T(1, MIN_T(1024, num_cus / MAX_T(1, base_ctas)));
        const int min_chunks = 2;
        // gfx936: up to 3x with one row group per KV head and up to 2x with two,
        // as measured on gfx936.
        const int grid_parts = MIN_T(1024, one_wave_parts * (row_groups == 1 ? 3 : 2));
        if (!pa::direct::workspace_fits(p, ctx, grid_parts, HEAD_SIZE_V))
            return false;
        auto *out_ptr = static_cast<scalar_t *>(p.out);
        auto *out_tmp = static_cast<scalar_t *>(p.out_tmp);
        const auto *query = static_cast<const scalar_t *>(p.q);
        const auto *k_cache = static_cast<const scalar_t *>(p.k_cache);
        const auto *v_cache = static_cast<const scalar_t *>(p.v_cache);
        auto *block_tables = const_cast<int *>(p.block_tables);
        auto *seq_lens = const_cast<int *>(p.seq_lens);

        BOOL_SWITCH(wide, WIDE, [&] {
            constexpr int MW = LaunchShape<HEAD_SIZE, WIDE>::MW;
            constexpr bool BF16RED = 1 && std::is_same<scalar_t, uint16_t>::value;
            constexpr int RED_BYTES = BF16RED ? sizeof(scalar_t) : sizeof(float);
            constexpr int CH = LaunchShape<HEAD_SIZE, WIDE>::CH;
            constexpr int main_bytes = main_lds_bytes(HEAD_SIZE, MW, CH, S);
            constexpr int red_bytes = 2 * S * 16 * MW * sizeof(float) + 64 +
                S * 16 * (red_cols(S, HEAD_SIZE) + 4) * RED_BYTES;
            constexpr int smem = main_bytes > red_bytes ? main_bytes : red_bytes;
            const dim3 grid(num_kv_heads * row_groups, grid_parts, batch);
            if (p.print_param) printf("BSHD_B16 implementation=gfx936 D [%d], fp16 [%d], group_rows [%d], "
                "MW [%d], row_groups [%d], grid [%d] [%d] [%d], one_wave_parts [%d], min_chunks [%d], "
                "BF16RED [%d], smem [%d]\n",
                HEAD_SIZE, (int)std::is_same<scalar_t, _Float16>::value, group_rows, MW, row_groups,
                grid.x, grid.y, grid.z, one_wave_parts, min_chunks, (int)BF16RED, smem);
            pa_bshd_b16<scalar_t, HEAD_SIZE, MW, S, BF16RED>
                <<<grid, dim3(S * WARP_SIZE), smem, stream>>>(
                    out_ptr, out_tmp, query, k_cache, v_cache, block_tables, seq_lens,
                    num_q_heads, num_kv_heads, p.mtp, row_groups, p.max_num_blocks_per_seq,
                    p.q_stride, p.k_block_stride, p.v_block_stride, grid_parts, one_wave_parts, min_chunks);
            if (grid_parts == 1) return;
            const dim3 combine_grid(num_heads, batch);
            if constexpr (HEAD_SIZE == 128 || HEAD_SIZE == 256) {
                if (grid_parts <= 64) {
                    pa_bshd_b16_combine_column_waves<scalar_t, HEAD_SIZE, false>
                        <<<combine_grid, dim3(256), 0, stream>>>(out_ptr, out_tmp, seq_lens,
                            grid_parts, one_wave_parts, num_heads, min_chunks);
                    return;
                }
                if (grid_parts <= 128) {
                    pa_bshd_b16_combine_column_waves<scalar_t, HEAD_SIZE, true>
                        <<<combine_grid, dim3(256), 0, stream>>>(out_ptr, out_tmp, seq_lens,
                            grid_parts, one_wave_parts, num_heads, min_chunks);
                    return;
                }
            }
            pa_bshd_b16_combine<scalar_t, HEAD_SIZE>
                <<<combine_grid, dim3(256), 0, stream>>>(out_ptr, out_tmp, seq_lens,
                    grid_parts, one_wave_parts, num_heads, min_chunks);
        });
        if (ctx.used_partitions != nullptr)
            *ctx.used_partitions = grid_parts;
        return true;
    }
}

} // namespace b16

namespace e5
{
// ---------------------------------------------------------------------------
// Host side: the Q tiles, the partition budget and the way partitions are merged
// match the BHSD 936 direct path, and an FP16 Q uses the same budget.
// Returning false means the input does not meet the preconditions of the direct
// path, and the caller falls back to the original implementation.
// ---------------------------------------------------------------------------
template <typename scalar_t, int HEAD_SIZE, int Q_TILE, int NUM_Q_TILES>
static void launch_tiles(scalar_t *out, scalar_t *out_tmp, const scalar_t *query, const uint8_t *k_cache, const uint8_t *v_cache,
                          int batch, int num_heads, int num_kv_heads, const int *block_tables, const int *seq_lens,
                          int max_num_blocks_per_seq, int q_stride, int k_block_stride, int v_block_stride,
                          int k_token_stride, int v_token_stride, int k_head_stride, int v_head_stride,
                          int balanced_seq_len_tile, int total_tile, int own_tile, int overflow_rows, int mtp, unsigned int *combine_counters, int combine_ctas,
                          bool print_param, cudaStream_t stream)
{
    constexpr int NUM_WARPS = 4;
    constexpr int Q_LDS_PAD = 8;
    constexpr int Mloop = DIVIDE_ROUND_UP(Q_TILE, 16);
    constexpr int CTAS = DirectFp8Config<HEAD_SIZE, HEAD_SIZE, Mloop>::CTAS_PER_CU;
    constexpr bool LSS = NUM_Q_TILES == 1 && CTAS == 2 && Mloop * HEAD_SIZE <= 256;
    using Shape = CombineDirectShape<scalar_t, HEAD_SIZE>;
    const int smem_q_size = Q_TILE * (HEAD_SIZE + Q_LDS_PAD) * sizeof(scalar_t);
    int smem_size = DirectEpilogueShape<Mloop, HEAD_SIZE, NUM_WARPS>::smem_bytes(smem_q_size, Q_TILE);
    // Combine blocks of this same launch: reduction area + scalars + weights +
    // flags.
    if (combine_counters != nullptr) smem_size = MAX_T(smem_size, (Shape::RED_FLOATS + 9 + balanced_seq_len_tile) * static_cast<int>(sizeof(float)));
    // One-dimensional grid: own partitions, the overflow area, then the combine
    // blocks; see the main kernel.
    const dim3 grid(num_kv_heads * NUM_Q_TILES * (batch * own_tile + overflow_rows + batch * combine_ctas));
    if (print_param) {
        printf("BSHD implementation=gfx936 direct E5M2, fp16 [%d], HEAD_SIZE [%d], Q_TILE [%d], NUM_Q_TILES [%d], CTAS_PER_CU [%d], "
               "LONG_SINGLE_STREAM [%d], batch [%d], num_heads [%d], num_kv_heads [%d], balanced_seq_len_tile [%d], total_tile [%d], own_tile [%d], overflow_rows [%d], "
               "fused_combine [%d], grid [%d] [%d] [%d], smem [%d]\n",
               (int)std::is_same<scalar_t, _Float16>::value, HEAD_SIZE, Q_TILE, NUM_Q_TILES, CTAS, (int)LSS, batch, num_heads,
               num_kv_heads, balanced_seq_len_tile, total_tile, own_tile, overflow_rows, (int)(combine_counters != nullptr), grid.x, grid.y, grid.z, smem_size);
    }
    pa_bshd_e5m2_direct<scalar_t, HEAD_SIZE, Q_TILE, NUM_Q_TILES, LSS><<<grid, dim3(256), smem_size, stream>>>(
        out, out_tmp, query, k_cache, v_cache, num_heads, num_kv_heads, block_tables, seq_lens, max_num_blocks_per_seq,
        q_stride, k_block_stride, v_block_stride, k_token_stride, v_token_stride, k_head_stride, v_head_stride,
        balanced_seq_len_tile, total_tile, own_tile, overflow_rows, batch, combine_ctas, mtp, combine_counters);
    if (balanced_seq_len_tile > 1 && combine_counters == nullptr) {
        const int combine_smem = (Shape::RED_FLOATS + 8 + balanced_seq_len_tile) * sizeof(float);
        paged_attention_combine_direct<scalar_t, HEAD_SIZE, 64, CTAS, LSS, false, false>
            <<<dim3(num_heads, batch), dim3(256), combine_smem, stream>>>(out, out_tmp, seq_lens, balanced_seq_len_tile, total_tile, num_heads);
    }
}

// Entry for the generic launcher. The kernel scales QK by a fixed 1/sqrt(D),
// reads no device Q/K/V scale and implements neither ALiBi nor sinks.
template <typename scalar_t, typename cache_t, bool is_e4m3,
          int HEAD_SIZE, int HEAD_SIZE_V, int REUSE_KV_TIMES, int LAYOUT>
inline bool launch_direct(const Paged_attention_kernel_params &p,
                          const pa::ArchLaunchContext &ctx,
                          cudaStream_t stream)
{
    const int num_cus = ctx.num_cus;
    constexpr bool SUPPORTED = LAYOUT == PA_LAYOUT_BSHD && sizeof(scalar_t) == 2 &&
        std::is_same<cache_t, uint8_t>::value && !is_e4m3 && HEAD_SIZE == HEAD_SIZE_V &&
        (HEAD_SIZE == 64 || HEAD_SIZE == 128 || HEAD_SIZE == 192 || HEAD_SIZE == 256);
    if constexpr (!SUPPORTED)
    {
        return false;
    }
    else
    {
        if (p.alibi_slopes != nullptr || p.s_aux_ptr != nullptr) return false;
        if (!DefaultScale<HEAD_SIZE>::matches(p)) return false;
        if (!direct_operands_aligned(p, sizeof(cache_t), sizeof(scalar_t))) return false;

        constexpr int D = HEAD_SIZE;
        const int batch = p.batch;
        const int num_heads = p.num_heads;
        const int num_kv_heads = p.num_kv_heads;
        const int rows = num_heads / num_kv_heads;
        const bool bf16 = std::is_same<scalar_t, uint16_t>::value;
        // The Q tile count matches BHSD 936: two tiles above 32 rows per group, and
        // two as well when a BF16 Q's acc_o takes more than 128 VGPRs
        // (Mloop * D >= 512 per group) and the row count is even.
        constexpr int bucket_mloop = DIVIDE_ROUND_UP(REUSE_KV_TIMES, 16);
        const int num_q_tiles = (REUSE_KV_TIMES > 32 ||
            (bf16 && bucket_mloop * D >= 512 && rows % 2 == 0)) ? 2 : 1;
        const int base_blocks = batch * num_kv_heads;
        const int mloop = DIVIDE_ROUND_UP(DIVIDE_ROUND_UP(REUSE_KV_TIMES, num_q_tiles), 16);
        const int ctas_per_cu = MIN_T(2, MAX_T(1, mloop * D / 128));
        // The per-group partition budget shared by the whole batch, which the
        // device side hands out in proportion to each sequence's page count, and the
        // budget each batch owns.
        const int total_tile = MAX_T(1, ctas_per_cu * num_cus / (num_kv_heads * num_q_tiles));
        const int own_tile = MAX_T(1, ctas_per_cu * num_cus / (base_blocks * num_q_tiles));
        // The partial output and max/sum have to fit the caller's workspace.
        auto fits = [&](int tile) {
            return pa::direct::workspace_fits(p, ctx, tile, HEAD_SIZE_V);
        };
        // Cap on the partitions per sequence, which is the stride of the partial
        // output: total_tile when batch > 1, stepped back towards own_tile while it
        // does not fit the workspace.
        int balanced_seq_len_tile = batch > 1 ? MAX_T(own_tile, total_tile) : own_tile;
        while (balanced_seq_len_tile > own_tile && !fits(balanced_seq_len_tile))
            balanced_seq_len_tile = MAX_T(own_tile, balanced_seq_len_tile / 2);
        if (!fits(balanced_seq_len_tile)) return false;
        // Rows of the overflow area, the upper bound on the total overflow
        // partitions; a sequence holds at most max_num_blocks_per_seq pages.
        const int max_seq_pages = p.max_num_blocks_per_seq;
        const int overflow_rows = batch > 1 ?
            static_cast<int>(MIN_T(static_cast<int64_t>(total_tile - own_tile),
                                   static_cast<int64_t>(batch) * MAX_T(0, MIN_T(balanced_seq_len_tile, max_seq_pages) - own_tile))) : 0;
        unsigned int *combine_counters = nullptr;
        if (balanced_seq_len_tile > 1 && base_blocks * num_q_tiles <= DIRECT_COMBINE_MAX_GROUPS) {
            int device = 0;
            if (cudaGetDevice(&device) != cudaSuccess) return false;
            combine_counters = direct_combine_counters(device, stream);
        }
        const int combine_ctas = combine_counters != nullptr ? DIVIDE_ROUND_UP(rows, num_q_tiles) : 0;
        // BSHD pages are [block, token, head, dim]; the generic launcher passes
        // the block stride and the rest follows from the head counts.
        const int k_token_stride = num_kv_heads * HEAD_SIZE;
        const int v_token_stride = num_kv_heads * HEAD_SIZE_V;
        const int k_head_stride = HEAD_SIZE;
        const int v_head_stride = HEAD_SIZE_V;

        auto go = [&](auto tiles) {
            constexpr int NUM_Q_TILES = decltype(tiles)::value;
            constexpr int Q_TILE = DIVIDE_ROUND_UP(REUSE_KV_TIMES, NUM_Q_TILES);
            launch_tiles<scalar_t, HEAD_SIZE, Q_TILE, NUM_Q_TILES>(
                static_cast<scalar_t *>(p.out), static_cast<scalar_t *>(p.out_tmp),
                static_cast<const scalar_t *>(p.q),
                static_cast<const uint8_t *>(p.k_cache), static_cast<const uint8_t *>(p.v_cache),
                batch, num_heads, num_kv_heads, const_cast<int *>(p.block_tables),
                const_cast<int *>(p.seq_lens), p.max_num_blocks_per_seq, p.q_stride,
                p.k_block_stride, p.v_block_stride, k_token_stride, v_token_stride,
                k_head_stride, v_head_stride, balanced_seq_len_tile, total_tile, own_tile,
                overflow_rows, p.mtp, combine_counters, combine_ctas, p.print_param, stream);
        };
        // The single tile for up to 32 rows per group and the two tiles above that
        // are instantiated separately; at 24 and 32 rows per group both are needed.
        if constexpr (REUSE_KV_TIMES > 32) {
            go(std::integral_constant<int, 2>{});
        } else if constexpr (REUSE_KV_TIMES > 16) {
            if (num_q_tiles == 2) go(std::integral_constant<int, 2>{});
            else go(std::integral_constant<int, 1>{});
        } else {
            go(std::integral_constant<int, 1>{});
        }
        if (ctx.used_partitions != nullptr)
            *ctx.used_partitions = balanced_seq_len_tile;
        return true;
    }
}

} // namespace e5
} // namespace bshd

template <typename scalar_t, typename cache_t, int HEAD_SIZE, int HEAD_SIZE_V, int LAYOUT>
inline bool try_launch_bshd_b16(const Paged_attention_kernel_params &p,
                                const pa::ArchLaunchContext &ctx,
                                cudaStream_t stream)
{
    return bshd::b16::launch_direct<scalar_t, cache_t, HEAD_SIZE, HEAD_SIZE_V, LAYOUT>(p, ctx, stream);
}

template <typename scalar_t,
          typename cache_t,
          bool is_e4m3,
          int HEAD_SIZE,
          int HEAD_SIZE_V,
          int REUSE_KV_TIMES,
          int LAYOUT>
inline bool launch_direct(const Paged_attention_kernel_params &p,
                          const pa::ArchLaunchContext &ctx,
                          cudaStream_t stream)
{
    if (bhsd::launch_direct<scalar_t, cache_t, is_e4m3, HEAD_SIZE, HEAD_SIZE_V, REUSE_KV_TIMES, LAYOUT>(p, ctx, stream))
    {
        return true;
    }
    return bshd::e5::launch_direct<scalar_t, cache_t, is_e4m3, HEAD_SIZE, HEAD_SIZE_V, REUSE_KV_TIMES, LAYOUT>(
        p, ctx, stream);
}

} // namespace gfx936
} // namespace arch
} // namespace pa
#endif // !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)

namespace pa
{
namespace arch
{
namespace gfx936
{

template <typename scalar_t, typename cache_t, int HEAD_SIZE, int LAYOUT>
bool launch_entrypoint(Paged_attention_params &params, cudaStream_t stream)
{
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
    const Paged_attention_kernel_params p = to_arch_params(params);
    int used_parts = params.balanced_seq_len_tile;
    const pa::ArchLaunchContext ctx{params.num_cus, params.workspace_bytes, &used_parts};
    // BSHD B16 does not depend on REUSE_KV_TIMES: try it once outside REUSEKV_SWITCH.
    if (try_launch_bshd_b16<scalar_t, cache_t, HEAD_SIZE, HEAD_SIZE, LAYOUT>(p, ctx, stream))
    {
        params.balanced_seq_len_tile = used_parts;
        return true;
    }

    bool handled = false;
    REUSEKV_SWITCH(params.reuse_kv, [&] {
        if (!handled)
        {
            handled = launch_direct<scalar_t, cache_t, false, HEAD_SIZE, HEAD_SIZE, REUSE_KV_TIMES, LAYOUT>(
                p, ctx, stream);
        }
    });
    if (handled)
        params.balanced_seq_len_tile = used_parts;
    return handled;
#else
    (void)params;
    (void)stream;
    return false;
#endif
}

} // namespace gfx936
} // namespace arch
} // namespace pa

#endif // PAGED_ATTENTION_GFX936_LAUNCH_H
