// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX938_LAUNCH_H
#define PAGED_ATTENTION_GFX938_LAUNCH_H

#include "../../common/core/config.h"
#include "../../common/core/params.h"
#include "../../common/direct/chunk_combine.h"
#include "../../common/direct/policy.h"
#include "../../common/funcs_declare.h"
#include "../../common/structs.h"
#include "../../common/workspace.h"
#include "combine.h"
#include "kernel.h"
#include "policy.h"

#include <cstdio>
#include <type_traits>

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
namespace pa
{
namespace arch
{
namespace gfx938
{

namespace bhsd
{

template <typename scalar_t,
          bool is_e4m3,
          int D,
          int MW,
          int S,
          int STAGE,
          bool FUSE,
          bool COMPACT,
          bool STRUCTURAL,
          int GROUP_ROWS,
          int ROW_GROUPS,
          int MIN_CHUNKS,
          int SELECTED_SMEM>
inline void launch_bhsd_main(const Paged_attention_kernel_params &p,
                             scalar_t *out_ptr,
                             scalar_t *out_tmp,
                             const scalar_t *q_ptr,
                             const uint8_t *k_ptr,
                             const uint8_t *v_ptr,
                             int num_q_heads,
                             int num_kv_heads,
                             int batch,
                             int parts,
                             int one_wave_parts,
                             int *counters,
                             cudaStream_t stream)
{
    const int smem = FUSE ? MAX_T(SELECTED_SMEM, (16 + 16 * MW * parts) * 4) : SELECTED_SMEM;
    const dim3 grid(num_kv_heads * ROW_GROUPS, parts, batch);
    if (p.print_param)
    {
        printf("PA_BHSD_FP8_938 D [%d], group_rows [%d], MW [%d], row_groups [%d], "
               "batch [%d], mtp [%d], num_kv_heads [%d], parts [%d], "
               "grid [%d] [%d] [%d], one_wave_parts [%d], min_chunks [%d], "
               "fuse [%d], compact [%d], structural [%d], smem [%d]\n",
               D, GROUP_ROWS, MW, ROW_GROUPS, batch, p.mtp, num_kv_heads, parts,
               grid.x, grid.y, grid.z, one_wave_parts, MIN_CHUNKS,
               static_cast<int>(FUSE), static_cast<int>(COMPACT),
               static_cast<int>(STRUCTURAL), smem);
    }
    if constexpr (COMPACT)
    {
        pa_bhsd_fp8_compact<scalar_t, scalar_t, is_e4m3, D, MW, S, STAGE, FUSE>
            <<<grid, dim3(S * WARP_SIZE), smem, stream>>>(
                out_ptr, out_tmp, q_ptr, k_ptr, v_ptr,
                p.block_tables, p.seq_lens, num_q_heads, num_kv_heads, p.mtp,
                ROW_GROUPS, p.max_num_blocks_per_seq, p.q_stride,
                p.k_block_stride, p.v_block_stride, parts, one_wave_parts,
                MIN_CHUNKS, counters);
    }
    else if constexpr (STRUCTURAL)
    {
        pa_bhsd_fp8_bf16red<scalar_t, scalar_t, is_e4m3, D, MW, S, STAGE, FUSE>
            <<<grid, dim3(S * WARP_SIZE), smem, stream>>>(
                out_ptr, out_tmp, q_ptr, k_ptr, v_ptr,
                p.block_tables, p.seq_lens, num_q_heads, num_kv_heads, p.mtp,
                ROW_GROUPS, p.max_num_blocks_per_seq, p.q_stride,
                p.k_block_stride, p.v_block_stride, parts, one_wave_parts,
                MIN_CHUNKS, counters);
    }
    else
    {
        pa_bhsd_fp8<scalar_t, scalar_t, is_e4m3, D, MW, S, STAGE, FUSE>
            <<<grid, dim3(S * WARP_SIZE), smem, stream>>>(
                out_ptr, out_tmp, q_ptr, k_ptr, v_ptr,
                p.block_tables, p.seq_lens, num_q_heads, num_kv_heads, p.mtp,
                ROW_GROUPS, p.max_num_blocks_per_seq, p.q_stride,
                p.k_block_stride, p.v_block_stride, parts, one_wave_parts,
                MIN_CHUNKS, counters);
    }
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
    // Covers BHSD, native E4M3 KV, BF16/FP16 output (Q in the same type as the
    // output), D == D_v in {64, 128, 192, 256}, at most 64 rows per KV head.
    constexpr bool SUPPORTED = is_e4m3 &&
        std::is_same<cache_t, uint8_t>::value &&
        sizeof(scalar_t) == 2 &&
        LAYOUT == PA_LAYOUT_BHSD &&
        HEAD_SIZE == HEAD_SIZE_V &&
        (HEAD_SIZE == 64 || HEAD_SIZE == 128 || HEAD_SIZE == 192 || HEAD_SIZE == 256) &&
        REUSE_KV_TIMES <= 64;
    if constexpr (!SUPPORTED)
    {
        return false;
    }
    else
    {
        if (!DefaultScale<HEAD_SIZE>::matches(p)) return false;
        // The native path supports neither alibi nor attention sinks.
        if (p.alibi_slopes != nullptr || p.s_aux_ptr != nullptr) return false;
        if (p.out_tmp == nullptr) return false;
        if (!direct_operands_aligned(p, sizeof(cache_t), sizeof(scalar_t))) return false;

        constexpr int S = 4;          // waves per CTA
        constexpr int STAGE = 2;      // V tiles staged in LDS per round
        constexpr int D = HEAD_SIZE;
        // Rows sharing one KV head (query head x MTP token). Groups wider than
        // 16 rows use two 16-row MMAC tiles per CTA; wider ones are split
        // across CTAs.
        constexpr int GROUP_ROWS = REUSE_KV_TIMES;
        constexpr bool WIDE = GROUP_ROWS > 16;
        constexpr int MW = WIDE ? 2 : 1;
        constexpr int ROW_GROUPS = DIVIDE_ROUND_UP(GROUP_ROWS, WIDE ? 32 : 16);
        constexpr bool IS_BF16 = std::is_same<scalar_t, uint16_t>::value;
        // Small groups are combined directly by the last CTA. Large ones keep a
        // separate parallel combine so a single CTA does not become the
        // bottleneck.
        constexpr bool FUSE_WANTED = GROUP_ROWS <= 4;
        // The smaller D is, the more the combine weighs: give each partition more
        // chunks to cut partial output and combine traffic.
        constexpr int MIN_CHUNKS = FUSE_WANTED ? (D == 128 ? 8 : 4) : 2;

        const int batch = p.batch;
        const int num_heads = p.num_heads;              // mtp included
        const int num_kv_heads = p.num_kv_heads;
        const int num_q_heads = num_heads / p.mtp;      // kernel wants this without mtp
        const int base_ctas = batch * num_kv_heads * ROW_GROUPS;
        // One wave of CTAs gives enough parallelism; more only adds partial
        // output and combine traffic.
        const int one_wave_parts = MAX_T(1, ctx.num_cus / base_ctas);

        auto *out_ptr = static_cast<scalar_t *>(p.out);
        auto *out_tmp = static_cast<scalar_t *>(p.out_tmp);
        const auto *q_ptr = static_cast<const scalar_t *>(p.q);
        const auto *k_ptr = static_cast<const uint8_t *>(p.k_cache);
        const auto *v_ptr = static_cast<const uint8_t *>(p.v_cache);
        const dim3 combine_grid(num_heads, batch);

        // ---- D = 128, 48 rows per group, BF16/E4M3: dynamic whole-page path -
        constexpr bool DYN_WHOLE = D == 128 && GROUP_ROWS == 48 && IS_BF16 && is_e4m3;
        if constexpr (DYN_WHOLE)
        {
            constexpr int DMW = 3;
            constexpr int smem = lds_bytes(S, STAGE, DMW, 128);
            const int temp_parts = 2 * one_wave_parts;
            if (!pa::direct::workspace_fits(p, ctx, temp_parts, D)) return false;
            const dim3 grid(num_kv_heads * ROW_GROUPS, one_wave_parts, batch);
            if (p.print_param)
            {
                printf("PA_BHSD_FP8_938 dynamic_whole [1], MW [%d], grid [%d] [%d] [%d], "
                       "temp_parts [%d], one_wave_parts [%d], smem [%d]\n",
                       DMW, grid.x, grid.y, grid.z, temp_parts, one_wave_parts, smem);
            }
            pa_bhsd_fp8_dynamic_whole<DMW><<<grid, dim3(256), smem, stream>>>(
                out_ptr, out_tmp, q_ptr, k_ptr, v_ptr,
                p.block_tables, p.seq_lens, num_q_heads, num_kv_heads, p.mtp, ROW_GROUPS,
                p.max_num_blocks_per_seq, p.q_stride, p.k_block_stride, p.v_block_stride,
                temp_parts, one_wave_parts, MIN_CHUNKS, nullptr);
            if (temp_parts <= 64)
            {
                pa_bhsd_fp8_combine_column_waves<scalar_t, 128, true>
                    <<<combine_grid, dim3(256), 0, stream>>>(
                        out_ptr, out_tmp, p.seq_lens, temp_parts, one_wave_parts,
                        num_heads, MIN_CHUNKS);
            }
            else
            {
                pa_bhsd_fp8_dynamic_combine<scalar_t, 128>
                    <<<combine_grid, dim3(256), 0, stream>>>(
                        out_ptr, out_tmp, p.seq_lens, temp_parts, one_wave_parts,
                        num_heads, MIN_CHUNKS);
            }
            if (ctx.used_partitions != nullptr)
                *ctx.used_partitions = temp_parts;
            return true;
        }
        else
        {
            // ---- Main path: one of compact / bf16red / plain ----------------
            // Only the measured BF16/E4M3 wide-row-group instances have a
            // compact entry.
            constexpr bool CAN_COMPACT = MW == 2 && !FUSE_WANTED &&
                (D == 128 || D == 256) && is_e4m3 && IS_BF16;
            constexpr bool COMPACT = CAN_COMPACT && D == 256 && GROUP_ROWS == 48;
            constexpr bool STRUCTURAL_TYPE = !FUSE_WANTED &&
                (D == 128 || D == 256) && is_e4m3 && IS_BF16;
            constexpr bool STRUCTURAL = STRUCTURAL_TYPE && GROUP_ROWS != 48;

            const int parts = one_wave_parts * ((COMPACT || (STRUCTURAL && MW == 2)) ? 2 : 1);
            if (!pa::direct::workspace_fits(p, ctx, parts, D)) return false;

            constexpr int HIER_MAIN = S * STAGE * 2048 +
                (D * MW > 256 ? 16 * MW * (D + 16) : 0);
            constexpr int HIER_EPILOGUE = 2 * S * 16 * MW * 4 + 64 +
                S * 16 * (128 + 4) * sizeof(scalar_t);
            constexpr int HIER_SMEM = HIER_MAIN > HIER_EPILOGUE ? HIER_MAIN : HIER_EPILOGUE;
            constexpr int SELECTED_SMEM = STRUCTURAL ? HIER_SMEM
                : (COMPACT ? lds_bytes(S, STAGE, MW, D, true) : lds_bytes(S, STAGE, MW, D));

            // The fused combine needs a block of ticket counters. The pool is
            // cached per (device, stream) and returns nullptr during graph
            // capture, where only the separate combine is possible. So even
            // though FUSE is a compile-time tier, the false instance is still
            // required.
            int *counters = nullptr;
            bool fuse = false;
            // In paged_attention_common.h the counter pool is visible only to
            // the host compilation and to the gfx936 device pass, so acquire it
            // on the host pass only: the device pass merely instantiates both
            // FUSE variants and never runs the host logic.
#if !defined(__HIP_DEVICE_COMPILE__)
            if constexpr (FUSE_WANTED)
            {
                if (base_ctas <= DIRECT_COMBINE_MAX_GROUPS)
                {
                    int device = 0;
                    if (cudaGetDevice(&device) != cudaSuccess) return false;
                    counters = reinterpret_cast<int *>(direct_combine_counters(device, stream));
                }
                fuse = counters != nullptr;
            }
#endif

            if constexpr (FUSE_WANTED)
            {
                if (fuse)
                {
                    launch_bhsd_main<scalar_t, is_e4m3, D, MW, S, STAGE, true, COMPACT, STRUCTURAL,
                                     GROUP_ROWS, ROW_GROUPS, MIN_CHUNKS, SELECTED_SMEM>(
                        p, out_ptr, out_tmp, q_ptr, k_ptr, v_ptr, num_q_heads, num_kv_heads,
                        batch, parts, one_wave_parts, counters, stream);
                }
                else
                {
                    launch_bhsd_main<scalar_t, is_e4m3, D, MW, S, STAGE, false, COMPACT, STRUCTURAL,
                                     GROUP_ROWS, ROW_GROUPS, MIN_CHUNKS, SELECTED_SMEM>(
                        p, out_ptr, out_tmp, q_ptr, k_ptr, v_ptr, num_q_heads, num_kv_heads,
                        batch, parts, one_wave_parts, counters, stream);
                }
            }
            else
            {
                launch_bhsd_main<scalar_t, is_e4m3, D, MW, S, STAGE, false, COMPACT, STRUCTURAL,
                                 GROUP_ROWS, ROW_GROUPS, MIN_CHUNKS, SELECTED_SMEM>(
                    p, out_ptr, out_tmp, q_ptr, k_ptr, v_ptr, num_q_heads, num_kv_heads,
                    batch, parts, one_wave_parts, counters, stream);
            }

            // With MW > 1 a separate combine is still needed even when fused.
            if (ctx.used_partitions != nullptr)
                *ctx.used_partitions = parts;
            if ((!fuse || MW > 1) && parts > 1)
            {
                if constexpr ((D == 128 || D == 256) && is_e4m3 && IS_BF16)
                {
                    if (parts <= 64)
                    {
                        pa_bhsd_fp8_combine_column_waves<scalar_t, D>
                            <<<combine_grid, dim3(256), 0, stream>>>(
                                out_ptr, out_tmp, p.seq_lens, parts, one_wave_parts,
                                num_heads, MIN_CHUNKS);
                        return true;
                    }
                    if (parts <= 128)
                    {
                        pa_bhsd_fp8_combine_column_waves128<scalar_t, D>
                            <<<combine_grid, dim3(256), 0, stream>>>(
                                out_ptr, out_tmp, p.seq_lens, parts, one_wave_parts,
                                num_heads, MIN_CHUNKS);
                        return true;
                    }
                }
                pa_bhsd_fp8_combine<scalar_t, D><<<combine_grid, dim3(256), 0, stream>>>(
                    out_ptr, out_tmp, p.seq_lens, parts, one_wave_parts,
                    num_heads, MIN_CHUNKS);
            }
            return true;
        }
    }
}

} // namespace bhsd

namespace bshd
{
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
    // Covers native E4M3 KV, 16-bit output, Q in the same type as the output,
    // BHSD or BSHD, and D == D_v in {64, 128, 192, 256}.
    constexpr bool SUPPORTED = is_e4m3 &&
        std::is_same<cache_t, uint8_t>::value &&
        sizeof(scalar_t) == 2 &&
        HEAD_SIZE == HEAD_SIZE_V &&
        LAYOUT == PA_LAYOUT_BSHD &&
        (HEAD_SIZE == 64 || HEAD_SIZE == 128 || HEAD_SIZE == 192 || HEAD_SIZE == 256);
    if constexpr (!SUPPORTED)
    {
        return false;
    }
    else
    {
        if (!DefaultScale<HEAD_SIZE>::matches(p)) return false;
        if (p.alibi_slopes != nullptr || p.s_aux_ptr != nullptr) return false;
        if (p.out_tmp == nullptr) return false;
        if (!direct_operands_aligned(p, sizeof(cache_t), sizeof(scalar_t))) return false;

        constexpr int S = 4;                 // waves per CTA
        constexpr int MIN_CHUNKS = 2;
        // above 16 query rows per KV head, group in 32 rows
        constexpr bool WIDE = REUSE_KV_TIMES > 16;
        constexpr int MW = WIDE ? 2 : 1;
        constexpr int ROW_GROUPS = DIVIDE_ROUND_UP(REUSE_KV_TIMES, 16 * MW);
        // accumulators and max/sum stay FP32; BF16 output may exchange in BF16
        constexpr bool BF16RED = std::is_same<scalar_t, uint16_t>::value;
        constexpr int RED_ELEM = BF16RED ? sizeof(scalar_t) : sizeof(float);
        constexpr int MAIN_BYTES = main_lds_bytes(HEAD_SIZE, MW, S);
        constexpr int RED_BYTES = 2 * S * 16 * MW * sizeof(float) + 64 +
            S * 16 * (red_cols(S, HEAD_SIZE) + 4) * RED_ELEM;
        constexpr int SMEM = MAIN_BYTES > RED_BYTES ? MAIN_BYTES : RED_BYTES;

        const int batch = p.batch;
        const int num_heads = p.num_heads;              // mtp included
        const int num_kv_heads = p.num_kv_heads;
        const int num_q_heads = num_heads / p.mtp;      // kernel wants this without mtp
        const int base_ctas = batch * num_kv_heads * ROW_GROUPS;
        // One CTA per CU. Wide row groups relax the partitioning on long
        // sequences; the device side clamps by effective length, so seq_lens
        // need not be read here.
        const int one_wave_parts = MAX_T(1, MIN_T(1024, ctx.num_cus / base_ctas));
        const int grid_parts = MIN_T(1024, one_wave_parts * (WIDE ? 2 : 1));

        if (!pa::direct::workspace_fits(p, ctx, grid_parts, HEAD_SIZE)) return false;

        auto *out_ptr = static_cast<scalar_t *>(p.out);
        auto *out_tmp = static_cast<scalar_t *>(p.out_tmp);
        const auto *q_ptr = static_cast<const scalar_t *>(p.q);
        const auto *k_ptr = static_cast<const uint8_t *>(p.k_cache);
        const auto *v_ptr = static_cast<const uint8_t *>(p.v_cache);

        const dim3 grid(num_kv_heads * ROW_GROUPS, grid_parts, batch);
        if (p.print_param)
        {
            printf("PA_FP8_938 LAYOUT [%d], D [%d], group_rows [%d], MW [%d], row_groups [%d], "
                   "grid [%d] [%d] [%d], one_wave_parts [%d], BF16RED [%d], smem [%d]\n",
                   LAYOUT, HEAD_SIZE, REUSE_KV_TIMES, MW, ROW_GROUPS,
                   grid.x, grid.y, grid.z, one_wave_parts, static_cast<int>(BF16RED), SMEM);
        }

        pa_fp8_kernel<scalar_t, scalar_t, is_e4m3, HEAD_SIZE, MW, S, LAUNCH_STAGES,
                      LAYOUT, false, BF16RED>
            <<<grid, dim3(S * WARP_SIZE), SMEM, stream>>>(
                out_ptr, out_tmp, q_ptr, k_ptr, v_ptr,
                p.block_tables, p.seq_lens,
                num_q_heads, num_kv_heads, p.mtp, ROW_GROUPS, p.max_num_blocks_per_seq,
                p.q_stride, p.k_block_stride, p.v_block_stride,
                grid_parts, one_wave_parts, MIN_CHUNKS, nullptr);

        if (ctx.used_partitions != nullptr)
            *ctx.used_partitions = grid_parts;
        if (grid_parts == 1) return true;

        const dim3 combine_grid(num_heads, batch);
        if constexpr (HEAD_SIZE == 128 || HEAD_SIZE == 256)
        {
            if (grid_parts <= 64)
            {
                pa_fp8_combine_cw<scalar_t, HEAD_SIZE><<<combine_grid, dim3(256), 0, stream>>>(
                    out_ptr, out_tmp, p.seq_lens, grid_parts, one_wave_parts, num_heads, MIN_CHUNKS);
                return true;
            }
            if (grid_parts <= 128)
            {
                pa_fp8_combine_cw128<scalar_t, HEAD_SIZE><<<combine_grid, dim3(256), 0, stream>>>(
                    out_ptr, out_tmp, p.seq_lens, grid_parts, one_wave_parts, num_heads, MIN_CHUNKS);
                return true;
            }
        }
        pa_fp8_combine<scalar_t, HEAD_SIZE><<<combine_grid, dim3(256), 0, stream>>>(
            out_ptr, out_tmp, p.seq_lens, grid_parts, one_wave_parts, num_heads, MIN_CHUNKS);
        return true;
    }
}

} // namespace bshd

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
    if constexpr (LAYOUT == PA_LAYOUT_BHSD)
    {
        return bhsd::launch_direct<scalar_t, cache_t, is_e4m3, HEAD_SIZE, HEAD_SIZE_V, REUSE_KV_TIMES, LAYOUT>(
            p, ctx, stream);
    }
    else if constexpr (LAYOUT == PA_LAYOUT_BSHD)
    {
        return bshd::launch_direct<scalar_t, cache_t, is_e4m3, HEAD_SIZE, HEAD_SIZE_V, REUSE_KV_TIMES, LAYOUT>(
            p, ctx, stream);
    }
    return false;
}

} // namespace gfx938
} // namespace arch
} // namespace pa
#endif // !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)

namespace pa
{
namespace arch
{
namespace gfx938
{

template <int HEAD_SIZE, int LAYOUT>
bool launch_entrypoint(Paged_attention_params &params, cudaStream_t stream)
{
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
    const Paged_attention_kernel_params p = to_arch_params(params);
    int used_parts = params.balanced_seq_len_tile;
    const pa::ArchLaunchContext ctx{params.num_cus, params.workspace_bytes, &used_parts};
    bool handled = false;
    REUSEKV_SWITCH(params.reuse_kv, [&] {
        if (!handled)
        {
            handled = launch_direct<uint16_t, uint8_t, true, HEAD_SIZE, HEAD_SIZE, REUSE_KV_TIMES, LAYOUT>(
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

} // namespace gfx938
} // namespace arch
} // namespace pa

#endif // PAGED_ATTENTION_GFX938_LAUNCH_H