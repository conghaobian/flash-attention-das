// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX938_KERNEL_H
#define PAGED_ATTENTION_GFX938_KERNEL_H

#include "../../common/core/config.h"
#include "../../common/common.h"
#include "pipeline.h"
#include "policy.h"

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
namespace pa
{
namespace arch
{
namespace gfx938
{

namespace bhsd
{

template <typename scalar_t, typename q_type, bool is_e4m3, int D, int MW, int S, int STAGE, bool FUSE = true>
__launch_bounds__(S * WARP_SIZE)
__global__ void pa_bhsd_fp8(
    scalar_t *__restrict__ out, scalar_t *__restrict__ out_tmp,
    const q_type *__restrict__ q, const uint8_t *__restrict__ k_cache, const uint8_t *__restrict__ v_cache,
    const int *__restrict__ block_tables, const int *__restrict__ seq_lens,
    int num_q_heads, int num_kv_heads, int mtp, int row_groups, int max_num_blocks_per_seq,
    int q_stride, int k_block_stride, int v_block_stride, int grid_parts, int one_wave_parts, int min_chunks,
    int *__restrict__ counters)
{
    pa_fp8_body<scalar_t, q_type, is_e4m3, D, MW, S, STAGE, PA_LAYOUT_BHSD,
                FUSE, false, false, false, false, false>(
        out, out_tmp, q, k_cache, v_cache, block_tables, seq_lens,
        num_q_heads, num_kv_heads, mtp, row_groups, max_num_blocks_per_seq,
        q_stride, k_block_stride, v_block_stride, grid_parts, one_wave_parts, min_chunks, counters);
}

template <typename scalar_t, typename q_type, bool is_e4m3, int D, int MW, int S, int STAGE, bool FUSE = true>
__launch_bounds__(S * WARP_SIZE)
__global__ void pa_bhsd_fp8_bf16red(
    scalar_t *__restrict__ out, scalar_t *__restrict__ out_tmp,
    const q_type *__restrict__ q, const uint8_t *__restrict__ k_cache, const uint8_t *__restrict__ v_cache,
    const int *__restrict__ block_tables, const int *__restrict__ seq_lens,
    int num_q_heads, int num_kv_heads, int mtp, int row_groups, int max_num_blocks_per_seq,
    int q_stride, int k_block_stride, int v_block_stride, int grid_parts, int one_wave_parts, int min_chunks,
    int *__restrict__ counters)
{
    pa_fp8_body<scalar_t, q_type, is_e4m3, D, MW, S, STAGE, PA_LAYOUT_BHSD,
                FUSE, true, true, false, false, false>(
        out, out_tmp, q, k_cache, v_cache, block_tables, seq_lens,
        num_q_heads, num_kv_heads, mtp, row_groups, max_num_blocks_per_seq,
        q_stride, k_block_stride, v_block_stride, grid_parts, one_wave_parts, min_chunks, counters);
}

template <typename scalar_t, typename q_type, bool is_e4m3, int D, int MW, int S, int STAGE, bool FUSE = true>
__launch_bounds__(S * WARP_SIZE)
__global__ void pa_bhsd_fp8_compact(
    scalar_t *__restrict__ out, scalar_t *__restrict__ out_tmp,
    const q_type *__restrict__ q, const uint8_t *__restrict__ k_cache, const uint8_t *__restrict__ v_cache,
    const int *__restrict__ block_tables, const int *__restrict__ seq_lens,
    int num_q_heads, int num_kv_heads, int mtp, int row_groups, int max_num_blocks_per_seq,
    int q_stride, int k_block_stride, int v_block_stride, int grid_parts, int one_wave_parts, int min_chunks,
    int *__restrict__ counters)
{
    pa_fp8_body<scalar_t, q_type, is_e4m3, D, MW, S, STAGE, PA_LAYOUT_BHSD,
                FUSE, false, false, true, false, false>(
        out, out_tmp, q, k_cache, v_cache, block_tables, seq_lens,
        num_q_heads, num_kv_heads, mtp, row_groups, max_num_blocks_per_seq,
        q_stride, k_block_stride, v_block_stride, grid_parts, one_wave_parts, min_chunks, counters);
}

template <int MW>
__launch_bounds__(256)
__global__ void pa_bhsd_fp8_dynamic_whole(
    uint16_t *__restrict__ out, uint16_t *__restrict__ out_tmp,
    const uint16_t *__restrict__ q, const uint8_t *__restrict__ k_cache, const uint8_t *__restrict__ v_cache,
    const int *__restrict__ block_tables, const int *__restrict__ seq_lens,
    int num_q_heads, int num_kv_heads, int mtp, int row_groups, int max_num_blocks_per_seq,
    int q_stride, int k_block_stride, int v_block_stride, int grid_parts, int one_wave_parts, int min_chunks,
    int *__restrict__ counters)
{
#if defined(__gfx938__)
    if (__builtin_amdgcn_readfirstlane(seq_lens[blockIdx.z]) >= 32768)
    {
        pa_fp8_body<uint16_t, uint16_t, true, 128, MW, 4, 2, PA_LAYOUT_BHSD,
                    false, false, false, false, true, true>(
            out, out_tmp, q, k_cache, v_cache, block_tables, seq_lens,
            num_q_heads, num_kv_heads, mtp, row_groups, max_num_blocks_per_seq,
            q_stride, k_block_stride, v_block_stride, grid_parts, one_wave_parts, min_chunks, counters);
    }
    else
    {
        pa_fp8_body<uint16_t, uint16_t, true, 128, 2, 4, 2, PA_LAYOUT_BHSD,
                    false, false, false, false, true, false>(
            out, out_tmp, q, k_cache, v_cache, block_tables, seq_lens,
            num_q_heads, num_kv_heads, mtp, row_groups, max_num_blocks_per_seq,
            q_stride, k_block_stride, v_block_stride, grid_parts, one_wave_parts, min_chunks, counters);
    }
#endif
}

} // namespace bhsd

namespace bshd
{

template <typename scalar_t,
          typename q_type,
          bool is_e4m3,
          int D,
          int MW,
          int S,
          int STAGE,
          int LAYOUT,
          bool FUSE = true,
          bool BF16RED = false>
__launch_bounds__(S * WARP_SIZE)
__global__ void pa_fp8_kernel(
    scalar_t *__restrict__ out, scalar_t *__restrict__ out_tmp,
    const q_type *__restrict__ q, const uint8_t *__restrict__ k_cache, const uint8_t *__restrict__ v_cache,
    const int *__restrict__ block_tables, const int *__restrict__ seq_lens,
    int num_q_heads, int num_kv_heads, int mtp, int row_groups, int max_num_blocks_per_seq,
    int q_stride, int k_block_stride, int v_block_stride, int grid_parts, int one_wave_parts, int min_chunks,
    int *__restrict__ counters)
{
    pa_fp8_body<scalar_t, q_type, is_e4m3, D, MW, S, STAGE, LAYOUT,
                FUSE, BF16RED, true, false, false, false>(
        out, out_tmp, q, k_cache, v_cache, block_tables, seq_lens,
        num_q_heads, num_kv_heads, mtp, row_groups, max_num_blocks_per_seq,
        q_stride, k_block_stride, v_block_stride, grid_parts, one_wave_parts, min_chunks, counters);
}

} // namespace bshd

} // namespace gfx938
} // namespace arch
} // namespace pa
#endif // !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)

#endif // PAGED_ATTENTION_GFX938_KERNEL_H
