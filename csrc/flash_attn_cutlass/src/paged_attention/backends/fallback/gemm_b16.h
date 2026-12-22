// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_SIMPLE_GEMM_B16_H
#define PAGED_ATTENTION_SIMPLE_GEMM_B16_H

#include "types.h"

namespace pa
{
namespace simple
{

// Layout 0, 16-bit MMAC

template <typename scalarx8_t,
          typename scalarx4_t,
          typename scalar_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8,
          bool is_e4m3,
          int Q_LDS_PAD = 0>
__forceinline__ __device__ void qk_gemm_func_with_prefetch_k(const cache_t *k_ptr,
                                                             const scalar_t *smem_q,
                                                             int seqlen_q_per_kv_head,
                                                             float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                             int block_idx,
                                                             int valid_seqlen_kv)
{
    int stage_id = 0;
    using k_stage_t = std::conditional_t<is_kv_fp8, uint8x8_t, scalarx8_t>;
    k_stage_t k_reg[STAGES * (NUM_KV_TOKENS_PER_LOAD / 16)];

    int k_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;

    int k_g2r_row = lane_id & 3;
    int k_g2r_col = lane_id >> 2;
    int q_s2r_row = lane_id & 15;
    int q_s2r_col = lane_id >> 4;
    {
        const cache_t *k_tile_ptr = k_ptr + k_tile * 32;
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const cache_t *src =
                k_tile_ptr + k_g2r_row * 8 + (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE;
            if constexpr (is_kv_fp8)
            {
                k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i] = *((uint8x8_t *)(src));
            }
            else
            {
                k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i] = *((scalarx8_t *)(src));
            }
        }
    }

    stage_id ^= 1;

#pragma unroll
    for (k_tile = 1; k_tile < (HEAD_SIZE / 32); k_tile++)
    {
        const cache_t *k_tile_ptr = k_ptr + k_tile * 32;

        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const cache_t *src =
                k_tile_ptr + k_g2r_row * 8 + (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE;
            if constexpr (is_kv_fp8)
            {
                k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i] = *((uint8x8_t *)(src));
            }
            else
            {
                k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i] = *((scalarx8_t *)(src));
            }
        }
        scalarx8_t q_fragment[Mloop];
        for (int m = 0; m < Mloop; m++)
        {
            int q_row = m * 16 + q_s2r_row;
            if (q_row < seqlen_q_per_kv_head)
            {
                q_fragment[m] = *reinterpret_cast<const scalarx8_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) +
                                                                      (k_tile - 1) * 32 + q_s2r_col * 8);
            }
            else
            {
                q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        inline_wait_vmcnt(NUM_KV_TOKENS_PER_LOAD / 16);

        stage_id ^= 1;

        scalarx8_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            if constexpr (is_kv_fp8)
            {
                k_fragment[i] = decode_fp8x8_to_b16x8<scalarx8_t, scalar_t, is_e4m3>(
                    k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i]);
            }
            else
            {
                k_fragment[i] = k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i];
            }
        }

        {
            for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
            {
                int *temp_ptr = reinterpret_cast<int *>(&(k_fragment[i]));
                for (int j = 0; j < 4; j++)
                {
                    int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                    int res = __builtin_amdgcn_ds_permute(index, temp_ptr[j]);
                    temp_ptr[j] = res;
                }
            }
        }

        for (int m = 0; m < Mloop; m++)
        {
            for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
            {
                const scalarx4_t *q_v4 = reinterpret_cast<const scalarx4_t *>(&(q_fragment[m]));
                const scalarx4_t *k_v4 = reinterpret_cast<const scalarx4_t *>(&(k_fragment[i]));
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[0], k_v4[0], s_reg[m][i]);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[1], k_v4[1], s_reg[m][i]);
            }
        }
    }

    int last_stage_id = stage_id ^ 1;

    scalarx8_t q_fragment[Mloop];
    for (int m = 0; m < Mloop; m++)
    {
        int q_row = m * 16 + q_s2r_row;
        if (q_row < seqlen_q_per_kv_head)
        {
            q_fragment[m] = *reinterpret_cast<const scalarx8_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) +
                                                                  ((HEAD_SIZE / 32) - 1) * 32 + q_s2r_col * 8);
        }
        else
        {
            q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
    inline_wait_vmcnt(0);

    scalarx8_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
    for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
    {
        if constexpr (is_kv_fp8)
        {
            k_fragment[i] = decode_fp8x8_to_b16x8<scalarx8_t, scalar_t, is_e4m3>(
                k_reg[last_stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i]);
        }
        else
        {
            k_fragment[i] = k_reg[last_stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i];
        }
    }

    {
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            int *temp_ptr = reinterpret_cast<int *>(&(k_fragment[i]));
            for (int j = 0; j < 4; j++)
            {
                int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                int res = __builtin_amdgcn_ds_permute(index, temp_ptr[j]);
                temp_ptr[j] = res;
            }
        }
    }

    for (int m = 0; m < Mloop; m++)
    {
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const scalarx4_t *q_v4 = reinterpret_cast<const scalarx4_t *>(&(q_fragment[m]));
            const scalarx4_t *k_v4 = reinterpret_cast<const scalarx4_t *>(&(k_fragment[i]));
            builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[0], k_v4[0], s_reg[m][i]);
            builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[1], k_v4[1], s_reg[m][i]);

            int token_idx = block_idx * BLOCK_SIZE + i + q_s2r_col * 4;
            for (int j = 0; j < 4; j++)
            {
                if ((token_idx + j * 16) >= valid_seqlen_kv)
                {
                    (s_reg[m][i])[j] = -INFINITY;
                }
            }
        }
    }

    return;
}

template <typename scalarx4_t,
          typename scalar_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8 = false,
          bool is_e4m3 = false>
__device__ __forceinline__ void pv_gemm_func_with_prefetch_v(const cache_t *v_ptr,
                                                             scalarx4_t p_reg[Mloop][BLOCK_SIZE / 16],
                                                             float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                             int block_idx,
                                                             int valid_seqlen_kv,
                                                             int value_dim_stride)
{
    int stage_id = 0;

    using v_stage_t = std::conditional_t<is_kv_fp8, uint8x4_t, scalarx4_t>;
    v_stage_t v_reg[NUM_KV_TOKENS_PER_LOAD / 16][STAGES * 2];

    int v_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;

    int v_g2r_row = lane_id & 3;
    int v_g2r_col = lane_id >> 2;
    {
        const cache_t *v_tile_ptr = v_ptr + v_tile * 32 * value_dim_stride;
        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const cache_t *cur_v_ptr =
                    v_tile_ptr + i * 16 + v_g2r_row * 4 + (j * 16 + v_g2r_col) * value_dim_stride;
                if constexpr (is_kv_fp8)
                {
                    v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const uint8x4_t *>(cur_v_ptr);
                }
                else
                {
                    v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const scalarx4_t *>(cur_v_ptr);
                }
            }
        }
    }

    stage_id ^= 1;

#pragma unroll
    for (v_tile = 1; v_tile < (HEAD_SIZE_V / 32); v_tile++)
    {
        const cache_t *v_tile_ptr = v_ptr + v_tile * 32 * value_dim_stride;

        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const cache_t *cur_v_ptr =
                    v_tile_ptr + i * 16 + v_g2r_row * 4 + (j * 16 + v_g2r_col) * value_dim_stride;
                if constexpr (is_kv_fp8)
                {
                    v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const uint8x4_t *>(cur_v_ptr);
                }
                else
                {
                    v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const scalarx4_t *>(cur_v_ptr);
                }
            }
        }

        inline_wait_vmcnt((NUM_KV_TOKENS_PER_LOAD / 16) * 2);

        stage_id ^= 1;

        for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 16); j++)
        {
            scalarx4_t v_fragment0;
            scalarx4_t v_fragment1;
            if constexpr (is_kv_fp8)
            {
                v_fragment0 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][stage_id * 2 + 0]);
                v_fragment1 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][stage_id * 2 + 1]);
            }
            else
            {
                v_fragment0 = v_reg[j][stage_id * 2 + 0];
                v_fragment1 = v_reg[j][stage_id * 2 + 1];
            }

            int token_idx = block_idx * BLOCK_SIZE + j * 16 + v_g2r_row * 4;
            for (int i = 0; i < 4; i++)
            {
                if ((token_idx + i) >= valid_seqlen_kv)
                {
                    v_fragment0[i] = 0;
                    v_fragment1[i] = 0;
                }
            }

            {
                int *temp_ptr0 = reinterpret_cast<int *>(&(v_fragment0));
                int *temp_ptr1 = reinterpret_cast<int *>(&(v_fragment1));
                for (int j = 0; j < 2; j++)
                {
                    int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                    int res0 = __builtin_amdgcn_ds_permute(index, temp_ptr0[j]);
                    int res1 = __builtin_amdgcn_ds_permute(index, temp_ptr1[j]);
                    temp_ptr0[j] = res0;
                    temp_ptr1[j] = res1;
                }
            }

#pragma unroll
            for (int m = 0; m < Mloop; m++)
            {
                scalarx4_t temp_p_reg = {(p_reg[m][0])[j], (p_reg[m][1])[j], (p_reg[m][2])[j], (p_reg[m][3])[j]};
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(temp_p_reg, v_fragment0, acc_o[m][(v_tile - 1) * 2 + 0]);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(temp_p_reg, v_fragment1, acc_o[m][(v_tile - 1) * 2 + 1]);
            }
        }
    }

    int last_stage_id = stage_id ^ 1;

    inline_wait_vmcnt(0);

    for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 16); j++)
    {
        scalarx4_t v_fragment0;
        scalarx4_t v_fragment1;
        if constexpr (is_kv_fp8)
        {
            v_fragment0 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][last_stage_id * 2 + 0]);
            v_fragment1 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][last_stage_id * 2 + 1]);
        }
        else
        {
            v_fragment0 = v_reg[j][last_stage_id * 2 + 0];
            v_fragment1 = v_reg[j][last_stage_id * 2 + 1];
        }

        int token_idx = block_idx * BLOCK_SIZE + j * 16 + v_g2r_row * 4;
        for (int i = 0; i < 4; i++)
        {
            if ((token_idx + i) >= valid_seqlen_kv)
            {
                v_fragment0[i] = 0;
                v_fragment1[i] = 0;
            }
        }

        {
            int *temp_ptr0 = reinterpret_cast<int *>(&(v_fragment0));
            int *temp_ptr1 = reinterpret_cast<int *>(&(v_fragment1));
            for (int j = 0; j < 2; j++)
            {
                int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                int res0 = __builtin_amdgcn_ds_permute(index, temp_ptr0[j]);
                int res1 = __builtin_amdgcn_ds_permute(index, temp_ptr1[j]);
                temp_ptr0[j] = res0;
                temp_ptr1[j] = res1;
            }
        }

#pragma unroll
        for (int m = 0; m < Mloop; m++)
        {
            scalarx4_t temp_p_reg = {(p_reg[m][0])[j], (p_reg[m][1])[j], (p_reg[m][2])[j], (p_reg[m][3])[j]};
            builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(
                temp_p_reg, v_fragment0, acc_o[m][((HEAD_SIZE_V / 32) - 1) * 2 + 0]);
            builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(
                temp_p_reg, v_fragment1, acc_o[m][((HEAD_SIZE_V / 32) - 1) * 2 + 1]);
        }
    }

    return;
}

// Layouts 1 and 2, 16-bit MMAC. Retain the reference LDS load for wide FP8 V.

template <int Layout,
          typename scalarx8_t,
          typename scalarx4_t,
          typename scalar_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8,
          bool is_e4m3,
          int Q_LDS_PAD = 0,
          int NUM_Q_TILES = 1>
__forceinline__ __device__ void qk_gemm_func_single_buffer_token_major(const cache_t *k_ptr,
                                                                       const scalar_t *smem_q,
                                                                       int seqlen_q_per_kv_head,
                                                                       float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                                       int block_idx,
                                                                       int valid_seqlen_kv)
{
    using k_stage_t = std::conditional_t<is_kv_fp8, uint8x8_t, scalarx8_t>;
    k_stage_t k_reg[(NUM_KV_TOKENS_PER_LOAD / 16)];
    int lane_id = threadIdx.x % WARP_SIZE;

    int k_g2r_row = lane_id & 3;
    int k_g2r_col = lane_id >> 2;
    int q_s2r_row = lane_id & 15;
    int q_s2r_col = lane_id >> 4;

#pragma unroll
    for (int k_tile = 0; k_tile < (HEAD_SIZE / 32); k_tile++)
    {
        const cache_t *k_tile_ptr = k_ptr + k_tile * 32;

        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const cache_t *src = k_tile_ptr + k_g2r_row * 8 +
                                 (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE *
                                     token_stride_multiplier<Layout, NUM_Q_TILES>();
            if constexpr (is_kv_fp8)
            {
                k_reg[i] = *((uint8x8_t *)(src));
            }
            else
            {
                k_reg[i] = *((scalarx8_t *)(src));
            }
        }
        scalarx8_t q_fragment[Mloop];
        for (int m = 0; m < Mloop; m++)
        {
            int q_row = m * 16 + q_s2r_row;
            if (q_row < seqlen_q_per_kv_head)
            {
                q_fragment[m] = *reinterpret_cast<const scalarx8_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) +
                                                                      (k_tile) * 32 + q_s2r_col * 8);
            }
            else
            {
                q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        inline_wait_vmcnt(0);

        scalarx8_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            if constexpr (is_kv_fp8)
            {
                k_fragment[i] = decode_fp8x8_to_b16x8<scalarx8_t, scalar_t, is_e4m3>(k_reg[i]);
            }
            else
            {
                k_fragment[i] = k_reg[i];
            }
        }

        {
            for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
            {
                int *temp_ptr = reinterpret_cast<int *>(&(k_fragment[i]));
                for (int j = 0; j < 4; j++)
                {
                    int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                    int res = __builtin_amdgcn_ds_permute(index, temp_ptr[j]);
                    temp_ptr[j] = res;
                }
            }
        }

        for (int m = 0; m < Mloop; m++)
        {
            for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
            {
                const scalarx4_t *q_v4 = reinterpret_cast<const scalarx4_t *>(&(q_fragment[m]));
                const scalarx4_t *k_v4 = reinterpret_cast<const scalarx4_t *>(&(k_fragment[i]));
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[0], k_v4[0], s_reg[m][i]);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[1], k_v4[1], s_reg[m][i]);
            }
        }
    }

    if ((block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv)
    {
        for (int m = 0; m < Mloop; ++m)
        {
            for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); ++i)
            {
                const int token_idx = block_idx * BLOCK_SIZE + i + q_s2r_col * 4;
                for (int j = 0; j < 4; ++j)
                {
                    if ((token_idx + j * 16) >= valid_seqlen_kv)
                    {
                        (s_reg[m][i])[j] = -INFINITY;
                    }
                }
            }
        }
    }

    return;
}

template <int Layout,
          typename scalarx4_t,
          typename scalar_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8 = false,
          bool is_e4m3 = false,
          int NUM_Q_TILES = 1>
__device__ __forceinline__ void pv_gemm_func_single_buffer_token_major(const cache_t *v_ptr,
                                                                       scalarx4_t p_reg[Mloop][BLOCK_SIZE / 16],
                                                                       float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                                       int block_idx,
                                                                       int valid_seqlen_kv)
{
    using v_stage_t = std::conditional_t<is_kv_fp8, uint8x4_t, scalarx4_t>;
    v_stage_t v_reg[NUM_KV_TOKENS_PER_LOAD / 16][2];

    int v_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;

    int v_g2r_row = lane_id & 3;
    int v_g2r_col = lane_id >> 2;

#pragma unroll
    for (v_tile = 0; v_tile < (HEAD_SIZE_V / 32); v_tile++)
    {
        const cache_t *v_tile_ptr = v_ptr + v_tile * 32;

        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const cache_t *cur_v_ptr =
                    v_tile_ptr + i * 16 * HEAD_SIZE_V * token_stride_multiplier<Layout, NUM_Q_TILES>() +
                    v_g2r_row * token_stride_multiplier<Layout, NUM_Q_TILES>() * 4 * HEAD_SIZE_V + (j * 16 + v_g2r_col);
                if constexpr (is_kv_fp8)
                {
                    (v_reg[i][j])[0] = *reinterpret_cast<const uint8_t *>(cur_v_ptr + 0);
                    (v_reg[i][j])[1] = *reinterpret_cast<const uint8_t *>(
                        cur_v_ptr + 1 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V);
                    (v_reg[i][j])[2] = *reinterpret_cast<const uint8_t *>(
                        cur_v_ptr + 2 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V);
                    (v_reg[i][j])[3] = *reinterpret_cast<const uint8_t *>(
                        cur_v_ptr + 3 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V);
                }
                else
                {
                    (v_reg[i][j])[0] = *reinterpret_cast<const scalar_t *>(cur_v_ptr + 0);
                    (v_reg[i][j])[1] = *reinterpret_cast<const scalar_t *>(
                        cur_v_ptr + 1 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V);
                    (v_reg[i][j])[2] = *reinterpret_cast<const scalar_t *>(
                        cur_v_ptr + 2 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V);
                    (v_reg[i][j])[3] = *reinterpret_cast<const scalar_t *>(
                        cur_v_ptr + 3 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V);
                }
            }
        }

        inline_wait_vmcnt(0);

        for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 16); j++)
        {
            scalarx4_t v_fragment0;
            scalarx4_t v_fragment1;
            if constexpr (is_kv_fp8)
            {
                v_fragment0 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][0]);
                v_fragment1 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][1]);
            }
            else
            {
                v_fragment0 = v_reg[j][0];
                v_fragment1 = v_reg[j][1];
            }

            int token_idx = block_idx * BLOCK_SIZE + j * 16 + v_g2r_row * 4;
            for (int i = 0; i < 4; i++)
            {
                if ((token_idx + i) >= valid_seqlen_kv)
                {
                    v_fragment0[i] = 0;
                    v_fragment1[i] = 0;
                }
            }

            {
                int *temp_ptr0 = reinterpret_cast<int *>(&(v_fragment0));
                int *temp_ptr1 = reinterpret_cast<int *>(&(v_fragment1));
                for (int j = 0; j < 2; j++)
                {
                    int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                    int res0 = __builtin_amdgcn_ds_permute(index, temp_ptr0[j]);
                    int res1 = __builtin_amdgcn_ds_permute(index, temp_ptr1[j]);
                    temp_ptr0[j] = res0;
                    temp_ptr1[j] = res1;
                }
            }

#pragma unroll
            for (int m = 0; m < Mloop; m++)
            {
                scalarx4_t temp_p_reg = {(p_reg[m][0])[j], (p_reg[m][1])[j], (p_reg[m][2])[j], (p_reg[m][3])[j]};
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(temp_p_reg, v_fragment0, acc_o[m][(v_tile) * 2 + 0]);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(temp_p_reg, v_fragment1, acc_o[m][(v_tile) * 2 + 1]);
            }
        }
    }

    return;
}

template <int Layout,
          typename scalarx4_t,
          typename scalar_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8 = false,
          bool is_e4m3 = false,
          int NUM_Q_TILES = 1>
__device__ __forceinline__ void pv_gemm_func_single_buffer_fp8_token_major(cache_t *smem_v,
                                                                           const cache_t *v_ptr,
                                                                           scalarx4_t p_reg[Mloop][BLOCK_SIZE / 16],
                                                                           float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                                           int block_idx,
                                                                           int valid_seqlen_kv,
                                                                           int num_kv_heads)
{
#pragma unroll
    for (int v_col_tile = 0; v_col_tile < (HEAD_SIZE_V / 128); v_col_tile++)
    {
        for (int v_row_tile = 0; v_row_tile < (BLOCK_SIZE / 16); v_row_tile++)
        {
            const cache_t *v_tile_ptr0 = v_ptr + v_col_tile * 128 +
                                         v_row_tile * 16 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V;
            const cache_t *v_tile_ptr1 = v_tile_ptr0 + 8 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V;

            uintx4 vdata;
            uint64_t global_addr0 = reinterpret_cast<uint64_t>(v_tile_ptr0);
            uint64_t global_addr1 = reinterpret_cast<uint64_t>(v_tile_ptr1);
            uint32_t global_stride = (Layout == 2 ? num_kv_heads : 1) * HEAD_SIZE_V;
            const int lds_base0 = reinterpret_cast<size_t>(smem_v);
            const int lds_base1 = reinterpret_cast<size_t>(smem_v) + 1024;

            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_mov_b32 m0, %3\n\t"
                         "s_nop 0\n\t"
                         "matrix_load_b8 %0, %1, %2 t lds\n\t"
                         : "=v"(vdata)
                         : "s"(global_addr0), "s"(global_stride), "s"(lds_base0)
                         : "memory");
            asm volatile("s_mov_b32 m0, %3\n\t"
                         "s_nop 0\n\t"
                         "matrix_load_b8 %0, %1, %2 t lds\n\t"
                         : "=v"(vdata)
                         : "s"(global_addr1), "s"(global_stride), "s"(lds_base1)
                         : "memory");

            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

            uint8x4_t v_reg[1][8];
            int lane_id = threadIdx.x % WARP_SIZE;

            int v_s2r_row = lane_id >> 4;
            int v_s2r_col = lane_id & 15;

#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                const int row = v_s2r_row * 4;
                const int col = i * 16 + v_s2r_col;
                (v_reg[0][i])[0] = *(smem_v + (row + 0) * 128 + col);
                (v_reg[0][i])[1] = *(smem_v + (row + 1) * 128 + col);
                (v_reg[0][i])[2] = *(smem_v + (row + 2) * 128 + col);
                (v_reg[0][i])[3] = *(smem_v + (row + 3) * 128 + col);
            }

            if ((block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv)
            {
                int token_idx = block_idx * BLOCK_SIZE + v_row_tile * 16 + v_s2r_row * 4;
                for (int i = 0; i < 4; i++)
                {
                    if ((token_idx + i) >= valid_seqlen_kv)
                    {
                        (v_reg[0][0])[i] = 0;
                        (v_reg[0][1])[i] = 0;
                        (v_reg[0][2])[i] = 0;
                        (v_reg[0][3])[i] = 0;
                        (v_reg[0][4])[i] = 0;
                        (v_reg[0][5])[i] = 0;
                        (v_reg[0][6])[i] = 0;
                        (v_reg[0][7])[i] = 0;
                    }
                }
            }

#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                scalarx4_t v_fragment;
                v_fragment = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[0][i]);
                for (int m = 0; m < Mloop; m++)
                {
                    scalarx4_t temp_p_reg = {(p_reg[m][0])[v_row_tile],
                                             (p_reg[m][1])[v_row_tile],
                                             (p_reg[m][2])[v_row_tile],
                                             (p_reg[m][3])[v_row_tile]};
                    builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(
                        temp_p_reg, v_fragment, acc_o[m][v_col_tile * 8 + i]);
                }
            }
        }
    }

    return;
}

} // namespace simple
} // namespace pa

#endif // PAGED_ATTENTION_SIMPLE_GEMM_B16_H