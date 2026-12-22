// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_SIMPLE_GEMM_FP8_H
#define PAGED_ATTENTION_SIMPLE_GEMM_FP8_H

#include "types.h"

namespace pa
{
namespace simple
{

// Layout 0, native FP8 MMAC

template <int Mloop, int HEAD_SIZE_V, int BLOCK_SIZE, int NUM_KV_TOKENS_PER_LOAD, int STAGES, bool is_e4m3 = false>
__device__ __forceinline__ void pv_gemm_func_with_prefetch_v_fp8(const uint8_t *v_ptr,
                                                                 intx2 p_reg[Mloop][BLOCK_SIZE / 32],
                                                                 float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                                 int block_idx,
                                                                 int valid_seqlen_kv,
                                                                 int value_dim_stride)
{
    int stage_id = 0;

    uint8x4_t v_reg[NUM_KV_TOKENS_PER_LOAD / 16][STAGES * 2];

    int v_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;

    int v_g2r_row = lane_id & 3;
    int v_g2r_col = lane_id >> 2;
    {
        const uint8_t *v_tile_ptr = v_ptr + v_tile * 32 * value_dim_stride;
        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const uint8_t *cur_v_ptr =
                    v_tile_ptr + i * 16 + v_g2r_row * 4 + (j * 16 + v_g2r_col) * value_dim_stride;
                v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const uint8x4_t *>(cur_v_ptr);
            }
        }
    }

    stage_id ^= 1;

#pragma unroll
    for (v_tile = 1; v_tile < (HEAD_SIZE_V / 32); v_tile++)
    {
        const uint8_t *v_tile_ptr = v_ptr + v_tile * 32 * value_dim_stride;

        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const uint8_t *cur_v_ptr =
                    v_tile_ptr + i * 16 + v_g2r_row * 4 + (j * 16 + v_g2r_col) * value_dim_stride;
                v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const uint8x4_t *>(cur_v_ptr);
            }
        }

        inline_wait_vmcnt((NUM_KV_TOKENS_PER_LOAD / 16) * 2);

        stage_id ^= 1;

        for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 32); j++)
        {
            uint8x8_t v_fragment0;
            uint8x8_t v_fragment1;

            int *tmp_v0_ptr = reinterpret_cast<int *>(&(v_fragment0));
            int *tmp_v1_ptr = reinterpret_cast<int *>(&(v_fragment1));

            tmp_v0_ptr[0] = __builtin_bit_cast(int, v_reg[2 * j + 0][stage_id * 2 + 0]);
            tmp_v0_ptr[1] = __builtin_bit_cast(int, v_reg[2 * j + 1][stage_id * 2 + 0]);
            tmp_v1_ptr[0] = __builtin_bit_cast(int, v_reg[2 * j + 0][stage_id * 2 + 1]);
            tmp_v1_ptr[1] = __builtin_bit_cast(int, v_reg[2 * j + 1][stage_id * 2 + 1]);

            if ((block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv)
            {
                int token_idx = block_idx * BLOCK_SIZE + j * 32 + v_g2r_row * 4;
                for (int i = 0; i < 4; i++)
                {
                    if ((token_idx + i) >= valid_seqlen_kv)
                    {
                        v_fragment0[0 + i] = 0;
                        v_fragment1[0 + i] = 0;
                    }
                }
                token_idx += 16;
                for (int i = 0; i < 4; i++)
                {
                    if ((token_idx + i) >= valid_seqlen_kv)
                    {
                        v_fragment0[4 + i] = 0;
                        v_fragment1[4 + i] = 0;
                    }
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
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][j], __builtin_bit_cast(intx2, v_fragment0), acc_o[m][(v_tile - 1) * 2 + 0]);
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][j], __builtin_bit_cast(intx2, v_fragment1), acc_o[m][(v_tile - 1) * 2 + 1]);
            }
        }
    }

    int last_stage_id = stage_id ^ 1;

    inline_wait_vmcnt(0);

    for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 32); j++)
    {
        uint8x8_t v_fragment0;
        uint8x8_t v_fragment1;

        int *tmp_v0_ptr = reinterpret_cast<int *>(&(v_fragment0));
        int *tmp_v1_ptr = reinterpret_cast<int *>(&(v_fragment1));

        tmp_v0_ptr[0] = __builtin_bit_cast(int, v_reg[2 * j + 0][last_stage_id * 2 + 0]);
        tmp_v0_ptr[1] = __builtin_bit_cast(int, v_reg[2 * j + 1][last_stage_id * 2 + 0]);
        tmp_v1_ptr[0] = __builtin_bit_cast(int, v_reg[2 * j + 0][last_stage_id * 2 + 1]);
        tmp_v1_ptr[1] = __builtin_bit_cast(int, v_reg[2 * j + 1][last_stage_id * 2 + 1]);

        if ((block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv)
        {
            int token_idx = block_idx * BLOCK_SIZE + j * 32 + v_g2r_row * 4;
            for (int i = 0; i < 4; i++)
            {
                if ((token_idx + i) >= valid_seqlen_kv)
                {
                    v_fragment0[0 + i] = 0;
                    v_fragment1[0 + i] = 0;
                }
            }
            token_idx += 16;
            for (int i = 0; i < 4; i++)
            {
                if ((token_idx + i) >= valid_seqlen_kv)
                {
                    v_fragment0[4 + i] = 0;
                    v_fragment1[4 + i] = 0;
                }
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
            builtin_amdgcn_mmac_fp8<is_e4m3>(
                p_reg[m][j], __builtin_bit_cast(intx2, v_fragment0), acc_o[m][((HEAD_SIZE_V / 32) - 1) * 2 + 0]);
            builtin_amdgcn_mmac_fp8<is_e4m3>(
                p_reg[m][j], __builtin_bit_cast(intx2, v_fragment1), acc_o[m][((HEAD_SIZE_V / 32) - 1) * 2 + 1]);
        }
    }

    return;
}

// Native FP8 QK shares one implementation across the three layouts.

template <int Layout,
          int Mloop,
          int HEAD_SIZE,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          int STAGES,
          bool is_e4m3,
          int Q_LDS_PAD = 0,
          int NUM_Q_TILES = 1>
__forceinline__ __device__ void qk_gemm_func_with_prefetch_k_fp8(const uint8_t *k_ptr,
                                                                 const uint8_t *smem_q,
                                                                 int seqlen_q_per_kv_head,
                                                                 float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                                 int block_idx,
                                                                 int valid_seqlen_kv)
{
    int stage_id = 0;
    uint8x16_t k_reg[STAGES * (NUM_KV_TOKENS_PER_LOAD / 16)];

    int k_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;

    int k_g2r_row = lane_id & 3;
    int k_g2r_col = lane_id >> 2;
    int q_s2r_row = lane_id & 15;
    int q_s2r_col = lane_id >> 4;
    {
        const uint8_t *k_tile_ptr = k_ptr + k_tile * 64;
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const uint8_t *src = k_tile_ptr + k_g2r_row * 16 +
                                 (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE *
                                     token_stride_multiplier<Layout, NUM_Q_TILES>();
            k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i] = *((uint8x16_t *)(src));
        }
    }

    stage_id ^= 1;

#pragma unroll
    for (k_tile = 1; k_tile < (HEAD_SIZE / 64); k_tile++)
    {
        const uint8_t *k_tile_ptr = k_ptr + k_tile * 64;

        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const uint8_t *src = k_tile_ptr + k_g2r_row * 16 +
                                 (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE *
                                     token_stride_multiplier<Layout, NUM_Q_TILES>();
            k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i] = *((uint8x16_t *)(src));
        }
        uint8x16_t q_fragment[Mloop];
        for (int m = 0; m < Mloop; m++)
        {
            int q_row = m * 16 + q_s2r_row;
            if (q_row < seqlen_q_per_kv_head)
            {
                q_fragment[m] = *reinterpret_cast<const uint8x16_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) +
                                                                      (k_tile - 1) * 64 + q_s2r_col * 16);
            }
            else
            {
                q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        inline_wait_vmcnt(NUM_KV_TOKENS_PER_LOAD / 16);

        stage_id ^= 1;
        uint8x16_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            k_fragment[i] = k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i];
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
                const intx2 *q_vec = reinterpret_cast<const intx2 *>(&(q_fragment[m]));
                const intx2 *k_vec = reinterpret_cast<const intx2 *>(&(k_fragment[i]));
                builtin_amdgcn_mmac_fp8<is_e4m3>(q_vec[0], k_vec[0], s_reg[m][i]);
                builtin_amdgcn_mmac_fp8<is_e4m3>(q_vec[1], k_vec[1], s_reg[m][i]);
            }
        }
    }

    int last_stage_id = stage_id ^ 1;

    uint8x16_t q_fragment[Mloop];
    for (int m = 0; m < Mloop; m++)
    {
        int q_row = m * 16 + q_s2r_row;
        if (q_row < seqlen_q_per_kv_head)
        {
            q_fragment[m] = *reinterpret_cast<const uint8x16_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) +
                                                                  (k_tile - 1) * 64 + q_s2r_col * 16);
        }
        else
        {
            q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
    inline_wait_vmcnt(0);

    uint8x16_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
    for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
    {
        k_fragment[i] = k_reg[last_stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i];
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
            const intx2 *q_vec = reinterpret_cast<const intx2 *>(&(q_fragment[m]));
            const intx2 *k_vec = reinterpret_cast<const intx2 *>(&(k_fragment[i]));
            builtin_amdgcn_mmac_fp8<is_e4m3>(q_vec[0], k_vec[0], s_reg[m][i]);
            builtin_amdgcn_mmac_fp8<is_e4m3>(q_vec[1], k_vec[1], s_reg[m][i]);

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

template <int Layout,
          int Mloop,
          int HEAD_SIZE,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_e4m3,
          int Q_LDS_PAD = 0,
          int NUM_Q_TILES = 1>
__forceinline__ __device__ void qk_gemm_func_single_buffer_k_fp8(const uint8_t *k_ptr,
                                                                 const uint8_t *smem_q,
                                                                 int seqlen_q_per_kv_head,
                                                                 float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                                 int block_idx,
                                                                 int valid_seqlen_kv)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int k_g2r_row = lane_id & 3;
    const int k_g2r_col = lane_id >> 2;
    const int q_s2r_row = lane_id & 15;
    const int q_s2r_col = lane_id >> 4;

#pragma unroll
    for (int k_tile = 0; k_tile < (HEAD_SIZE / 64); ++k_tile)
    {
        uint8x16_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
        const uint8_t *k_tile_ptr = k_ptr + k_tile * 64;
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); ++i)
        {
            const uint8_t *src = k_tile_ptr + k_g2r_row * 16 +
                                 (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE *
                                     token_stride_multiplier<Layout, NUM_Q_TILES>();
            k_fragment[i] = *reinterpret_cast<const uint8x16_t *>(src);
        }

        uint8x16_t q_fragment[Mloop];
        for (int m = 0; m < Mloop; ++m)
        {
            const int q_row = m * 16 + q_s2r_row;
            if (q_row < seqlen_q_per_kv_head)
            {
                q_fragment[m] = *reinterpret_cast<const uint8x16_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) +
                                                                      k_tile * 64 + q_s2r_col * 16);
            }
            else
            {
                q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        inline_wait_vmcnt(0);
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); ++i)
        {
            int *temp_ptr = reinterpret_cast<int *>(&(k_fragment[i]));
            for (int j = 0; j < 4; ++j)
            {
                const int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                temp_ptr[j] = __builtin_amdgcn_ds_permute(index, temp_ptr[j]);
            }
        }

        for (int m = 0; m < Mloop; ++m)
        {
            const intx2 *q_vec = reinterpret_cast<const intx2 *>(&(q_fragment[m]));
            for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); ++i)
            {
                const intx2 *k_vec = reinterpret_cast<const intx2 *>(&(k_fragment[i]));
                builtin_amdgcn_mmac_fp8<is_e4m3>(q_vec[0], k_vec[0], s_reg[m][i]);
                builtin_amdgcn_mmac_fp8<is_e4m3>(q_vec[1], k_vec[1], s_reg[m][i]);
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
}

template <int Layout,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          int STAGES,
          bool is_e4m3 = false,
          int NUM_Q_TILES = 1>
__device__ __forceinline__ void pv_gemm_func_single_buffer_token_major_fp8(uint8_t *smem_v,
                                                                           const uint8_t *v_ptr,
                                                                           intx2 p_reg[Mloop][BLOCK_SIZE / 32],
                                                                           float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                                           int block_idx,
                                                                           int valid_seqlen_kv,
                                                                           int num_kv_heads)
{
#pragma unroll
    for (int v_col_tile = 0; v_col_tile < (HEAD_SIZE_V / 64); v_col_tile++)
    {
        for (int v_row_tile = 0; v_row_tile < (NUM_KV_TOKENS_PER_LOAD / 32); v_row_tile++)
        {
            const uint8_t *v_tile_ptr = v_ptr + v_col_tile * 64 +
                                        v_row_tile * 32 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V;

            uintx4 srsrc;
            *(uint64_t *)&srsrc = reinterpret_cast<uint64_t>(v_tile_ptr) & 0x0000ffffffffffffULL;
            srsrc[2] = (Layout == 2 ? num_kv_heads : 1) * HEAD_SIZE_V;
            srsrc[3] = 0;

            const int lds_base = reinterpret_cast<size_t>(smem_v);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_nop 4\n\t"
                         "matrix_load_64x32_b8 %0, %1, moffset:0 t lds\n"
                         :: "s"(srsrc), "s"(lds_base) : "memory");

            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

            uint8x8_t v_reg[4];
            int lane_id = threadIdx.x % WARP_SIZE;

            int v_s2r_row = lane_id >> 4;
            int v_s2r_col = lane_id & 15;

#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const int column = i * 16 + v_s2r_col;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const int row = v_s2r_row * 4 + (j & 3) + (j >> 2) * 16;
                    v_reg[i][j] = smem_v[pa::core::MatrixLoad64x32Swizzle::lds_offset(row, column)];
                }
            }

            if ((block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv)
            {
                int token_idx = block_idx * BLOCK_SIZE + v_row_tile * 32 + v_s2r_row * 4;
                for (int i = 0; i < 4; i++)
                {
                    if ((token_idx + i) >= valid_seqlen_kv)
                    {
                        (v_reg[0])[0 + i] = 0;
                        (v_reg[1])[0 + i] = 0;
                        (v_reg[2])[0 + i] = 0;
                        (v_reg[3])[0 + i] = 0;
                    }
                }
                token_idx += 16;
                for (int i = 0; i < 4; i++)
                {
                    if ((token_idx + i) >= valid_seqlen_kv)
                    {
                        (v_reg[0])[4 + i] = 0;
                        (v_reg[1])[4 + i] = 0;
                        (v_reg[2])[4 + i] = 0;
                        (v_reg[3])[4 + i] = 0;
                    }
                }
            }

#pragma unroll
            for (int m = 0; m < Mloop; m++)
            {
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][v_row_tile], __builtin_bit_cast(intx2, v_reg[0]), acc_o[m][v_col_tile * 4 + 0]);
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][v_row_tile], __builtin_bit_cast(intx2, v_reg[1]), acc_o[m][v_col_tile * 4 + 1]);
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][v_row_tile], __builtin_bit_cast(intx2, v_reg[2]), acc_o[m][v_col_tile * 4 + 2]);
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][v_row_tile], __builtin_bit_cast(intx2, v_reg[3]), acc_o[m][v_col_tile * 4 + 3]);
            }
        }
    }

    return;
}

} // namespace simple
} // namespace pa

#endif // PAGED_ATTENTION_SIMPLE_GEMM_FP8_H