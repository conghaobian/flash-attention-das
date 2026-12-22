// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_CORE_SOFTMAX_H
#define PAGED_ATTENTION_CORE_SOFTMAX_H

#include "intrinsics.h"
#include "types.h"

#include <cfloat>
#include <cmath>

template <int Mloop, int HEAD_SIZE_V>
__forceinline__ __device__ void
attention_initialize(float scores_max[Mloop], float scores_sum[Mloop], float4_t acc_o[Mloop][HEAD_SIZE_V / 16])
{
    for (int m = 0; m < Mloop; m++)
    {
        scores_max[m] = -FLT_MAX;
        scores_sum[m] = 0.0f;
    }
    for (int m = 0; m < Mloop; m++)
    {
        for (int i = 0; i < (HEAD_SIZE_V / 16); i++)
        {
            (acc_o[m][i])[0] = 0.0f;
            (acc_o[m][i])[1] = 0.0f;
            (acc_o[m][i])[2] = 0.0f;
            (acc_o[m][i])[3] = 0.0f;
        }
    }
}

template <int Mloop, int BLOCK_SIZE>
__forceinline__ __device__ void
reduce_max(float4_t scores[Mloop][BLOCK_SIZE / 16], float scores_max[Mloop], float scores_max_cur[Mloop])
{
    for (int m = 0; m < Mloop; m++)
    {
        float max = -INFINITY;
        for (int i = 0; i < (BLOCK_SIZE / 16); i++)
        {
            for (int j = 0; j < 4; j++)
            {
                max = MAX_T(max, (scores[m][i])[j]);
            }
        }
        max = MAX_T(max, __shfl_xor_tmp(max, 32));
        max = MAX_T(max, __shfl_swap16(max));
        scores_max_cur[m] = MAX_T(max, scores_max[m]);
    }
}

template <int Mloop, int BLOCK_SIZE>
__forceinline__ __device__ void
scale_apply_exp2(float4_t scores[Mloop][BLOCK_SIZE / 16], float scores_max_cur[Mloop], float softmax_scale_log2)
{
    for (int m = 0; m < Mloop; m++)
    {
        const float max_scaled = scores_max_cur[m] == -INFINITY ? 0.0f : scores_max_cur[m] * softmax_scale_log2;
        for (int i = 0; i < (BLOCK_SIZE / 16); i++)
        {
            (scores[m][i])[0] = __builtin_amdgcn_exp2f(((scores[m][i])[0] * softmax_scale_log2) - max_scaled);
            (scores[m][i])[1] = __builtin_amdgcn_exp2f(((scores[m][i])[1] * softmax_scale_log2) - max_scaled);
            (scores[m][i])[2] = __builtin_amdgcn_exp2f(((scores[m][i])[2] * softmax_scale_log2) - max_scaled);
            (scores[m][i])[3] = __builtin_amdgcn_exp2f(((scores[m][i])[3] * softmax_scale_log2) - max_scaled);
        }
    }
}

template <int Mloop, int BLOCK_SIZE>
__forceinline__ __device__ void reduce_sum(float4_t scores[Mloop][BLOCK_SIZE / 16], float scores_sum_cur[Mloop])
{
    for (int m = 0; m < Mloop; m++)
    {
        for (int i = 0; i < (BLOCK_SIZE / 16); i++)
        {
            for (int j = 0; j < 4; j++)
            {
                scores_sum_cur[m] += (scores[m][i])[j];
            }
        }
        scores_sum_cur[m] += __shfl_xor_tmp(scores_sum_cur[m], 32);
        scores_sum_cur[m] += __shfl_xor_tmp(scores_sum_cur[m], 16);
    }
}

template <int Mloop, int HEAD_SIZE_V, int BLOCK_SIZE>
__forceinline__ __device__ void softmax_rescale_o(float4_t scores[Mloop][BLOCK_SIZE / 16],
                                                  float scores_max[Mloop],
                                                  float scores_sum[Mloop],
                                                  float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                  float softmax_scale_log2)
{
    float scores_max_cur[Mloop];
    reduce_max<Mloop, BLOCK_SIZE>(scores, scores_max, scores_max_cur);

    for (int m = 0; m < Mloop; m++)
    {
        float scores_max_cur_reg = (scores_max_cur[m] == -INFINITY) ? 0.0f : scores_max_cur[m];
        float scores_scale = __builtin_amdgcn_exp2f((scores_max[m] - scores_max_cur_reg) * softmax_scale_log2);
        scores_sum[m] *= scores_scale;
        for (int i = 0; i < (HEAD_SIZE_V / 16); i++)
        {
            (acc_o[m][i])[0] *= scores_scale;
            (acc_o[m][i])[1] *= scores_scale;
            (acc_o[m][i])[2] *= scores_scale;
            (acc_o[m][i])[3] *= scores_scale;
        }
    }
    scale_apply_exp2<Mloop, BLOCK_SIZE>(scores, scores_max_cur, softmax_scale_log2);

    float scores_sum_cur[Mloop];
    for (int m = 0; m < Mloop; m++)
    {
        scores_sum_cur[m] = 0.0f;
    }
    reduce_sum<Mloop, BLOCK_SIZE>(scores, scores_sum_cur);

    for (int m = 0; m < Mloop; m++)
    {
        scores_sum[m] += scores_sum_cur[m];
        scores_max[m] = scores_max_cur[m];
    }
}

template <int Mloop, int HEAD_SIZE_V, int NUM_WARPS>
__device__ __forceinline__ void epilogue_rescale_acco(float scores_max[Mloop],
                                                      float scores_sum[Mloop],
                                                      float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                      float scores_max_new[Mloop],
                                                      float scores_sum_new[Mloop],
                                                      float *smem_max,
                                                      float *smem_sum,
                                                      float scale_softmax_log2,
                                                      int warp_id,
                                                      int tile_rows)
{
    int lane_id = threadIdx.x % WARP_SIZE;
    int scale_row = lane_id & 15;
    int scale_col = lane_id >> 4;
    for (int m = 0; m < Mloop; m++)
    {
        int row = m * 16 + scale_row;
        if (row < tile_rows && 0 == scale_col)
        {
            smem_max[row * NUM_WARPS + warp_id] = scores_max[m];
            smem_sum[row * NUM_WARPS + warp_id] = scores_sum[m];
        }
    }
    __syncthreads();

    for (int m = 0; m < Mloop; m++)
    {
        scores_max_new[m] = -INFINITY;
    }
    for (int m = 0; m < Mloop; m++)
    {
        int row = m * 16 + scale_row;
        if (row < tile_rows)
        {
            for (int i = 0; i < NUM_WARPS; i++)
            {
                scores_max_new[m] = MAX_T(scores_max_new[m], smem_max[row * NUM_WARPS + i]);
            }
        }
    }
    __syncthreads();

    for (int m = 0; m < Mloop; m++)
    {
        scores_sum_new[m] = 0.0f;
    }
    for (int m = 0; m < Mloop; m++)
    {
        int row = m * 16 + scale_row;
        if (row < tile_rows)
        {
            for (int i = 0; i < NUM_WARPS; i++)
            {
                scores_sum_new[m] +=
                    smem_sum[row * NUM_WARPS + i] *
                    __builtin_amdgcn_exp2f((smem_max[row * NUM_WARPS + i] - scores_max_new[m]) * scale_softmax_log2);
            }
        }
    }
    __syncthreads();

    for (int m = 0; m < Mloop; m++)
    {
        int row = m * 16 + scale_row;
        float acc_rescale = 1.0f / (scores_sum_new[m] + 1e-6f);
        if (row < tile_rows)
        {
            for (int i = 0; i < HEAD_SIZE_V / 16; i++)
            {
                acc_o[m][i] *=
                    __builtin_amdgcn_exp2f((scores_max[m] - scores_max_new[m]) * scale_softmax_log2) * acc_rescale;
            }
        }
    }
}

template <int Mloop, int HEAD_SIZE_V, int NUM_WARPS>
__device__ __forceinline__ void epilogue_rescale_acco(float scores_max[Mloop],
                                                      float scores_sum[Mloop],
                                                      float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                      float scores_max_new[Mloop],
                                                      float scores_sum_new[Mloop],
                                                      float *smem_max,
                                                      float *smem_sum,
                                                      float scale_softmax_log2,
                                                      int warp_id,
                                                      int num_heads,
                                                      int num_kv_heads)
{
    epilogue_rescale_acco<Mloop, HEAD_SIZE_V, NUM_WARPS>(scores_max,
                                                         scores_sum,
                                                         acc_o,
                                                         scores_max_new,
                                                         scores_sum_new,
                                                         smem_max,
                                                         smem_sum,
                                                         scale_softmax_log2,
                                                         warp_id,
                                                         num_heads / num_kv_heads);
}

#endif // PAGED_ATTENTION_CORE_SOFTMAX_H
