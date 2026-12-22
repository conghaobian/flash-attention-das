// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_CORE_FEATURES_H
#define PAGED_ATTENTION_CORE_FEATURES_H

#include "types.h"

#include <cmath>

namespace pa
{
namespace core
{

struct QTileRange
{
    int num_q_heads;
    int q_heads_per_kv_head;
    int q_head_begin;
    int tile_start;
    int tile_rows;
};

template <int NUM_Q_TILES>
__device__ __forceinline__ QTileRange make_q_tile_range(int num_heads,
                                                        int num_kv_heads,
                                                        int mtp,
                                                        int kv_head_idx,
                                                        int q_tile_idx)
{
    const int rows_per_kv_head = num_heads / num_kv_heads;
    const int num_q_heads = num_heads / mtp;
    const int q_heads_per_kv_head = num_q_heads / num_kv_heads;
    const int rows_per_qtile = DIVIDE_ROUND_UP(rows_per_kv_head, NUM_Q_TILES);
    const int tile_start = q_tile_idx * rows_per_qtile;
    const int tile_rows = MIN_T(rows_per_qtile, rows_per_kv_head - tile_start);
    return QTileRange{num_q_heads, q_heads_per_kv_head, kv_head_idx * q_heads_per_kv_head, tile_start, tile_rows};
}

} // namespace core
} // namespace pa

template <int Mloop, int NUM_Q_TILES>
__forceinline__ __device__ void set_alibi_slope(float alibi_slope[Mloop],
                                                const float *__restrict__ alibi_slopes,
                                                int num_heads,
                                                int num_kv_heads,
                                                int mtp,
                                                int kv_head_idx,
                                                int q_tile_idx,
                                                int lane_id,
                                                float scale_softmax)
{
    const auto range = pa::core::make_q_tile_range<NUM_Q_TILES>(num_heads, num_kv_heads, mtp, kv_head_idx, q_tile_idx);
    for (int m = 0; m < Mloop; m++)
    {
        int local_row = m * 16 + (lane_id & 15);
        if (local_row < range.tile_rows)
        {
            int global_row = range.tile_start + local_row;
            int local_q_head = global_row % range.q_heads_per_kv_head;
            int slope_idx = range.q_head_begin + local_q_head;
            alibi_slope[m] = alibi_slopes[slope_idx] / scale_softmax;
        }
        else
        {
            alibi_slope[m] = 0.0f;
        }
    }
}

template <int Mloop, int BLOCK_SIZE, int NUM_Q_TILES>
__forceinline__ __device__ void alibi_apply(float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                            float alibi_slope[Mloop],
                                            int num_heads,
                                            int num_kv_heads,
                                            int mtp,
                                            int kv_head_idx,
                                            int q_tile_idx,
                                            int lane_id,
                                            int valid_seqlen_kv,
                                            int block_idx)
{
    const auto range = pa::core::make_q_tile_range<NUM_Q_TILES>(num_heads, num_kv_heads, mtp, kv_head_idx, q_tile_idx);
    for (int m = 0; m < Mloop; m++)
    {
        int local_row = m * 16 + (lane_id & 15);
        int col = lane_id >> 4;
        if (local_row < range.tile_rows)
        {
            int global_row = range.tile_start + local_row;
            int q_token_id = global_row / range.q_heads_per_kv_head;
            int causal_offset = mtp - q_token_id;
            int query_position = valid_seqlen_kv - causal_offset;
            for (int i = 0; i < (BLOCK_SIZE / 16); i++)
            {
                for (int j = 0; j < 4; j++)
                {
                    int token_k_index = block_idx * BLOCK_SIZE + j * 16 + col * 4 + i;
                    if (token_k_index < valid_seqlen_kv)
                    {
                        int relative_position = token_k_index - query_position;
                        (s_reg[m][i])[j] += alibi_slope[m] * relative_position;
                    }
                }
            }
        }
    }
}

template <int Mloop, int BLOCK_SIZE, int NUM_Q_TILES>
__forceinline__ __device__ void apply_mtp(float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                          int num_heads,
                                          int num_kv_heads,
                                          int mtp,
                                          int kv_head_idx,
                                          int q_tile_idx,
                                          int lane_id,
                                          int valid_seqlen_kv,
                                          int block_idx)
{
    if (block_idx * BLOCK_SIZE + BLOCK_SIZE - 1 + mtp > valid_seqlen_kv)
    {
        const auto range =
            pa::core::make_q_tile_range<NUM_Q_TILES>(num_heads, num_kv_heads, mtp, kv_head_idx, q_tile_idx);
        for (int m = 0; m < Mloop; m++)
        {
            int local_row = m * 16 + (lane_id & 15);
            int col = lane_id >> 4;
            if (local_row < range.tile_rows)
            {
                int global_row = range.tile_start + local_row;
                int q_token_id = global_row / range.q_heads_per_kv_head;
                int causal_offset = mtp - q_token_id;
                for (int i = 0; i < (BLOCK_SIZE / 16); i++)
                {
                    for (int j = 0; j < 4; j++)
                    {
                        int token_k_index = block_idx * BLOCK_SIZE + j * 16 + col * 4 + i;
                        if (token_k_index < valid_seqlen_kv && (token_k_index + causal_offset > valid_seqlen_kv))
                        {
                            (s_reg[m][i])[j] = -INFINITY;
                        }
                    }
                }
            }
        }
    }
}

template <typename scalar_t, int Mloop, int HEAD_SIZE_V, int NUM_Q_TILES>
__device__ __forceinline__ void apply_attention_sink(float scores_max[Mloop],
                                                     float scores_sum[Mloop],
                                                     float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                     const scalar_t *__restrict__ s_aux_ptr,
                                                     float scale_softmax,
                                                     float scale_softmax_log2,
                                                     int warp_id,
                                                     int partition_idx,
                                                     int mtp,
                                                     int num_heads,
                                                     int num_kv_heads,
                                                     int kv_head_idx,
                                                     int q_tile_idx,
                                                     bool sink_per_head = false)
{
    if (s_aux_ptr == nullptr || partition_idx != 0 || warp_id != 0)
    {
        return;
    }

    const int lane_id = threadIdx.x % WARP_SIZE;
    const auto range = pa::core::make_q_tile_range<NUM_Q_TILES>(num_heads, num_kv_heads, mtp, kv_head_idx, q_tile_idx);

    for (int m = 0; m < Mloop; ++m)
    {
        int local_row = m * 16 + (lane_id & 15);
        if (local_row >= range.tile_rows)
        {
            continue;
        }

        int global_row = range.tile_start + local_row;
        const int q_token_idx = global_row / range.q_heads_per_kv_head;
        const int local_q_head = global_row % range.q_heads_per_kv_head;
        const int global_q_head = range.q_head_begin + local_q_head;
        // A per-head sink is shared by all query tokens in the MTP group.
        const int sink_idx = (sink_per_head ? 0 : q_token_idx * range.num_q_heads) + global_q_head;

        const float sink = to_float(s_aux_ptr[sink_idx]);
        const float sink_raw = sink / scale_softmax;
        if (sink_raw == -INFINITY)
        {
            continue;
        }

        const float old_max = scores_max[m];
        const float new_max = MAX_T(old_max, sink_raw);
        const float old_scale =
            (old_max == -INFINITY) ? 0.0f : __builtin_amdgcn_exp2f((old_max - new_max) * scale_softmax_log2);
        const float sink_weight = __builtin_amdgcn_exp2f((sink_raw - new_max) * scale_softmax_log2);

        scores_sum[m] = scores_sum[m] * old_scale + sink_weight;
        for (int i = 0; i < HEAD_SIZE_V / 16; ++i)
        {
            (acc_o[m][i])[0] *= old_scale;
            (acc_o[m][i])[1] *= old_scale;
            (acc_o[m][i])[2] *= old_scale;
            (acc_o[m][i])[3] *= old_scale;
        }
        scores_max[m] = new_max;
    }
}

// A score fragment may cover a whole page or a warp's 16-token slice.
// Keep causal/ALiBi semantics independent of the architecture's lane mapping.
template <int Mloop, int NT>
__device__ __forceinline__ void apply_score_fragment_mask(
    float4_t (&scores)[Mloop][NT], int token_base,
    int stride_i, int stride_g, int stride_j,
    int tile_start, int tile_rows, int q_heads_per_kv_head,
    int kv_head_idx, int mtp, int valid_seqlen,
    const float *alibi_slopes, float score_scale)
{
    const int lane = threadIdx.x % WARP_SIZE;
    const int last_token = token_base + (NT - 1) * stride_i + 3 * stride_g + 3 * stride_j;
    const bool causal_tail = last_token + mtp > valid_seqlen;
    if (alibi_slopes == nullptr && !causal_tail) return;
#pragma unroll
    for (int m = 0; m < Mloop; ++m)
    {
        const int local_row = 16 * m + (lane & 15);
        if (local_row >= tile_rows) continue;
        const int row = tile_start + local_row;
        const int query_position = valid_seqlen - mtp + row / q_heads_per_kv_head;
        const float slope = alibi_slopes == nullptr ? 0.0f :
            alibi_slopes[kv_head_idx * q_heads_per_kv_head + row % q_heads_per_kv_head] / score_scale;
#pragma unroll
        for (int i = 0; i < NT; ++i)
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const int token = token_base + i * stride_i + (lane >> 4) * stride_g + j * stride_j;
                if (token >= valid_seqlen || token > query_position) scores[m][i][j] = -INFINITY;
                else if (alibi_slopes != nullptr) scores[m][i][j] += slope * (token - query_position);
            }
        }
    }
}

#endif // PAGED_ATTENTION_CORE_FEATURES_H
