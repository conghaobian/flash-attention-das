// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_DIRECT_K_LOAD_H
#define PAGED_ATTENTION_DIRECT_K_LOAD_H

// Layout-independent direct FP8 K-load and QK fragment helpers shared by BHSD
// and BSHD on gfx936 (and reusable on other architectures).

#include "../core/convert.h"
#include "../core/intrinsics.h"
#include "../core/types.h"
#include "q_stage.h"

namespace pa
{
namespace direct
{

template <int HEAD_SIZE, int Mloop = 1>
struct KSlotMap
{
    static constexpr bool PAIRED = HEAD_SIZE == 128;
    static constexpr __device__ __forceinline__ int token(int slot, int j)
    {
        return PAIRED ? 2 * (slot & 1) + (j >> 1) : j;
    }
    static constexpr __device__ __forceinline__ int chunk(int slot, int j)
    {
        return PAIRED ? 2 * (slot >> 1) + (j & 1) : slot;
    }
};

#if !defined(__HIP_DEVICE_COMPILE__) || \
    defined(__gfx92a__) || defined(__gfx936__) || defined(__gfx938__)
template <int HEAD_SIZE, int Mloop>
__device__ __forceinline__ void load_k_fp8_chunk(buffer_rsrc_t k_page,
                                                 int lane_offset,
                                                 int token_stride,
                                                 int slot,
                                                 uint32_t raw[4][4])
{
    using Map = KSlotMap<HEAD_SIZE, Mloop>;
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const typename pa::core::dword_vec<4>::type value =
            raw_buffer_load_b128(k_page, lane_offset + Map::chunk(slot, j) * 64, Map::token(slot, j) * token_stride, 0);
#pragma unroll
        for (int w = 0; w < 4; ++w)
            raw[j][w] = value[w];
    }
}

template <int HEAD_SIZE>
__device__ __forceinline__ void load_k_fp8_slice(buffer_rsrc_t k_page,
                                                 int lane_offset,
                                                 uint32_t raw[HEAD_SIZE / 64][4])
{
#pragma unroll
    for (int h = 0; h < HEAD_SIZE / 64; ++h)
    {
        const typename pa::core::dword_vec<4>::type value = raw_buffer_load_b128(k_page, lane_offset + h * 64, 0, 0);
#pragma unroll
        for (int w = 0; w < 4; ++w)
            raw[h][w] = value[w];
    }
}
#endif

template <typename scalarx8_t,
          typename scalarx4_t,
          typename scalar_t,
          int Mloop,
          int HEAD_SIZE,
          int Q_LDS_PAD,
          bool is_query_fp16>
__device__ __forceinline__ void qk_fp8_chunk(const uint32_t raw[4][4],
                                             const scalar_t *smem_q,
                                             int slot,
                                             int seqlen_q_per_kv_head,
                                             float4_t s_reg[Mloop][4],
                                             const scalarx8_t (*q_pair)[Mloop][2] = nullptr)
{
    using Map = KSlotMap<HEAD_SIZE, Mloop>;
    constexpr int GROUPS = Map::PAIRED ? 2 : 1;
    constexpr int PER_GROUP = 4 / GROUPS;
#pragma unroll
    for (int g = 0; g < GROUPS; ++g)
    {
        scalarx8_t q_fragment[Mloop][2];
        if constexpr (Map::PAIRED)
        {
#pragma unroll
            for (int m = 0; m < Mloop; ++m)
            {
                q_fragment[m][0] = q_pair[g][m][0];
                q_fragment[m][1] = q_pair[g][m][1];
            }
        }
        else
        {
            load_q_fp8_chunk<scalarx8_t, scalar_t, Mloop, HEAD_SIZE, Q_LDS_PAD>(
                smem_q, Map::chunk(slot, g), seqlen_q_per_kv_head, q_fragment);
        }
#pragma unroll
        for (int sub = 0; sub < 4; ++sub)
        {
#pragma unroll
            for (int t = 0; t < PER_GROUP; ++t)
            {
                const int j = Map::PAIRED ? 2 * t + g : t;
                const scalarx4_t k_fragment = decode_e5m2x4_b16<scalarx4_t, is_query_fp16>(raw[j][sub]);
#pragma unroll
                for (int m = 0; m < Mloop; ++m)
                {
                    const scalarx8_t q8 = q_fragment[m][sub / 2];
                    const scalarx4_t q_v4 = (sub % 2 == 0) ? __builtin_shufflevector(q8, q8, 0, 1, 2, 3)
                                                           : __builtin_shufflevector(q8, q8, 4, 5, 6, 7);
                    builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4, k_fragment, s_reg[m][Map::token(slot, j)]);
                }
            }
        }
    }
}

template <typename scalarx8_t,
          typename scalarx4_t,
          typename scalar_t,
          int Mloop,
          int HEAD_SIZE,
          int Q_LDS_PAD,
          bool is_query_fp16>
__device__ __forceinline__ void qk_fp8_slice(const uint32_t raw[HEAD_SIZE / 64][4],
                                             const scalar_t *smem_q,
                                             int seqlen_q_per_kv_head,
                                             float4_t s_reg[Mloop][1])
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int q_s2r_row = lane_id & 15;
    const int q_s2r_col = lane_id >> 4;
    constexpr int NACC = Mloop == 1 ? 2 : 1;
    float4_t partial[Mloop][2];
#pragma unroll
    for (int m = 0; m < Mloop; ++m)
    {
        partial[m][0] = {0.0f, 0.0f, 0.0f, 0.0f};
        partial[m][1] = {0.0f, 0.0f, 0.0f, 0.0f};
    }
#pragma unroll
    for (int h = 0; h < HEAD_SIZE / 64; ++h)
    {
        scalarx8_t q_fragment[Mloop][2];
#pragma unroll
        for (int m = 0; m < Mloop; ++m)
        {
            const int q_row = m * 16 + q_s2r_row;
            const scalar_t *q_src = smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + h * 64 + q_s2r_col * 16;
            if (q_row < seqlen_q_per_kv_head)
            {
                q_fragment[m][0] = *reinterpret_cast<const scalarx8_t *>(q_src);
                q_fragment[m][1] = *reinterpret_cast<const scalarx8_t *>(q_src + 8);
            }
            else
            {
                q_fragment[m][0] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
                q_fragment[m][1] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
#pragma unroll
        for (int sub = 0; sub < 4; ++sub)
        {
            const scalarx4_t k_fragment = decode_e5m2x4_b16<scalarx4_t, is_query_fp16>(raw[h][sub]);
#pragma unroll
            for (int m = 0; m < Mloop; ++m)
            {
                const scalarx8_t q8 = q_fragment[m][sub / 2];
                const scalarx4_t q_v4 = (sub % 2 == 0) ? __builtin_shufflevector(q8, q8, 0, 1, 2, 3)
                                                       : __builtin_shufflevector(q8, q8, 4, 5, 6, 7);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4, k_fragment, partial[m][sub % NACC]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < Mloop; ++m)
        s_reg[m][0] = NACC == 2 ? partial[m][0] + partial[m][1] : partial[m][0];
}

} // namespace direct
} // namespace pa

#endif // PAGED_ATTENTION_DIRECT_K_LOAD_H
