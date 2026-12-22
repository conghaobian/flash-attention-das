// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_DIRECT_CHUNK_COMBINE_H
#define PAGED_ATTENTION_DIRECT_CHUNK_COMBINE_H

// Shared chunk-32 helpers and combine bodies for gfx936/bshd_b16 and gfx938.

#include "../core/config.h"
#include "../core/convert.h"
#include "../core/types.h"

#include <cmath>
#include <cstdint>

namespace pa
{
namespace direct
{

// Note: AMDGPU Clang (aicc) __global__ kernels must keep flat __restrict__
// pointer arguments rather than a by-value parameter struct; packing pointers
// into a struct drops LLVM noalias metadata and inflates VGPRs by +50 to +64.

__host__ __device__ __forceinline__ int chunk_q_lds_stride(int d) { return d + 8; }
__host__ __device__ __forceinline__ int chunk_red_cols(int s, int d) { return s == 4 ? 64 : d; }
__host__ __device__ __forceinline__ int chunk_q_in_lds(int d, int mw)
{
    return 16 * mw * chunk_q_lds_stride(d) * static_cast<int>(sizeof(uint16_t));
}

__host__ __device__ __forceinline__ int chunk_valid_partitions(int total_chunks,
                                                               int grid_parts,
                                                               int one_wave_parts,
                                                               int min_chunks)
{
    if (total_chunks <= min_chunks)
        return 1;
    const int capped = MIN_T(grid_parts, DIVIDE_ROUND_UP(total_chunks, min_chunks));
    return capped <= one_wave_parts ? capped : MAX_T(1, capped);
}

template <typename scalar_t, int D>
__device__ __forceinline__ void chunk_combine_body(scalar_t *__restrict__ out,
                                                   const scalar_t *__restrict__ out_tmp,
                                                   int batch,
                                                   int head,
                                                   int num_heads,
                                                   int grid_parts,
                                                   int np,
                                                   float *weight,
                                                   float *partial,
                                                   float *scalars)
{
    const int tid = threadIdx.x, lane = tid & 63, warp = tid >> 6;
    const int64_t off = (static_cast<int64_t>(batch) * num_heads + head) * grid_parts;
    const float *sums = reinterpret_cast<const float *>(out_tmp) + off;
    const float *maxs = reinterpret_cast<const float *>(out_tmp + pa::core::kMaxTmpOffset) + off;
    float lmax = -INFINITY;
    for (int i = tid; i < np; i += 256)
        lmax = MAX_T(lmax, maxs[i]);
    for (int mask = 32; mask > 0; mask >>= 1)
        lmax = MAX_T(lmax, __shfl_xor(lmax, mask));
    if (lane == 0)
        scalars[warp] = lmax;
    __syncthreads();
    const float gmax = MAX_T(MAX_T(scalars[0], scalars[1]), MAX_T(scalars[2], scalars[3]));
    float lsum = 0.0f;
    for (int i = tid; i < np; i += 256)
    {
        const float s = sums[i];
        const float w = s > 0.0f ? s * __builtin_amdgcn_exp2f(maxs[i] - gmax) : 0.0f;
        weight[i] = w;
        lsum += w;
    }
    for (int mask = 32; mask > 0; mask >>= 1)
        lsum += __shfl_xor(lsum, mask);
    __syncthreads();
    if (lane == 0)
        scalars[4 + warp] = lsum;
    __syncthreads();
    const float inv = __fdividef(1.0f, (scalars[4] + scalars[5]) + (scalars[6] + scalars[7]) + 1e-6f);
    constexpr int V = D % 128 == 0 ? D / 64 : 1;
    using sv = __attribute__((__vector_size__(V * sizeof(scalar_t)))) scalar_t;
#pragma unroll
    for (int tile = 0; tile < D / (64 * V); ++tile)
    {
        const int column = tile * 64 * V + lane * V;
        const scalar_t *src = out_tmp + pa::core::kOutTmpOffset + off * D + column;
        float acc[V];
#pragma unroll
        for (int i = 0; i < V; ++i)
            acc[i] = 0.0f;
        int j = warp;
        for (; j + 12 < np; j += 16)
        {
            sv x0 = *reinterpret_cast<const sv *>(src + j * D);
            sv x1 = *reinterpret_cast<const sv *>(src + (j + 4) * D);
            sv x2 = *reinterpret_cast<const sv *>(src + (j + 8) * D);
            sv x3 = *reinterpret_cast<const sv *>(src + (j + 12) * D);
            const float w0 = weight[j], w1 = weight[j + 4], w2 = weight[j + 8], w3 = weight[j + 12];
#pragma unroll
            for (int i = 0; i < V; ++i)
                acc[i] += (combine_to_float(x0[i]) * w0 + combine_to_float(x1[i]) * w1) +
                          (combine_to_float(x2[i]) * w2 + combine_to_float(x3[i]) * w3);
        }
        for (; j < np; j += 4)
        {
            sv x = *reinterpret_cast<const sv *>(src + j * D);
#pragma unroll
            for (int i = 0; i < V; ++i)
                acc[i] += combine_to_float(x[i]) * weight[j];
        }
#pragma unroll
        for (int i = 0; i < V; ++i)
            partial[warp * D + column + i] = acc[i];
        __syncthreads();
        if (warp == 0)
        {
            sv o;
#pragma unroll
            for (int i = 0; i < V; ++i)
            {
                const int col = column + i;
                scalar_t t;
                from_float(t, ((partial[col] + partial[D + col]) + (partial[2 * D + col] + partial[3 * D + col])) * inv);
                o[i] = t;
            }
            *reinterpret_cast<sv *>(out + (static_cast<int64_t>(batch) * num_heads + head) * D + column) = o;
        }
        if constexpr (D / (64 * V) > 1)
            __syncthreads();
    }
}

template <typename scalar_t, int D, bool WIDE>
__device__ __forceinline__ void chunk_combine_column_waves_body(scalar_t *__restrict__ out,
                                                                const scalar_t *__restrict__ out_tmp,
                                                                int batch,
                                                                int head,
                                                                int num_heads,
                                                                int grid_parts,
                                                                int np)
{
    const int lane = threadIdx.x & 63, warp = threadIdx.x >> 6;
    const int64_t off = (static_cast<int64_t>(batch) * num_heads + head) * grid_parts;
    const float *sums = reinterpret_cast<const float *>(out_tmp) + off;
    const float *maxs = reinterpret_cast<const float *>(out_tmp + pa::core::kMaxTmpOffset) + off;
    const float mx = lane < np ? maxs[lane] : -INFINITY;
    const float s = lane < np ? sums[lane] : 0.0f;
    float mx1 = -INFINITY, s1 = 0.0f;
    if constexpr (WIDE)
    {
        mx1 = lane + 64 < np ? maxs[lane + 64] : -INFINITY;
        s1 = lane + 64 < np ? sums[lane + 64] : 0.0f;
    }
    float M = WIDE ? MAX_T(mx, mx1) : mx;
    for (int mask = 32; mask; mask >>= 1)
        M = MAX_T(M, __shfl_xor(M, mask));
    const float w = s > 0.f ? s * __builtin_amdgcn_exp2f(mx - M) : 0.f;
    float w1 = 0.f;
    if constexpr (WIDE)
        w1 = s1 > 0.f ? s1 * __builtin_amdgcn_exp2f(mx1 - M) : 0.f;
    float L = WIDE ? w + w1 : w;
    for (int mask = 32; mask; mask >>= 1)
        L += __shfl_xor(L, mask);
    const float inv = __fdividef(1.f, L + 1e-6f);
    constexpr int V = D / 64;
    using sv = __attribute__((__vector_size__(V * sizeof(scalar_t)))) scalar_t;
    const int col = warp * (D / 4) + (lane & 15) * V, part_lane = lane >> 4;
    const scalar_t *src = out_tmp + pa::core::kOutTmpOffset + off * D + col;
    float acc[V] = {};
    for (int j = 0; j < np; j += 16)
    {
        sv x[4];
#pragma unroll
        for (int u = 0; u < 4; ++u)
            x[u] = *reinterpret_cast<const sv *>(src + MIN_T(j + 4 * u + part_lane, np - 1) * D);
#pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            const int p = j + 4 * u + part_lane;
            const float low = __shfl(w, p & 63);
            float raw = low;
            if constexpr (WIDE)
            {
                const float high = __shfl(w1, p & 63);
                raw = p < 64 ? low : high;
            }
            const float wi = p < np ? raw : 0.f;
#pragma unroll
            for (int e = 0; e < V; ++e)
                acc[e] += combine_to_float(x[u][e]) * wi;
        }
    }
    sv o;
#pragma unroll
    for (int e = 0; e < V; ++e)
    {
        float sum = acc[e];
        sum += __shfl_xor(sum, 16);
        sum += __shfl_xor(sum, 32);
        scalar_t v;
        from_float(v, sum * inv);
        o[e] = v;
    }
    if (part_lane == 0)
        *reinterpret_cast<sv *>(out + (static_cast<int64_t>(batch) * num_heads + head) * D + col) = o;
}

} // namespace direct
} // namespace pa

#endif // PAGED_ATTENTION_DIRECT_CHUNK_COMBINE_H
