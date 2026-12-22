// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX938_COMBINE_H
#define PAGED_ATTENTION_GFX938_COMBINE_H

#include "../../common/direct/chunk_combine.h"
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
template <typename scalar_t, int D>
__global__ __launch_bounds__(256) void pa_bhsd_fp8_combine(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ out_tmp, const int* __restrict__ seq_lens,
    int grid_parts, int one_wave_parts, int num_heads, int min_chunks)
{
    __shared__ float weight[1024];
    __shared__ float partial[4 * D];
    __shared__ float scalars[8];
    const int head = blockIdx.x, b = blockIdx.y;
    const int valid = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    const int np = valid_partitions(DIVIDE_ROUND_UP(valid, CHUNK), grid_parts, one_wave_parts, min_chunks);
    if (np == 1) return;
    pa::direct::chunk_combine_body<scalar_t, D>(
        out, out_tmp, b, head, num_heads, grid_parts, np, weight, partial, scalars);
}

template <typename scalar_t, int D>
__global__ __launch_bounds__(256) void pa_bhsd_fp8_dynamic_combine(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ out_tmp, const int* __restrict__ seq_lens,
    int grid_parts, int one_wave_parts, int num_heads, int min_chunks)
{
    __shared__ float weight[1024];
    __shared__ float partial[4 * D];
    __shared__ float scalars[8];
    const int head = blockIdx.x, b = blockIdx.y;
    const int valid = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    const int cap = valid >= 32768 ? grid_parts : one_wave_parts;
    const int np = valid_partitions(DIVIDE_ROUND_UP(valid, CHUNK), cap, cap, min_chunks);
    if (np == 1) return;
    pa::direct::chunk_combine_body<scalar_t, D>(
        out, out_tmp, b, head, num_heads, grid_parts, np, weight, partial, scalars);
}

template <typename scalar_t, int D, bool DYNAMIC = false>
__global__ __launch_bounds__(256) void pa_bhsd_fp8_combine_column_waves(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ out_tmp, const int* __restrict__ seq_lens,
    int grid_parts, int one_wave_parts, int num_heads, int min_chunks)
{
    const int head = blockIdx.x, b = blockIdx.y;
    const int valid = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    const int cap = DYNAMIC ? (valid >= 32768 ? grid_parts : one_wave_parts) : grid_parts;
    const int one = DYNAMIC ? cap : one_wave_parts;
    const int np = valid_partitions(DIVIDE_ROUND_UP(valid, CHUNK), cap, one, min_chunks);
    if (np == 1) return;
    pa::direct::chunk_combine_column_waves_body<scalar_t, D, false>(
        out, out_tmp, b, head, num_heads, grid_parts, np);
}

template <typename scalar_t, int D, bool DYNAMIC = false>
__global__ __launch_bounds__(256) void pa_bhsd_fp8_combine_column_waves128(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ out_tmp, const int* __restrict__ seq_lens,
    int grid_parts, int one_wave_parts, int num_heads, int min_chunks)
{
    const int head = blockIdx.x, b = blockIdx.y;
    const int valid = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    const int cap = DYNAMIC ? (valid >= 32768 ? grid_parts : one_wave_parts) : grid_parts;
    const int one = DYNAMIC ? cap : one_wave_parts;
    const int np = valid_partitions(DIVIDE_ROUND_UP(valid, CHUNK), cap, one, min_chunks);
    if (np == 1) return;
    pa::direct::chunk_combine_column_waves_body<scalar_t, D, true>(
        out, out_tmp, b, head, num_heads, grid_parts, np);
}

} // namespace bhsd

namespace bshd
{
template <typename scalar_t, int D>
__global__ __launch_bounds__(256) void pa_fp8_combine(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ out_tmp, const int* __restrict__ seq_lens,
    int grid_parts, int one_wave_parts, int num_heads, int min_chunks)
{
    __shared__ float weight[1024];
    __shared__ float partial[4 * D];
    __shared__ float scalars[8];
    const int head = blockIdx.x, b = blockIdx.y;
    const int valid = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    const int np = valid_partitions(DIVIDE_ROUND_UP(valid, CHUNK), grid_parts, one_wave_parts, min_chunks);
    if (np == 1) return;
    pa::direct::chunk_combine_body<scalar_t, D>(
        out, out_tmp, b, head, num_heads, grid_parts, np, weight, partial, scalars);
}

template <typename scalar_t, int D, bool DYNAMIC = false>
__global__ __launch_bounds__(256) void pa_fp8_combine_cw(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ out_tmp, const int* __restrict__ seq_lens,
    int grid_parts, int one_wave_parts, int num_heads, int min_chunks)
{
    const int head = blockIdx.x, b = blockIdx.y;
    const int valid = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    const int cap = DYNAMIC ? (valid >= 32768 ? grid_parts : one_wave_parts) : grid_parts;
    const int one = DYNAMIC ? cap : one_wave_parts;
    const int np = valid_partitions(DIVIDE_ROUND_UP(valid, CHUNK), cap, one, min_chunks);
    if (np == 1) return;
    pa::direct::chunk_combine_column_waves_body<scalar_t, D, false>(
        out, out_tmp, b, head, num_heads, grid_parts, np);
}

template <typename scalar_t, int D, bool DYNAMIC = false>
__global__ __launch_bounds__(256) void pa_fp8_combine_cw128(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ out_tmp, const int* __restrict__ seq_lens,
    int grid_parts, int one_wave_parts, int num_heads, int min_chunks)
{
    const int head = blockIdx.x, b = blockIdx.y;
    const int valid = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    const int cap = DYNAMIC ? (valid >= 32768 ? grid_parts : one_wave_parts) : grid_parts;
    const int one = DYNAMIC ? cap : one_wave_parts;
    const int np = valid_partitions(DIVIDE_ROUND_UP(valid, CHUNK), cap, one, min_chunks);
    if (np == 1) return;
    pa::direct::chunk_combine_column_waves_body<scalar_t, D, true>(
        out, out_tmp, b, head, num_heads, grid_parts, np);
}


// ---------------------------------------------------------------------------
} // namespace bshd

} // namespace gfx938
} // namespace arch
} // namespace pa
#endif // !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)

#endif // PAGED_ATTENTION_GFX938_COMBINE_H