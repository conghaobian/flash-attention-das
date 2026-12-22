// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX938_POLICY_H
#define PAGED_ATTENTION_GFX938_POLICY_H

#include "../../common/core/convert.h"
#include "../../common/core/intrinsics.h"
#include "../../common/core/params.h"
#include "../../common/direct/policy.h"

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
namespace pa
{
namespace arch
{
namespace gfx938
{

using pa::direct::DefaultScale;
using pa::direct::direct_operands_aligned;
using rsrc_t = buffer_rsrc_t;
using dwords4_t = pa::core::dword_vec<4>::type;
using dwords2_t = pa::core::dword_vec<2>::type;

__device__ __forceinline__ dwords4_t buffer_load128(rsrc_t r, int v, int s, int a) { return raw_buffer_load_b128(r, v, s, a); }
__device__ __forceinline__ uint32_t buffer_load32(rsrc_t r, int v, int s, int a) { return raw_buffer_load_b32(r, v, s, a); }
__device__ __forceinline__ dwords2_t buffer_load64(rsrc_t r, int v, int s, int a) { return raw_buffer_load_b64(r, v, s, a); }

constexpr int CHUNK = 32;
constexpr int V_TILE_BYTES = 32 * 64;
constexpr int LAUNCH_STAGES = 2;

__device__ __forceinline__ rsrc_t make_rsrc(const uint8_t *base, int bytes)
{
    const uint64_t a = reinterpret_cast<uint64_t>(base);
    return {static_cast<int>(a), static_cast<int>(a >> 32), bytes, 0x00020000};
}

__device__ __forceinline__ uint8x16_t load16(rsrc_t r, int voff, int soff)
{
    return __builtin_bit_cast(uint8x16_t, buffer_load128(r, voff, soff, 0));
}

__host__ __device__ constexpr bool q_in_lds(int d, int mw) { return d * mw > 256; }
__host__ __device__ constexpr int q_lds_stride(int d) { return d + 16; }
__host__ __device__ constexpr int red_cols(int waves, int d) { return (waves == 4 && d % 128 == 0) ? 128 : 64; }

__host__ __device__ constexpr int lds_bytes(int waves, int stage, int mw, int d, bool compact = false)
{
    const int main = waves * stage * V_TILE_BYTES + (q_in_lds(d, mw) ? 16 * mw * q_lds_stride(d) : 0);
    const int red = 2 * waves * 16 * mw * static_cast<int>(sizeof(float)) + 64 +
                    (compact ? waves * 16 * (d + 4) * static_cast<int>(sizeof(uint16_t))
                             : waves * 16 * (red_cols(waves, d) + 4) * static_cast<int>(sizeof(float)));
    return main > red ? main : red;
}

__host__ __device__ constexpr int main_lds_bytes(int d, int mw, int s)
{
    return s * LAUNCH_STAGES * V_TILE_BYTES + (q_in_lds(d, mw) ? 16 * mw * q_lds_stride(d) : 0);
}

__device__ __forceinline__ int valid_partitions(int chunks, int grid_parts, int one_wave_parts, int min_chunks)
{
    if (chunks <= min_chunks)
        return 1;
    const int capped = MIN_T(grid_parts, DIVIDE_ROUND_UP(chunks, min_chunks));
    return capped <= one_wave_parts ? capped : MAX_T(1, capped);
}

} // namespace gfx938
} // namespace arch
} // namespace pa
#endif // !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)

#endif // PAGED_ATTENTION_GFX938_POLICY_H