// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_SIMPLE_TYPES_H
#define PAGED_ATTENTION_SIMPLE_TYPES_H

#include "../../common/core/config.h"
#include "../../common/core/convert.h"
#include "../../common/core/intrinsics.h"
#include "../../common/core/partition.h"
#include "../../common/core/types.h"

#include <c10/util/Float8_e4m3fn.h>

namespace pa
{
namespace simple
{

using pa_simple::ceil_div;
using pa_simple::kPageSize;
using pa_simple::Window;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / WARP_SIZE;
constexpr int kStages = 2;
constexpr int kQueryPad = 16;
constexpr int kReducePad = 4;

// The first two regions contain float stats, while the last contains 16-bit
// partial outputs. Offsets below are in units of the 16-bit output type.
struct ScratchOffsets
{
    int64_t slots;
    __device__ int64_t maxima() const { return 2 * slots; }
    __device__ int64_t partials() const { return 4 * slots; }
};

template <int Layout, int QueryTiles>
__device__ __forceinline__ int token_stride_multiplier()
{
    // Only BSHD interleaves the KV heads between adjacent tokens.
    if constexpr (Layout == PA_LAYOUT_BSHD)
        return gridDim.x / QueryTiles;
    return 1;
}

// Keep c10::Float8_e4m3fn decoding bit-identical to the original simple path.
__device__ __forceinline__ float uint82float(uint8_t input)
{
    return float(c10::Float8_e4m3fn(input, c10::Float8_e4m3fn::from_bits()));
}

template <typename scalar_t, bool is_e4m3>
__forceinline__ __device__ scalar_t uint82half(const uint8_t &input)
{
    union uf16 { uint16_t as_bits; _Float16 as_value; };
    union uf32 { uint32_t as_bits; float as_value; };
    if constexpr (!is_e4m3)
    {
        uf16 u16;
        u16.as_bits = (uint16_t)input << 8;
        if constexpr (std::is_same<scalar_t, _Float16>::value)
            return u16.as_value;
        uf32 u32;
        u32.as_value = (float)u16.as_value;
        return u32.as_bits >> 16;
    }
    else
    {
        uf32 u32;
        u32.as_value = uint82float(input);
        if constexpr (std::is_same<scalar_t, _Float16>::value)
            return (_Float16)(u32.as_value);
        return (uint16_t)(u32.as_bits >> 16);
    }
}

template <typename scalarx8_t, typename scalar_t, bool is_e4m3>
__forceinline__ __device__ scalarx8_t decode_fp8x8_to_b16x8(const uint8x8_t &raw)
{
    scalarx8_t out;
    for (int i = 0; i < 8; i++)
        out[i] = uint82half<scalar_t, is_e4m3>(raw[i]);
    return out;
}

template <typename scalarx4_t, typename scalar_t, bool is_e4m3>
__forceinline__ __device__ scalarx4_t decode_fp8x4_to_b16x4(const uint8x4_t &raw)
{
    scalarx4_t out;
    for (int i = 0; i < 4; i++)
        out[i] = uint82half<scalar_t, is_e4m3>(raw[i]);
    return out;
}

} // namespace simple
} // namespace pa

#endif // PAGED_ATTENTION_SIMPLE_TYPES_H