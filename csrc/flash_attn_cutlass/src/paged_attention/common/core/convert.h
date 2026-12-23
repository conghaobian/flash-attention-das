// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_CORE_CONVERT_H
#define PAGED_ATTENTION_CORE_CONVERT_H

#include "arch_caps.h"
#include "types.h"

template <typename scalar_t>
static __device__ __forceinline__ scalar_t from_float(float f)
{
    scalar_t out;
    if constexpr (std::is_same<scalar_t, _Float16>::value || std::is_same<scalar_t, float>::value)
    {
        out = f;
    }
    else
    {
        uint32_t u = *(uint32_t *)(&f);
        u += 0x8000;
        out = u >> 16;
    }
    return out;
}

template <typename scalarx8_t, typename scalar_t, bool is_e4m3>
static __forceinline__ __device__ scalarx8_t decode_fp8x8_to_b16x8(const uint8x8_t &raw)
{
    scalarx8_t out;
    for (int i = 0; i < 8; i++)
    {
        out[i] = uint82half<scalar_t, is_e4m3>(raw[i]);
    }
    return out;
}

template <typename scalarx4_t, typename scalar_t, bool is_e4m3>
static __forceinline__ __device__ scalarx4_t decode_fp8x4_to_b16x4(const uint8x4_t &raw)
{
    scalarx4_t out;
    for (int i = 0; i < 4; i++)
    {
        out[i] = uint82half<scalar_t, is_e4m3>(raw[i]);
    }
    return out;
}

// E4M3FN has signed zero, subnormals and a NaN at magnitude 0x7f.
// The legacy software conversion does not cover these values on gfx936.
template <typename scalar_t, bool is_e4m3>
static __forceinline__ __device__ scalar_t pa_decode_fp8_to_b16(uint8_t raw)
{
    if constexpr (is_e4m3)
    {
#if PA_ARCH_HAS_NATIVE_FP8
        const float value = __builtin_hcu_cvt_f32_fp8(raw, false, 0, 0);
#else
        const int exponent = (raw >> 3) & 15;
        const int mantissa = raw & 7;
        float value;
        if ((raw & 0x7f) == 0x7f)
        {
            value = __builtin_bit_cast(float, uint32_t(0x7fc00000));
        }
        else if (exponent == 0)
        {
            value = float(mantissa) * (1.0f / 512.0f);
        }
        else
        {
            value = __builtin_bit_cast(float, uint32_t(exponent + 120) << 23) * (1.0f + float(mantissa) * 0.125f);
        }
        if (raw & 0x80)
            value = -value;
#endif
        return from_float<scalar_t>(value);
    }
    else
    {
        return uint82half<scalar_t, false>(raw);
    }
}

template <typename scalarx4_t, bool is_query_fp16>
__device__ __forceinline__ scalarx4_t decode_e5m2x4_b16(uint32_t raw)
{
    using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
    using half2_v = _Float16 __attribute__((ext_vector_type(2)));
    const uint32_t h01 = __builtin_amdgcn_perm(raw, raw, 0x010C000Cu);
    const uint32_t h23 = __builtin_amdgcn_perm(raw, raw, 0x030C020Cu);
    if constexpr (is_query_fp16)
    {
        return __builtin_bit_cast(scalarx4_t, (u32x2){h01, h23});
    }
    else
    {
        const half2_v a = __builtin_bit_cast(half2_v, h01);
        const half2_v b = __builtin_bit_cast(half2_v, h23);
        const uint32_t p01 = __builtin_amdgcn_perm(
            __builtin_bit_cast(uint32_t, (float)a[1]), __builtin_bit_cast(uint32_t, (float)a[0]), 0x07060302u);
        const uint32_t p23 = __builtin_amdgcn_perm(
            __builtin_bit_cast(uint32_t, (float)b[1]), __builtin_bit_cast(uint32_t, (float)b[0]), 0x07060302u);
        return __builtin_bit_cast(scalarx4_t, (u32x2){p01, p23});
    }
}

// Workaround for --save-temps dropping op_sel on v_fma_mix_f32 on gfx938 (and
// matching behavior on gfx936 combine paths): emit an explicit v_cvt_f32_f16.
template <typename T>
__device__ __forceinline__ float combine_parallel_to_float(T x)
{
#if PA_ARCH_NEEDS_F16_CVT_WORKAROUND
    if constexpr (std::is_same<T, _Float16>::value)
    {
        float f;
        asm("v_cvt_f32_f16 %0, %1" : "=v"(f) : "v"(x));
        return f;
    }
#endif
    return to_float(x);
}

template <typename T>
__device__ __forceinline__ float combine_to_float(T x)
{
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (std::is_same<T, _Float16>::value)
    {
        float f;
        asm("v_cvt_f32_f16 %0, %1" : "=v"(f) : "v"(x));
        return f;
    }
#endif
    return to_float(x);
}

#endif // PAGED_ATTENTION_CORE_CONVERT_H
