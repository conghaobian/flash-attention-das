// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_CORE_INTRINSICS_H
#define PAGED_ATTENTION_CORE_INTRINSICS_H

#include "types.h"

// Global memory async loads (no wait)
template <typename scalarx8_t>
static __device__ __forceinline__ void inline_global_load_dwordx4_no_wait(scalarx8_t &data, const uint64_t *addr)
{
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("global_load_dwordx4 %0 %1 off\n" : "=v"(data) : "v"(addr));
    __builtin_amdgcn_sched_barrier(0);
}

template <typename scalarx4_t>
static __device__ __forceinline__ void inline_global_load_dwordx2_no_wait(scalarx4_t &data, const uint64_t *addr)
{
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("global_load_dwordx2 %0 %1 off\n" : "=v"(data) : "v"(addr));
    __builtin_amdgcn_sched_barrier(0);
}

template <typename scalarx2_t>
static __device__ __forceinline__ void inline_global_load_dword_no_wait(scalarx2_t &data, const uint64_t *addr)
{
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("global_load_dword %0 %1 off\n" : "=v"(data) : "v"(addr));
    __builtin_amdgcn_sched_barrier(0);
}

static __device__ __forceinline__ void inline_wait_vmcnt(const int wait_count = 0)
{
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(wait_count));
    __builtin_amdgcn_sched_barrier(0);
}

// For blocks that exchange data through LDS only: avoids waiting on outstanding
// vector memory accesses (prefetched K/V or global stores already issued).
__device__ __forceinline__ void lds_barrier()
{
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

template <typename T>
static __forceinline__ __device__ T __shfl_xor_tmp(T x, const int lane_mask)
{
    int lane_id = threadIdx.x & 63;
    int index = (lane_id ^ lane_mask) << 2;
    int res = __builtin_amdgcn_ds_bpermute(index, *(int *)&x);
    return *(T *)&res;
}

template <typename T>
static __forceinline__ __device__ T __shfl_swap16(T x)
{
    int result = __builtin_amdgcn_ds_swizzle(*(int *)&x, 0x401F);
    return *(T *)&result;
}

template <typename scalarx4_t, bool is_half>
static __forceinline__ __device__ void
builtin_amdgcn_mmac(const scalarx4_t &reg_a, const scalarx4_t &reg_b, float4_t &reg_c)
{
    if constexpr (is_half)
    {
        reg_c = __builtin_hcu_mmac_f32_16x16x16_f16(reg_a, reg_b, reg_c);
    }
    else
    {
        reg_c = __builtin_hcu_mmac_f32_16x16x16_bf16(*(v4bh *)&reg_a, *(v4bh *)&reg_b, reg_c);
    }
}

// Unified raw buffer load intrinsics (shared across gfx92a / gfx936 / gfx938).
using buffer_rsrc_t = int __attribute__((ext_vector_type(4)));

#if !defined(__HIP_DEVICE_COMPILE__) || \
    defined(__gfx92a__) || defined(__gfx936__) || defined(__gfx938__)
__device__ typename pa::core::dword_vec<4>::type
raw_buffer_load_b128(buffer_rsrc_t rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v4i32");
__device__ typename pa::core::dword_vec<3>::type
raw_buffer_load_b96(buffer_rsrc_t rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v3i32");
__device__ typename pa::core::dword_vec<2>::type
raw_buffer_load_b64(buffer_rsrc_t rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v2i32");
__device__ uint32_t raw_buffer_load_b32(buffer_rsrc_t rsrc,
                                        int voffset,
                                        int soffset,
                                        int aux) __asm("llvm.amdgcn.raw.buffer.load.i32");

template <int NW>
__device__ __forceinline__ typename pa::core::dword_vec<NW>::type
raw_buffer_load_dwords(buffer_rsrc_t rsrc, int voffset, int soffset)
{
    if constexpr (NW == 4)
        return raw_buffer_load_b128(rsrc, voffset, soffset, 0);
    else if constexpr (NW == 3)
        return raw_buffer_load_b96(rsrc, voffset, soffset, 0);
    else if constexpr (NW == 2)
        return raw_buffer_load_b64(rsrc, voffset, soffset, 0);
    else
        return raw_buffer_load_b32(rsrc, voffset, soffset, 0);
}
#endif

__device__ __forceinline__ buffer_rsrc_t make_page_rsrc(const uint8_t *page)
{
    const uint64_t addr = reinterpret_cast<uint64_t>(page);
    buffer_rsrc_t rsrc;
    rsrc[0] = static_cast<int>(addr & 0xffffffffu);
    rsrc[1] = static_cast<int>(addr >> 32);  // stride = 0
    rsrc[2] = static_cast<int>(0x80000000u); // num_records
    rsrc[3] = 0x00020000;                    // 32-bit data format
    return rsrc;
}

namespace pa
{
namespace core
{

// Unswizzle mapping for matrix_load_64x32_b8 -> 2 KB LDS layout.
// Isolates the gfx92a vs gfx938 hardware layout difference so generic PV GEMM
// headers do not need to include arch-specific directories.
struct MatrixLoad64x32Swizzle
{
    __device__ __forceinline__ static int lds_offset(int row, int column)
    {
#if defined(__gfx92a__)
        const int lds_row = row ^ ((row >> 3) & 1);
        const int lds_column = column ^ (((row >> 1) & 3) << 4);
#else
        const int lds_row = row;
        const int lds_column = column ^ ((row & 2) << 4);
#endif
        return lds_row * 64 + lds_column;
    }

    static constexpr bool requires_2kb_alignment()
    {
#if defined(__gfx92a__)
        return true;
#else
        return false;
#endif
    }
};

} // namespace core
} // namespace pa

#endif // PAGED_ATTENTION_CORE_INTRINSICS_H
