// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_OPT_CUSTOM_PV_HOOK_H
#define PAGED_ATTENTION_OPT_CUSTOM_PV_HOOK_H

// Isolated bridge for the optional gfx936 custom-layout E5M2 PV fast path.
// Keeps kernel template symbol identity identical across host and every device
// arch pass while avoiding any arch header include when PA_ENABLE_GFX936 == 0.

#ifndef PA_ENABLE_GFX936
#define PA_ENABLE_GFX936 1
#endif

#include "../../common/core/config.h"
#include "../../common/core/types.h"

#if PA_ENABLE_GFX936
#include "../arch_gfx936/custom_pv.h"
#endif

namespace pa
{
namespace opt
{

struct CustomE5m2PvHook
{
    static constexpr bool enabled = true;
    template <typename T, int Mloop, int HEAD_SIZE_V>
    __device__ __forceinline__ static void run(const uint8_t *v,
                                               float4_t scores[Mloop][4],
                                               float4_t out[Mloop][HEAD_SIZE_V / 16],
                                               int page,
                                               int length)
    {
#if PA_ENABLE_GFX936 && defined(__gfx936__)
        pa::arch::gfx936::custom::PvE5m2Hook::template run<T, Mloop, HEAD_SIZE_V>(v, scores, out, page, length);
#else
        (void)v;
        (void)scores;
        (void)out;
        (void)page;
        (void)length;
#endif
    }
};

} // namespace opt
} // namespace pa

#endif // PAGED_ATTENTION_OPT_CUSTOM_PV_HOOK_H
