// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_DIRECT_SOFTMAX_H
#define PAGED_ATTENTION_DIRECT_SOFTMAX_H

#include "../core/intrinsics.h"
#include "../core/types.h"

namespace pa
{
namespace direct
{

constexpr float DIRECT_SOFTMAX_RESCALE_LOG2 = 8.0f;

// Preserve the subtraction before multiplication. Under -ffast-math the compiler
// may fuse (a - b) * scale into an FMA; equal -FLT_MAX sentinels then leave a
// large rounding residual and exp2 can overflow.
__device__ __forceinline__ float direct_exp_difference(float a, float b, float scale)
{
    float difference;
    asm("v_sub_f32 %0, %1, %2" : "=v"(difference) : "v"(a), "v"(b));
    return __builtin_amdgcn_exp2f(difference * scale);
}

// FAST (row-split main loop): row maximum via v_max_f32, exp2 argument via fma.
template <int Mloop, int HEAD_SIZE_V, int NT, bool FAST = false>
__device__ __forceinline__ void direct_softmax(float4_t s_reg[Mloop][NT],
                                               float scores_max[Mloop],
                                               float scores_sum[Mloop],
                                               float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                               float scale_log2,
                                               bool first_page)
{
    auto vmax = [](float a, float b) {
        if constexpr (FAST)
            return __builtin_fmaxf(a, b);
        else
            return MAX_T(a, b);
    };
    float row_max[Mloop];
    bool rescale = false;
#pragma unroll
    for (int m = 0; m < Mloop; ++m)
    {
        float4_t partial = s_reg[m][0];
#pragma unroll
        for (int i = 1; i < NT; ++i)
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                partial[j] = vmax(partial[j], (s_reg[m][i])[j]);
        }
        float value = vmax(vmax(partial[0], partial[1]), vmax(partial[2], partial[3]));
        value = vmax(value, __shfl_xor_tmp(value, 32));
        value = vmax(value, __shfl_swap16(value));
        row_max[m] = vmax(value, scores_max[m]);
        rescale |= (row_max[m] - scores_max[m]) * scale_log2 > DIRECT_SOFTMAX_RESCALE_LOG2;
    }
    if (__any(rescale))
    {
#pragma unroll
        for (int m = 0; m < Mloop; ++m)
        {
            const float factor = direct_exp_difference(scores_max[m], row_max[m], scale_log2);
            scores_sum[m] *= factor;
            if (!first_page)
            {
#pragma unroll
                for (int i = 0; i < HEAD_SIZE_V / 16; ++i)
                    acc_o[m][i] *= factor;
            }
            scores_max[m] = row_max[m];
        }
    }
#pragma unroll
    for (int m = 0; m < Mloop; ++m)
    {
        const float max_scaled = scores_max[m] * scale_log2;
        float4_t sum = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < NT; ++i)
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                if constexpr (FAST)
                    (s_reg[m][i])[j] =
                        __builtin_amdgcn_exp2f(__builtin_fmaf((s_reg[m][i])[j], scale_log2, -max_scaled));
                else
                    (s_reg[m][i])[j] = __builtin_amdgcn_exp2f((s_reg[m][i])[j] * scale_log2 - max_scaled);
            }
            sum += s_reg[m][i];
        }
        scores_sum[m] += (sum[0] + sum[1]) + (sum[2] + sum[3]);
    }
}

template <int Mloop>
__device__ __forceinline__ void direct_softmax_finish(float scores_sum[Mloop])
{
#pragma unroll
    for (int m = 0; m < Mloop; ++m)
    {
        scores_sum[m] += __shfl_xor_tmp(scores_sum[m], 32);
        scores_sum[m] += __shfl_swap16(scores_sum[m]);
    }
}

} // namespace direct
} // namespace pa

#endif // PAGED_ATTENTION_DIRECT_SOFTMAX_H
