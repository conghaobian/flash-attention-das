// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX92A_LAUNCH_H
#define PAGED_ATTENTION_GFX92A_LAUNCH_H

#include "../../common/core/config.h"
#include "../../common/core/params.h"
#include "../../common/direct/policy.h"
#include "../../common/funcs_declare.h"
#include "../../common/structs.h"
#include "kernel.h"

#include <type_traits>

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__)
namespace pa
{
namespace arch
{
namespace gfx92a
{

template <typename scalar_t, int DV, typename Policy>
inline void launch_direct_combine(const Paged_attention_kernel_params &p,
                                  cudaStream_t stream,
                                  int rowsplit_budget = 0)
{
    if (p.balanced_seq_len_tile <= 1)
        return;
    const int smem = direct::DirectCombineShape<scalar_t, DV>::smem_bytes(p.balanced_seq_len_tile);
    direct::paged_attention_combine_direct<scalar_t, DV, Policy>
        <<<dim3(p.num_heads, p.batch), 256, smem, stream>>>(
            static_cast<scalar_t *>(p.out),
            static_cast<const scalar_t *>(p.out_tmp),
            p.seq_lens,
            p.balanced_seq_len_tile,
            p.num_heads,
            rowsplit_budget);
}

template <typename C, int KV_DTYPE>
inline bool launch_rowsplit(Paged_attention_kernel_params p,
                            const pa::ArchLaunchContext &ctx,
                            cudaStream_t stream)
{
    if (!C::eligible(p))
        return false;
    const int budget = C::partition_budget(ctx.num_cus, p.batch, p.num_kv_heads);
    if (!pa::direct::workspace_fits(p, ctx, budget, C::HEAD_SIZE))
        return false;
    p.balanced_seq_len_tile = budget;
    const dim3 grid(p.num_kv_heads, budget, p.batch);
    if (DefaultScale<C::HEAD_SIZE>::matches(p))
        rowsplit::kernel<C, KV_DTYPE, true><<<grid, 256, C::RING_BYTES, stream>>>(p, budget);
    else
        rowsplit::kernel<C, KV_DTYPE, false><<<grid, 256, C::RING_BYTES, stream>>>(p, budget);
    launch_direct_combine<uint16_t, C::HEAD_SIZE, rowsplit::DedicatedPolicy<C>>(p, stream, budget);
    if (ctx.used_partitions != nullptr)
        *ctx.used_partitions = budget;
    return true;
}

template <typename scalar_t,
          typename cache_t,
          bool is_e4m3,
          int HEAD_SIZE,
          int HEAD_SIZE_V,
          int REUSE_KV_TIMES,
          int LAYOUT>
inline bool launch_direct(const Paged_attention_kernel_params &params,
                          const pa::ArchLaunchContext &ctx,
                          cudaStream_t stream)
{
    constexpr int D = HEAD_SIZE;
    constexpr int DV = HEAD_SIZE_V;
    constexpr int REUSE = REUSE_KV_TIMES;
    constexpr int KV_DTYPE = std::is_same<cache_t, uint8_t>::value
        ? (is_e4m3 ? PA_DTYPE_E4M3 : PA_DTYPE_E5M2)
        : (std::is_same<cache_t, uint16_t>::value ? PA_DTYPE_BF16 : PA_DTYPE_FP16);

    using Policy = DirectPolicy<D, DV, REUSE, KV_DTYPE>;
    if constexpr (Policy::enabled && sizeof(scalar_t) == 2 &&
                  (sizeof(cache_t) == 1 || std::is_same<scalar_t, cache_t>::value) &&
                  (LAYOUT == PA_LAYOUT_BHSD || LAYOUT == PA_LAYOUT_BSHD))
    {
        Paged_attention_kernel_params p = params;
        if (!Policy::can_use(p.num_heads / p.num_kv_heads))
            return false;
        p.balanced_seq_len_tile = Policy::partition_budget(ctx.num_cus, p.batch, p.num_kv_heads);
        if (!pa::direct::workspace_fits(p, ctx, p.balanced_seq_len_tile, DV))
            return false;

        constexpr int Q_BYTES = Policy::q_tile * (D + 8) * sizeof(scalar_t);
        constexpr int SMEM = direct::DirectEpilogueShape<Policy::mloop, DV, 4>::smem_bytes(Q_BYTES, Policy::q_tile);

        // E5M2 and E4M3 share the BHSD row/length specialization boundaries.
        if constexpr (LAYOUT == PA_LAYOUT_BHSD &&
                      (KV_DTYPE == PA_DTYPE_E5M2 || KV_DTYPE == PA_DTYPE_E4M3) &&
                      std::is_same<scalar_t, uint16_t>::value && std::is_same<cache_t, uint8_t>::value)
        {
            if constexpr (REUSE > 32)
            {
                using C = rowsplit::Config<D, REUSE,
                    D == 128 ? rowsplit::Mode::D128High : rowsplit::Mode::D256High>;
                if (launch_rowsplit<C, KV_DTYPE>(p, ctx, stream))
                    return true;
            }
            else if constexpr (D == 256 && REUSE > 16)
            {
                using C = rowsplit::Config<D, REUSE, rowsplit::Mode::D256Medium>;
                if (launch_rowsplit<C, KV_DTYPE>(p, ctx, stream))
                    return true;
            }
            else if constexpr (REUSE <= 16)
            {
                using C = rowsplit::Config<D, REUSE,
                    D == 128 ? rowsplit::Mode::D128Long : rowsplit::Mode::D256Long>;
                using MixedPolicy = rowsplit::LongPolicy<Policy, C>;
                const int long_budget = MixedPolicy::long_budget(p.balanced_seq_len_tile);
                if (C::eligible(p) && long_budget <= p.balanced_seq_len_tile)
                {
                    constexpr int MIXED_SMEM = SMEM > C::RING_BYTES ? SMEM : C::RING_BYTES;
                    const dim3 grid(p.num_kv_heads, p.balanced_seq_len_tile, p.batch);
                    if (DefaultScale<D>::matches(p))
                        paged_attention_long_kernel<D, KV_DTYPE, Policy, C, true>
                            <<<grid, 256, MIXED_SMEM, stream>>>(p, long_budget);
                    else
                        paged_attention_long_kernel<D, KV_DTYPE, Policy, C, false>
                            <<<grid, 256, MIXED_SMEM, stream>>>(p, long_budget);
                    launch_direct_combine<scalar_t, DV, MixedPolicy>(p, stream, long_budget);
                    if (ctx.used_partitions != nullptr)
                        *ctx.used_partitions = p.balanced_seq_len_tile;
                    return true;
                }
            }
        }
        const dim3 grid(p.num_kv_heads * Policy::num_q_tiles, p.balanced_seq_len_tile, p.batch);
        // The 48/64-row specializations for BSHD BF16/E5M2 at D256 add
        // scratch/spill, so the original branch is kept.
        constexpr bool USE_FEATURE_SPECIALIZATION =
            !(LAYOUT == PA_LAYOUT_BSHD && D == 256 && REUSE > 32 &&
              KV_DTYPE == PA_DTYPE_E5M2 && std::is_same<scalar_t, uint16_t>::value);
        // Default-scale BF16 D256/R64 uses the measured lower-spill variant.
        constexpr bool USE_DEFAULT_FEATURE_SPECIALIZATION = USE_FEATURE_SPECIALIZATION &&
            !(D == 256 && REUSE == 64 && KV_DTYPE == PA_DTYPE_BF16 &&
              std::is_same<scalar_t, uint16_t>::value);
        if (DefaultScale<D>::matches(p))
        {
            if (USE_DEFAULT_FEATURE_SPECIALIZATION && p.alibi_slopes == nullptr && p.s_aux_ptr == nullptr)
                paged_attention_direct_kernel<scalar_t, cache_t, D, DV, LAYOUT, KV_DTYPE, Policy, false, true>
                    <<<grid, 256, SMEM, stream>>>(p);
            else
                paged_attention_direct_kernel<scalar_t, cache_t, D, DV, LAYOUT, KV_DTYPE, Policy, true, true>
                    <<<grid, 256, SMEM, stream>>>(p);
        }
        else if (USE_FEATURE_SPECIALIZATION && p.alibi_slopes == nullptr && p.s_aux_ptr == nullptr)
            paged_attention_direct_kernel<scalar_t, cache_t, D, DV, LAYOUT, KV_DTYPE, Policy, false>
                <<<grid, 256, SMEM, stream>>>(p);
        else
            paged_attention_direct_kernel<scalar_t, cache_t, D, DV, LAYOUT, KV_DTYPE, Policy, true>
                <<<grid, 256, SMEM, stream>>>(p);
        launch_direct_combine<scalar_t, DV, Policy>(p, stream);
        if (ctx.used_partitions != nullptr)
            *ctx.used_partitions = p.balanced_seq_len_tile;
        return true;
    }
    return false;
}

} // namespace gfx92a
} // namespace arch
} // namespace pa
#endif // !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__)

namespace pa
{
namespace arch
{
namespace gfx92a
{

template <typename scalar_t, typename cache_t, bool is_e4m3, int HEAD_SIZE, int LAYOUT>
bool launch_entrypoint(Paged_attention_params &params, cudaStream_t stream)
{
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__)
    const Paged_attention_kernel_params p = to_arch_params(params);
    int used_parts = params.balanced_seq_len_tile;
    const pa::ArchLaunchContext ctx{params.num_cus, params.workspace_bytes, &used_parts};
    bool handled = false;
    REUSEKV_SWITCH(params.reuse_kv, [&] {
        if (!handled)
        {
            handled = launch_direct<scalar_t, cache_t, is_e4m3, HEAD_SIZE, HEAD_SIZE, REUSE_KV_TIMES, LAYOUT>(
                p, ctx, stream);
        }
    });
    if (handled)
        params.balanced_seq_len_tile = used_parts;
    return handled;
#else
    (void)params;
    (void)stream;
    return false;
#endif
}

} // namespace gfx92a
} // namespace arch
} // namespace pa

#endif // PAGED_ATTENTION_GFX92A_LAUNCH_H
