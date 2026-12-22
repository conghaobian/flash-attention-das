// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_SIMPLE_LAUNCH_H
#define PAGED_ATTENTION_SIMPLE_LAUNCH_H

#include "../../common/funcs_declare.h"
#include "../../common/structs.h"
#include "combine.h"
#include "kernel.h"
#include "types.h"

#include <c10/cuda/CUDAException.h>

namespace pa
{
namespace simple
{

template <int Layout,
          typename Out,
          typename Query,
          typename Cache,
          bool NativeFp8,
          bool E4M3,
          int Dim,
          int ValueDim>
void launch_impl(const Paged_attention_params &a, cudaStream_t stream)
{
    const Window window{a.window_size_left, a.window_size_right};
    auto *out = static_cast<Out *>(a.out_ptr);
    auto *scratch = static_cast<Out *>(a.out_tmp);
    const auto *q = static_cast<const Query *>(a.query_ptr);
    const auto *k = static_cast<const Cache *>(a.key_cache_ptr);
    const auto *v = static_cast<const Cache *>(a.value_cache_ptr);
    const auto *alibi_slopes = static_cast<const float *>(a.alibi_slopes_ptr);
    const auto *sinks = static_cast<const Out *>(a.s_aux_ptr);

    REUSEKV_SWITCH(a.reuse_kv, [&] {
        constexpr int q_tiles = REUSE_KV_TIMES <= 32 ? 1 : 2;
        constexpr int q_rows = REUSE_KV_TIMES / q_tiles;
        constexpr int q_element_bytes = NativeFp8 ? 1 : sizeof(Out);
        constexpr int v_tile_bytes = 32 * 64;
        // Native token-major PV uses matrix loads into a 2 KB-aligned LDS tile on gfx92a.
        constexpr int v_lds_alignment = NativeFp8 && Layout != PA_LAYOUT_CUSTOM ? v_tile_bytes : 128;
        constexpr int q_lds = ceil_div(q_rows * (Dim + kQueryPad) * q_element_bytes, v_lds_alignment) *
                              v_lds_alignment;
        constexpr int v_lds = Layout == PA_LAYOUT_CUSTOM ? 0 : kWarps * v_tile_bytes;
        constexpr int reduce_lds = kWarps * 16 * (64 + kReducePad) * sizeof(float);
        constexpr int shared_bytes = q_lds + v_lds > reduce_lds ? q_lds + v_lds : reduce_lds;

        const dim3 grid(a.num_kv_heads * q_tiles, a.balanced_seq_len_tile, a.batch);
        paged_attention_simple_kernel<Layout, Out, Query, Cache, NativeFp8, E4M3, Dim, ValueDim,
                                      q_rows, q_tiles, q_lds, v_lds>
            <<<grid, kThreads, shared_bytes, stream>>>(out,
                                                      scratch,
                                                      q,
                                                      k,
                                                      v,
                                                      a.num_heads,
                                                      a.num_kv_heads,
                                                      a.block_tables_ptr,
                                                      a.seq_lens_ptr,
                                                      a.max_num_blocks_per_seq,
                                                      a.q_stride,
                                                      a.k_block_stride,
                                                      a.v_block_stride,
                                                      a.balanced_seq_len_tile,
                                                      a.mtp,
                                                      a.page_size,
                                                      window,
                                                      alibi_slopes,
                                                      sinks,
                                                      a.sink_per_head);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (a.balanced_seq_len_tile > 1)
    {
        const dim3 combine_grid(a.num_heads, a.batch);
        const int stats_bytes = 2 * a.balanced_seq_len_tile * sizeof(float);
        paged_attention_combine_opt<Out, ValueDim, WARP_SIZE, kPageSize>
            <<<combine_grid, WARP_SIZE, stats_bytes, stream>>>(
                out, scratch, a.seq_lens_ptr, a.balanced_seq_len_tile, a.num_heads, a.mtp, window);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

} // namespace simple
} // namespace pa

template <int Layout,
          typename Out,
          typename Query,
          typename Cache,
          bool NativeFp8,
          bool E4M3,
          int Dim,
          int ValueDim>
void paged_attention_simple_launcher(const Paged_attention_params &a, cudaStream_t stream)
{
    pa::simple::launch_impl<Layout, Out, Query, Cache, NativeFp8, E4M3, Dim, ValueDim>(a, stream);
}

#endif // PAGED_ATTENTION_SIMPLE_LAUNCH_H