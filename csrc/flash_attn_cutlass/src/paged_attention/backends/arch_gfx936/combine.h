// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX936_COMBINE_H
#define PAGED_ATTENTION_GFX936_COMBINE_H

#include "../../common/core/combine.h"
#include "pipeline.h"
#include "policy.h"

// gfx936 BHSD partition merging: the direct path's own combine kernel and launch.
// The 16-bit KV path reuses the unified ::paged_attention_combine_parallel in
// common/core/combine.h.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace pa {
namespace arch {
namespace gfx936 {
namespace bhsd {

// ---------------------------------------------------------------------------
// Partition combine of the direct-load path:
//  each thread reads a 16-byte piece of one partition output row, and every partial
//  O and max/sum it needs is issued at once - a straight-lined instance is picked by
//  load count, with no redundant reads - so the memory latency is exposed only once.
// ---------------------------------------------------------------------------
// For the addressing see combine_direct_partials in common/direct/combine.h.
// ---------------------------------------------------------------------------
// Merging partitions inside a single launch on the direct-load path:
//  after the balanced_seq_len_tile partition blocks, the grid's partition dimension
//  appends one combine block per group and row - one block per head, as in the
//  combine kernel. A partition block increments the group counter once its partial
//  has been written, and the combine blocks are ordered behind all partition blocks
//  of the same group, so this fused path relies on the grid dispatch order of the
//  target device. A combine block reads only after every partial has been written,
//  which avoids reading uninitialized temporary output. This saves the combine
//  kernel's launch overhead and the gap between kernels; the last combine block
//  resets the counter at the end of each call.
// ---------------------------------------------------------------------------

template <typename scalar_t, int HEAD_SIZE, int BLOCK_SIZE, int CTAS_PER_CU, bool LONG_SINGLE_STREAM, bool RESIDENT_CAP, bool ONE_PAGE_SLICE>
__global__ __launch_bounds__(256, 1) void paged_attention_combine_direct(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ out_tmp,
    const int* __restrict__ seq_lens,
    int balanced_seq_len_tile,
    int num_heads)
{
    extern __shared__ char shared_mem[];
    const int batch_idx = blockIdx.y;
    const int head_idx = blockIdx.x;
    const int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    const int valid_num_block_pages = DIVIDE_ROUND_UP(valid_seqlen_kv, BLOCK_SIZE);
    const int num_partitions = get_direct_num_partitions<CTAS_PER_CU, LONG_SINGLE_STREAM>(valid_num_block_pages, balanced_seq_len_tile);
    if (num_partitions == 1) {
        return;
    }
    combine_direct_partials<scalar_t, HEAD_SIZE>(out, out_tmp, batch_idx, head_idx, num_heads,
                                                 balanced_seq_len_tile, num_partitions, shared_mem);
}


// The device compilation must see the launch code too, otherwise no device code is
// generated for the template kernels this arch uses.
template <typename scalar_t, int HEAD_SIZE_V, int BLOCK_SIZE, bool DIRECT, int CTAS_PER_CU, bool LONG_SINGLE_STREAM, bool RESIDENT_CAP, bool ONE_PAGE_SLICE>
void launch_paged_attention_combine(scalar_t *out, scalar_t *out_tmp, int *seq_lens, int balanced_seq_len_tile,
                                    int num_heads, int batch, cudaStream_t stream)
{
    using Shape = CombineDirectShape<scalar_t, HEAD_SIZE_V>;
    const dim3 reduce_grid_size(num_heads, batch);
    const dim3 reduce_block_size(256);
    if constexpr (DIRECT) {
        const int smem_size = (Shape::RED_FLOATS + 8 + balanced_seq_len_tile) * sizeof(float);
        paged_attention_combine_direct<scalar_t, HEAD_SIZE_V, BLOCK_SIZE, CTAS_PER_CU, LONG_SINGLE_STREAM, RESIDENT_CAP, ONE_PAGE_SLICE>
            <<<reduce_grid_size, reduce_block_size, smem_size, stream>>>(out, out_tmp, seq_lens, balanced_seq_len_tile, num_heads);
    } else {
        // 16-bit KV merges partitions with the unified vectorized parallel reduction.
        const int smem_size = (balanced_seq_len_tile * 2 + 4 * HEAD_SIZE_V + 4) * sizeof(float);
        ::paged_attention_combine_parallel<scalar_t, HEAD_SIZE_V, BLOCK_SIZE>
            <<<reduce_grid_size, reduce_block_size, smem_size, stream>>>(out, out_tmp, seq_lens, balanced_seq_len_tile, num_heads);
    }
}

} // namespace bhsd
} // namespace gfx936
} // namespace arch
} // namespace pa
#endif

#endif // PAGED_ATTENTION_GFX936_COMBINE_H
