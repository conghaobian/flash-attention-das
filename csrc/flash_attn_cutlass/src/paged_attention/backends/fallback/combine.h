// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_SIMPLE_COMBINE_H
#define PAGED_ATTENTION_SIMPLE_COMBINE_H

#include "../../common/core/combine.h"
#include "types.h"

namespace pa
{
namespace simple
{

template <typename scalar_t, int HEAD_SIZE, int NUM_THREADS, int BLOCK_SIZE>
__global__ __launch_bounds__(NUM_THREADS, 1) void paged_attention_combine_opt(scalar_t *__restrict__ out,
                                                                              scalar_t *out_tmp,
                                                                              const int *__restrict__ seq_lens,
                                                                              const int balanced_seq_len_tile,
                                                                              int num_heads,
                                                                              int mtp,
                                                                              Window window)
{
    extern __shared__ char shared_mem[];
    const int head_idx = blockIdx.x;
    const int batch_idx = blockIdx.y;

    const int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    const int valid_num_block_pages = ceil_div(valid_seqlen_kv, BLOCK_SIZE) - window.first_page(valid_seqlen_kv, mtp);
    const int valid_num_partition = get_valid_num_partitions(valid_num_block_pages, balanced_seq_len_tile);

    if (valid_num_partition == 1)
    {
        return;
    }

    const int offset = batch_idx * num_heads * balanced_seq_len_tile + head_idx * balanced_seq_len_tile;
    const int64_t total_slots = int64_t(gridDim.y) * num_heads * balanced_seq_len_tile;
    const ScratchOffsets scratch{total_slots};
    const float *exp_sums_ptr = reinterpret_cast<const float *>(out_tmp) + offset;
    const float *max_logits_ptr = reinterpret_cast<const float *>(out_tmp + scratch.maxima()) + offset;
    const scalar_t *tmp_out_ptr = out_tmp + scratch.partials() + offset * HEAD_SIZE;
    scalar_t *out_ptr = out + batch_idx * num_heads * HEAD_SIZE + head_idx * HEAD_SIZE;

    pa::core::combine_opt_body<scalar_t, HEAD_SIZE, NUM_THREADS>(
        out_ptr, max_logits_ptr, exp_sums_ptr, tmp_out_ptr, valid_num_partition, shared_mem);
}

} // namespace simple
} // namespace pa

#endif // PAGED_ATTENTION_SIMPLE_COMBINE_H
