// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_STRUCTS_H
#define PAGED_ATTENTION_STRUCTS_H

#include "core/config.h"
#include "core/params.h"
#include "core/partition.h"

#include <c10/core/ScalarType.h>
#include <cstdint>

struct Paged_attention_params
{
    void *__restrict__ out_ptr;
    void *__restrict__ out_tmp;
    void *__restrict__ query_ptr;
    void *__restrict__ key_cache_ptr;
    void *__restrict__ value_cache_ptr;
    int num_heads;
    int num_kv_heads;
    int *__restrict__ block_tables_ptr;
    int *__restrict__ seq_lens_ptr;
    int max_num_blocks_per_seq;
    void *__restrict__ alibi_slopes_ptr;
    int q_stride;
    int k_block_stride;
    int v_block_stride;
    int balanced_seq_len_tile;
    void *__restrict__ s_aux_ptr;
    int mtp;

    int batch;
    int reuse_kv;
    bool print_param;
    bool sink_per_head;

    // --- Required by the dispatch of the arch native paths (92a / 936 / 938) ---
    float scale;
    const float *q_scale;
    const float *k_scale;
    const float *v_scale;
    int num_cus;
    bool prefer_parallel_combine;

    // Host dispatch metadata. num_heads includes MTP; strides count elements.
    int layout;
    int head_dim_qk;
    int head_dim_v;
    int page_size;
    c10::ScalarType out_dtype;
    c10::ScalarType query_dtype;
    c10::ScalarType cache_dtype;
    int window_size_left;
    int window_size_right; // Effective right boundary: zero for causal calls.
    bool native_fp8;
    int64_t workspace_bytes;
};

__host__ inline Paged_attention_kernel_params to_arch_params(const Paged_attention_params &p)
{
    return Paged_attention_kernel_params{p.out_ptr,
                                         p.out_tmp,
                                         p.query_ptr,
                                         p.key_cache_ptr,
                                         p.value_cache_ptr,
                                         p.num_heads,
                                         p.num_kv_heads,
                                         p.block_tables_ptr,
                                         p.seq_lens_ptr,
                                         p.max_num_blocks_per_seq,
                                         static_cast<const float *>(p.alibi_slopes_ptr),
                                         p.q_stride,
                                         p.k_block_stride,
                                         p.v_block_stride,
                                         p.balanced_seq_len_tile,
                                         p.s_aux_ptr,
                                         p.mtp,
                                         p.batch,
                                         p.print_param,
                                         p.scale,
                                         p.q_scale,
                                         p.k_scale,
                                         p.v_scale};
}

#endif // PAGED_ATTENTION_STRUCTS_H
