// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX936_KERNEL_H
#define PAGED_ATTENTION_GFX936_KERNEL_H

#include "pipeline.h"
#include "combine.h"
#include "../../common/core/features.h"
#include "../../common/direct/policy.h"
#include <type_traits>

// gfx936 BHSD main kernels (single Q tile and Q-tiled) and the host entry
// that picks the partition budget, the Q tiling and the merge route.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace pa {
namespace arch {
namespace gfx936 {
namespace bhsd {

template <typename scalarx8_t, typename scalar_t, int HEAD_SIZE, int NUM_THREADS, int Q_LDS_PAD = 0, int NUM_Q_TILES>
__forceinline__ __device__ void prefetch_q_to_lds_qtile(const scalar_t *q,
                                                        scalar_t *smem_q,
                                                        int num_heads,
                                                        int num_kv_heads,
                                                        int mtp,
                                                        int kv_head_idx,
                                                        int batch_idx,
                                                        int q_stride,
                                                        int q_tile_idx)
{
    int tid = threadIdx.x;
    int num_q_heads = num_heads / mtp;
    int num_q_heads_per_kv_head = num_q_heads / num_kv_heads;
    int q_head_idx = num_q_heads_per_kv_head * kv_head_idx;
    const scalar_t *q_ptr = q + batch_idx * q_stride + q_head_idx * HEAD_SIZE;
    int seqlen_q_per_kv_head = num_heads / num_kv_heads;
    int q_seqlen_stride = num_q_heads * HEAD_SIZE;
    int q_seqlen_data_num = num_q_heads_per_kv_head * HEAD_SIZE;

    int rows_per_tile = DIVIDE_ROUND_UP(seqlen_q_per_kv_head, NUM_Q_TILES);
    int start_row = q_tile_idx * rows_per_tile;
    int tile_rows = MIN_T(rows_per_tile, seqlen_q_per_kv_head - start_row);

    int num_q_start = start_row * HEAD_SIZE;
    int num_q_end = num_q_start + tile_rows * HEAD_SIZE;

    for (int i = (tid * 8 + num_q_start); i < num_q_end; i += NUM_THREADS * 8)
    {
        int q_seqlen_idx = i / q_seqlen_data_num;
        int q_offset = q_seqlen_idx * q_seqlen_stride + i % q_seqlen_data_num;
        const int local_i = i - num_q_start;
        const int q_row = local_i / HEAD_SIZE;
        const int q_col = local_i % HEAD_SIZE;
        *reinterpret_cast<scalarx8_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + q_col) =
            *reinterpret_cast<const scalarx8_t *>(q_ptr + q_offset);
    }
    __syncthreads();
}

template <typename scalar_t, typename cache_t,bool is_e4m3 ,int HEAD_SIZE, int HEAD_SIZE_V, int BLOCK_SIZE,
          int NUM_THREADS, int REUSE_KV_TIMES, int STAGES, int Q_LDS_PAD, int REDUCE_LDS_PAD,
          bool SINK_ENABLE, bool ALIBI_ENABLE, bool MTP_ENABLE, int NUM_Q_TILES, int Q_TILE>
__launch_bounds__(NUM_THREADS) __global__ void paged_attention_kernel_qtile_bhsd_opt(
    scalar_t* __restrict__ out,
    scalar_t* __restrict__ out_tmp,
    const scalar_t* __restrict__ q,
    const cache_t* __restrict__ k_cache,
    const cache_t* __restrict__ v_cache,
    const int num_heads,
    const int num_kv_heads,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const int max_num_blocks_per_seq,
    const float* __restrict__ alibi_slopes,
    const int q_stride,const int k_block_stride,
    const int v_block_stride,
    int balanced_seq_len_tile,
    const scalar_t* __restrict__ s_aux_ptr,
    int mtp,
    unsigned int* __restrict__ combine_counters)
{
    extern __shared__ char shared_mem[];
    scalar_t *smem_q = (scalar_t *)shared_mem;
    float *smem_max = (float *)shared_mem;
    float *smem_sum = (float *)shared_mem + REUSE_KV_TIMES * (NUM_THREADS / WARP_SIZE);
    cache_t *smem_v = (cache_t *)(shared_mem + Q_TILE * (HEAD_SIZE + Q_LDS_PAD) * sizeof(scalar_t));
    using scalarx4_t= __attribute__( (__vector_size__(4 * sizeof(scalar_t)) )) scalar_t;
    using scalarx8_t= __attribute__( (__vector_size__(8 * sizeof(scalar_t)) )) scalar_t;
    const int q_tile_idx = blockIdx.x % NUM_Q_TILES;
    const int kv_head_idx = blockIdx.x / NUM_Q_TILES;
    const int local_num_heads = num_heads / NUM_Q_TILES;
    const int partition_idx = blockIdx.y;
    const int batch_idx = blockIdx.z;
    constexpr int NUM_KV_TOKENS_PER_LOAD = 64;
    int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    int valid_num_block_pages = DIVIDE_ROUND_UP(valid_seqlen_kv, BLOCK_SIZE);
    constexpr bool direct_partitions = std::is_same<cache_t, uint8_t>::value && DirectFp8Config<HEAD_SIZE, HEAD_SIZE_V, 1>::enabled;
    constexpr int direct_ctas_per_cu = DirectFp8Config<HEAD_SIZE, HEAD_SIZE_V, DIVIDE_ROUND_UP(REUSE_KV_TIMES, 16)>::CTAS_PER_CU;
    // With a single tile (NUM_Q_TILES == 1), REUSE_KV_TIMES covers every Q row of
    // that kv head, which is what the long-sequence single-stream decision needs.
    // Split into several Q tiles a block holds fewer Q rows, so the original false
    // is kept.
    constexpr bool long_single_stream = NUM_Q_TILES == 1 && direct_ctas_per_cu == 2 &&
                                        DIVIDE_ROUND_UP(REUSE_KV_TIMES, 16) * HEAD_SIZE <= 256;
    int valid_num_partition = direct_partitions ? get_direct_num_partitions<direct_ctas_per_cu, long_single_stream>(valid_num_block_pages, balanced_seq_len_tile)
                                                : get_valid_num_partitions(valid_num_block_pages, balanced_seq_len_tile);
    if constexpr (direct_partitions) {
        if (combine_counters != nullptr && partition_idx >= balanced_seq_len_tile) {
            if (valid_num_partition > 1) {
                const int rows_all = num_heads / num_kv_heads;
                const int q_heads_per_kv_head = rows_all / mtp;
                const int rows_per_qtile = DIVIDE_ROUND_UP(rows_all, NUM_Q_TILES);
                const int local_row = partition_idx - balanced_seq_len_tile;
                if (local_row >= MIN_T(rows_per_qtile, rows_all - q_tile_idx * rows_per_qtile)) return;
                const int row = q_tile_idx * rows_per_qtile + local_row;
                const int head = batch_idx * num_heads + q_heads_per_kv_head * kv_head_idx
                                 + (row / q_heads_per_kv_head) * (num_kv_heads * q_heads_per_kv_head) + row % q_heads_per_kv_head;
                direct_combine_head_in_kernel<scalar_t, HEAD_SIZE_V>(
                    combine_counters + ((batch_idx * num_kv_heads + kv_head_idx) * NUM_Q_TILES + q_tile_idx) * DIRECT_COMBINE_COUNTER_STRIDE,
                    valid_num_partition, MIN_T(rows_per_qtile, rows_all - q_tile_idx * rows_per_qtile), out, out_tmp, head,
                    balanced_seq_len_tile, shared_mem);
            }
            return;
        }
    }
    if(partition_idx >= valid_num_partition){
        return;
    }
    constexpr bool is_query_fp16 = std::is_same<scalar_t, _Float16>::value;
    constexpr bool is_kv_fp8 = std::is_same<cache_t, uint8_t>::value;
    constexpr float scale_softmax = (HEAD_SIZE == 64 ? 0.125f :
                            (HEAD_SIZE == 128 ? 0.0883883476f :
                            (HEAD_SIZE == 192 ? 0.0721687836f : 0.0625f)));
    constexpr float scale_softmax_log2 = scale_softmax * M_LOG2E;
    constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;
    int tid = threadIdx.x;
    int warp_id = __builtin_amdgcn_readfirstlane(tid / WARP_SIZE);
    int lane_id = threadIdx.x % WARP_SIZE;
    smem_v += warp_id * 2 * 8 * 128 * sizeof(uint8_t);
    constexpr int Mloop = DIVIDE_ROUND_UP(REUSE_KV_TIMES, 16);
    float alibi_slope[Mloop];
    if constexpr (ALIBI_ENABLE){
        int seqlen_q_per_kv_head = num_heads / num_kv_heads;
        int num_q_heads_per_kv_head = (num_heads / mtp) / num_kv_heads;
        int q_head_idx = num_q_heads_per_kv_head * kv_head_idx;
        int rows_per_qtile = DIVIDE_ROUND_UP(seqlen_q_per_kv_head, NUM_Q_TILES);
        int tile_start = q_tile_idx * rows_per_qtile;
        int tile_rows = MIN_T(rows_per_qtile, seqlen_q_per_kv_head - tile_start);
        for(int m = 0;m < Mloop;m++){
            int local_row  = m * 16 + (lane_id & 15);
            if(local_row < tile_rows){
                int global_row = tile_start + local_row;
                int local_q_head = global_row % num_q_heads_per_kv_head;
                int slope_idx = q_head_idx + local_q_head;
                alibi_slope[m] = alibi_slopes[slope_idx] / scale_softmax;
            }else{
                alibi_slope[m] = 0.0f;
            }
        }
    }
    float scores_max[Mloop];
    float scores_sum[Mloop];
    float4_t acc_o[Mloop][HEAD_SIZE_V / 16];
    attention_initialize<Mloop, HEAD_SIZE_V>(scores_max, scores_sum, acc_o);
    const int start_block_idx = partition_idx;
    const int end_block_idx = valid_num_block_pages;
    constexpr int k_head_stride = BLOCK_SIZE * HEAD_SIZE;
    constexpr int v_head_stride = BLOCK_SIZE * HEAD_SIZE_V;
    const cache_t* k_ptr_base = k_cache + kv_head_idx * k_head_stride;
    const cache_t* v_ptr_base = v_cache + kv_head_idx * v_head_stride;
    const int* block_table = block_tables + batch_idx * max_num_blocks_per_seq;
    constexpr bool direct_fp8 = is_kv_fp8 && DirectFp8Config<HEAD_SIZE, HEAD_SIZE_V, Mloop>::enabled;
    constexpr bool q_as_fp16 = direct_fp8 && !is_query_fp16;
    using qk_t = std::conditional_t<q_as_fp16, _Float16, scalar_t>;
    using qk_x8_t = __attribute__((__vector_size__(8 * sizeof(qk_t)))) qk_t;
    using qk_x4_t = __attribute__((__vector_size__(4 * sizeof(qk_t)))) qk_t;
    float q_scale = 1.0f;
    if constexpr (direct_fp8) {
        const int q_rows_all = num_heads / num_kv_heads;
        const int q_rows_per_tile = DIVIDE_ROUND_UP(q_rows_all, NUM_Q_TILES);
        const int q_rows_begin = q_tile_idx * q_rows_per_tile;
        const int q_rows_count = MIN_T(q_rows_per_tile, q_rows_all - q_rows_begin);
        QStage<scalarx8_t, HEAD_SIZE, NUM_THREADS, Q_TILE> q_stage;
        issue_q_stage<scalarx8_t, scalar_t, HEAD_SIZE, NUM_THREADS, Q_TILE>(
            q_stage, q, num_heads, num_kv_heads, mtp, kv_head_idx, batch_idx, q_stride, q_rows_begin, q_rows_count);
        auto q_commit = [&]() {
            if constexpr (q_as_fp16) {
                const bool amortize_fp16 = Mloop * HEAD_SIZE >= 512 ||
                    (!use_direct_slice_mode<direct_ctas_per_cu>(valid_num_block_pages, balanced_seq_len_tile) &&
                     valid_num_block_pages > NUM_WARPS * valid_num_partition);
                if (!amortize_fp16) {
                    commit_q_stage<scalarx8_t, scalar_t, HEAD_SIZE, NUM_THREADS, Q_TILE, Q_LDS_PAD>(
                        q_stage, smem_q, q_rows_count);
                    return -1.0f;
                }
                uint32_t *reduce = reinterpret_cast<uint32_t *>(
                    shared_mem + DirectEpilogueShape<Mloop, HEAD_SIZE_V, NUM_WARPS>::meta_offset(Q_TILE * (HEAD_SIZE + Q_LDS_PAD) * sizeof(scalar_t)));
                q_scale = commit_q_stage_fp16<scalarx8_t, scalar_t, HEAD_SIZE, NUM_THREADS, Q_TILE, Q_LDS_PAD>(
                    q_stage, reinterpret_cast<_Float16 *>(smem_q), q_rows_count, reduce);
                const bool q_bf16 = q_scale < 0.0f;
                q_scale = fabsf(q_scale);
                if constexpr (ALIBI_ENABLE) {
                    #pragma unroll
                    for (int m = 0; m < Mloop; ++m) alibi_slope[m] /= q_scale;
                }
                return q_bf16 ? -q_scale : q_scale;
            } else {
                commit_q_stage<scalarx8_t, scalar_t, HEAD_SIZE, NUM_THREADS, Q_TILE, Q_LDS_PAD>(q_stage, smem_q, q_rows_count);
            }
            return q_scale;
        };
        auto score_mask = [&](auto &s_reg, const int token_base, const int stride_i, const int stride_g, const int stride_j) {
            constexpr int NT = std::extent<std::remove_reference_t<decltype(s_reg)>, 1>::value;
            const int token_last = token_base + (NT - 1) * stride_i + 3 * stride_g + 3 * stride_j;
            if constexpr (ALIBI_ENABLE){
                int seqlen_q_per_kv_head = num_heads / num_kv_heads;
                int num_q_heads_per_kv_head = (num_heads / mtp) / num_kv_heads;
                int q_head_idx = num_q_heads_per_kv_head * kv_head_idx;
                int rows_per_qtile = DIVIDE_ROUND_UP(seqlen_q_per_kv_head, NUM_Q_TILES);
                int tile_start = q_tile_idx * rows_per_qtile;
                const int tile_rows = MIN_T(rows_per_qtile, seqlen_q_per_kv_head - tile_start);
                for(int m = 0;m < Mloop;m++){
                    int local_row  = m * 16 + (lane_id & 15);
                    int col = lane_id >> 4;
                    if(local_row < tile_rows){
                        int global_row = tile_start + local_row;
                        int q_token_id = global_row / num_q_heads_per_kv_head;
                        int casual_offset = mtp - q_token_id;
                        int query_position = valid_seqlen_kv - casual_offset;
                        for(int i = 0;i < NT;i++){
                            for(int j = 0;j < 4;j++){
                                int token_k_index = token_base + i * stride_i + col * stride_g + j * stride_j;
                                if(token_k_index < valid_seqlen_kv){
                                    int relative_position = token_k_index - query_position;
                                    float alibi = alibi_slope[m] * relative_position;
                                    (s_reg[m][i])[j] += alibi;
                                }
                            }
                        }
                    }
                }
            }
            if constexpr (MTP_ENABLE){
                if (token_last + mtp > valid_seqlen_kv) {
                    int seqlen_q_per_kv_head = num_heads / num_kv_heads;
                    int num_q_heads_per_kv_head = (num_heads / mtp) / num_kv_heads;
                    int rows_per_qtile = DIVIDE_ROUND_UP(seqlen_q_per_kv_head, NUM_Q_TILES);
                    int tile_start = q_tile_idx * rows_per_qtile;
                    int tile_rows = MIN_T(rows_per_qtile, seqlen_q_per_kv_head - tile_start);
                    for(int m = 0;m < Mloop;m++){
                        int local_row  = m * 16 + (lane_id & 15);
                        int col = lane_id >> 4;
                        if(local_row < tile_rows){
                            int global_row = tile_start + local_row;
                            int q_token_id = global_row / num_q_heads_per_kv_head;
                            int casual_offset = mtp - q_token_id;
                            for(int i = 0;i < NT;i++){
                                for(int j = 0;j < 4;j++){
                                    int token_k_index = token_base + i * stride_i + col * stride_g + j * stride_j;
                                    if(token_k_index < valid_seqlen_kv){
                                        if((token_k_index + casual_offset > valid_seqlen_kv)){
                                            (s_reg[m][i])[j] = -INFINITY;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
        direct_fp8_page_loop<qk_x8_t, qk_x4_t, qk_t, Mloop, HEAD_SIZE, HEAD_SIZE_V, BLOCK_SIZE, Q_LDS_PAD, is_query_fp16 || q_as_fp16>(
            reinterpret_cast<const uint8_t *>(k_ptr_base), reinterpret_cast<const uint8_t *>(v_ptr_base),
            k_block_stride, v_block_stride, block_table, partition_idx, valid_num_partition, warp_id,
            use_direct_slice_mode<direct_ctas_per_cu>(valid_num_block_pages, balanced_seq_len_tile), end_block_idx,
            num_kv_heads, reinterpret_cast<const qk_t *>(smem_q), local_num_heads / num_kv_heads, valid_seqlen_kv, scale_softmax_log2,
            scores_max, scores_sum, acc_o, q_commit, score_mask);
    } else {
        prefetch_q_to_lds_qtile<scalarx8_t, scalar_t, HEAD_SIZE, NUM_THREADS, Q_LDS_PAD, NUM_Q_TILES>(
            q, smem_q, num_heads, num_kv_heads, mtp, kv_head_idx, batch_idx, q_stride, q_tile_idx);
        for(int block_idx = (start_block_idx + warp_id * valid_num_partition);block_idx < end_block_idx;block_idx += NUM_WARPS * valid_num_partition){
        const int64_t physical_block_number = static_cast<int64_t>(block_table[block_idx]);
        const cache_t *k_ptr = k_ptr_base + physical_block_number * k_block_stride;
        const cache_t *v_ptr = v_ptr_base + physical_block_number * v_block_stride;
        float4_t s_reg[Mloop][BLOCK_SIZE / 16];
        for(int m = 0;m < Mloop;m++){
            for(int i = 0;i < (BLOCK_SIZE / 16);i++){
                s_reg[m][i] = {0.0f, 0.0f, 0.0f, 0.0f};
            }
        }
        qk_gemm_func_single_buffer_bhsd<scalarx8_t, scalarx4_t, scalar_t, cache_t, Mloop, HEAD_SIZE, BLOCK_SIZE, NUM_KV_TOKENS_PER_LOAD, is_query_fp16, STAGES, is_kv_fp8, is_e4m3, Q_LDS_PAD, NUM_Q_TILES>
                                    (k_ptr, smem_q, local_num_heads / num_kv_heads, s_reg, block_idx, valid_seqlen_kv);
        if constexpr (ALIBI_ENABLE){
            int seqlen_q_per_kv_head = num_heads / num_kv_heads;
            int num_q_heads_per_kv_head = (num_heads / mtp) / num_kv_heads;
            int q_head_idx = num_q_heads_per_kv_head * kv_head_idx;
            int rows_per_qtile = DIVIDE_ROUND_UP(seqlen_q_per_kv_head, NUM_Q_TILES);
            int tile_start = q_tile_idx * rows_per_qtile;
            const int tile_rows = MIN_T(rows_per_qtile, seqlen_q_per_kv_head - tile_start);
            for(int m = 0;m < Mloop;m++){
                int local_row  = m * 16 + (lane_id & 15);
                int col = lane_id >> 4;
                if(local_row < tile_rows){
                    int global_row = tile_start + local_row;
                    int q_token_id = global_row / num_q_heads_per_kv_head;
                    int casual_offset = mtp - q_token_id;
                    int query_position = valid_seqlen_kv - casual_offset;
                    for(int i = 0;i < (BLOCK_SIZE / 16);i++){
                        for(int j = 0;j < 4;j++){
                            int token_k_index = block_idx * BLOCK_SIZE + j * 16 + col * 4 + i;
                            if(token_k_index < valid_seqlen_kv){
                                int relative_position = token_k_index - query_position;
                                float alibi = alibi_slope[m] * relative_position;
                                (s_reg[m][i])[j] += alibi;
                            }
                        }
                    }
                }
            }
        }
        if constexpr (MTP_ENABLE){
            if (block_idx * BLOCK_SIZE + BLOCK_SIZE - 1 + mtp > valid_seqlen_kv) {
                int seqlen_q_per_kv_head = num_heads / num_kv_heads;
                int num_q_heads_per_kv_head = (num_heads / mtp) / num_kv_heads;
                int rows_per_qtile = DIVIDE_ROUND_UP(seqlen_q_per_kv_head, NUM_Q_TILES);
                int tile_start = q_tile_idx * rows_per_qtile;
                int tile_rows = MIN_T(rows_per_qtile, seqlen_q_per_kv_head - tile_start);
                for(int m = 0;m < Mloop;m++){
                    int local_row  = m * 16 + (lane_id & 15);
                    int col = lane_id >> 4;
                    if(local_row < tile_rows){
                        int global_row = tile_start + local_row;
                        int q_token_id = global_row / num_q_heads_per_kv_head;
                        int casual_offset = mtp - q_token_id;
                        for(int i = 0;i < (BLOCK_SIZE / 16);i++){
                            for(int j = 0;j < 4;j++){
                                int token_k_index = block_idx * BLOCK_SIZE + j * 16 + col * 4 + i;
                                if(token_k_index < valid_seqlen_kv){
                                    if((token_k_index + casual_offset > valid_seqlen_kv)){
                                        (s_reg[m][i])[j] = -INFINITY;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
            qfix::softmax_rescale_o<Mloop, HEAD_SIZE_V, BLOCK_SIZE>(s_reg, scores_max, scores_sum, acc_o, scale_softmax_log2, block_idx != start_block_idx + warp_id * valid_num_partition);
        scalarx4_t p_reg[Mloop][BLOCK_SIZE / 16];
        for(int m = 0;m < Mloop;m++){
            for(int i = 0;i < (BLOCK_SIZE / 16);i++){
                scalar_t tmp_vale;
                from_float(tmp_vale, (s_reg[m][i])[0]);
                (p_reg[m][i])[0] = tmp_vale;
                from_float(tmp_vale, (s_reg[m][i])[1]);
                (p_reg[m][i])[1] = tmp_vale;
                from_float(tmp_vale, (s_reg[m][i])[2]);
                (p_reg[m][i])[2] = tmp_vale;
                from_float(tmp_vale, (s_reg[m][i])[3]);
                (p_reg[m][i])[3] = tmp_vale;
            }
        }
        if constexpr (is_kv_fp8 && HEAD_SIZE_V % 128 == 0){
            pv_gemm_func_single_buffer_fp8_bhsd<scalarx4_t, scalar_t, cache_t, Mloop, HEAD_SIZE_V, BLOCK_SIZE, NUM_KV_TOKENS_PER_LOAD, is_query_fp16, STAGES, is_kv_fp8, is_e4m3, NUM_Q_TILES>(smem_v, v_ptr, p_reg, acc_o, block_idx, valid_seqlen_kv, num_kv_heads);
        }else{
            pv_gemm_func_single_buffer_bhsd<scalarx4_t, scalar_t, cache_t, Mloop, HEAD_SIZE_V, BLOCK_SIZE, NUM_KV_TOKENS_PER_LOAD, is_query_fp16, STAGES, is_kv_fp8, is_e4m3, NUM_Q_TILES>(v_ptr, p_reg, acc_o, block_idx, valid_seqlen_kv);
        }
    }
    }
    if constexpr (!direct_fp8) {
    __syncthreads();
    }
    if constexpr(SINK_ENABLE)
    {
        if(0 == partition_idx && 0 == warp_id){
            apply_attention_sink<scalar_t, Mloop, HEAD_SIZE_V, NUM_Q_TILES>(
                scores_max,
                scores_sum,
                acc_o,
                s_aux_ptr,
                scale_softmax * q_scale,
                scale_softmax_log2 * q_scale,
                warp_id,
                partition_idx,
                mtp,
                num_heads,
                num_kv_heads,
                kv_head_idx,
                q_tile_idx
            );
        }
    }
    if constexpr (direct_fp8) {
        const int seqlen_q_per_kv_head = num_heads / num_kv_heads;
        const int q_heads_per_kv_head = seqlen_q_per_kv_head / mtp;
        const int head_q_index = q_heads_per_kv_head * kv_head_idx;
        const int rows_per_qtile = DIVIDE_ROUND_UP(seqlen_q_per_kv_head, NUM_Q_TILES);
        const int tile_start = q_tile_idx * rows_per_qtile;
        const int epi_rows = MIN_T(rows_per_qtile, seqlen_q_per_kv_head - tile_start);
        auto out_row_of = [&](const int local_row) {
            const int row = tile_start + local_row;
            return (row / q_heads_per_kv_head) * (num_kv_heads * q_heads_per_kv_head) + row % q_heads_per_kv_head;
        };
        const bool split = valid_num_partition > 1;
        const int out_head_stride = split ? balanced_seq_len_tile * HEAD_SIZE_V : HEAD_SIZE_V;
        scalar_t *out_ptr_base = split ? out_tmp + pa::core::kOutTmpOffset + batch_idx * num_heads * out_head_stride
                                             + head_q_index * out_head_stride + partition_idx * HEAD_SIZE_V
                                       : out + batch_idx * num_heads * HEAD_SIZE_V + head_q_index * HEAD_SIZE_V;
        auto store_o = [&](const int row, const int col, const float4_t sums) {
            const scalarx4_t out_sums = {from_float<scalar_t>(sums[0]), from_float<scalar_t>(sums[1]),
                                         from_float<scalar_t>(sums[2]), from_float<scalar_t>(sums[3])};
            *reinterpret_cast<scalarx4_t *>(out_ptr_base + out_row_of(row) * out_head_stride + col) = out_sums;
        };
        auto store_meta = [&](const int row, const float max_new, const float sum_new) {
            if (split) {
                const int offset = batch_idx * num_heads * balanced_seq_len_tile
                                   + (head_q_index + out_row_of(row)) * balanced_seq_len_tile + partition_idx;
                reinterpret_cast<float *>(out_tmp)[offset] = sum_new;
                reinterpret_cast<float *>(out_tmp + pa::core::kMaxTmpOffset)[offset] = max_new * (scale_softmax_log2 * q_scale);
            }
        };
        direct_epilogue<Mloop, HEAD_SIZE_V, NUM_WARPS, Q_TILE * (HEAD_SIZE + Q_LDS_PAD) * sizeof(scalar_t)>(
            scores_max, scores_sum, acc_o, shared_mem, epi_rows, warp_id, scale_softmax_log2 * q_scale, store_o, store_meta);
        if (split && combine_counters != nullptr) {
            direct_combine_arrive(combine_counters + ((batch_idx * num_kv_heads + kv_head_idx) * NUM_Q_TILES + q_tile_idx)
                                  * DIRECT_COMBINE_COUNTER_STRIDE);
        }
    } else {
    float scores_max_new[Mloop];
    float scores_sum_new[Mloop];
        qfix::epilogue_rescale_acco<Mloop, HEAD_SIZE_V, NUM_WARPS>(scores_max, scores_sum, acc_o, scores_max_new, scores_sum_new,
                                                        smem_max, smem_sum, scale_softmax_log2, warp_id, local_num_heads, num_kv_heads);
    {
        const int acc_row = lane_id & 15;
        const int acc_col = lane_id >> 4;
        const int seqlen_q_per_kv_head = num_heads / num_kv_heads;
        int q_heads_per_kv_head = seqlen_q_per_kv_head / mtp;
        int head_q_index = q_heads_per_kv_head * kv_head_idx;
        int rows_per_qtile = DIVIDE_ROUND_UP(seqlen_q_per_kv_head, NUM_Q_TILES);
        int tile_start = q_tile_idx * rows_per_qtile;
        int tile_rows = MIN_T(rows_per_qtile, seqlen_q_per_kv_head - tile_start);
        scalar_t *out_ptr_base = nullptr;
        int out_head_stride = 0;
        if (1 == valid_num_partition){
            out_head_stride = HEAD_SIZE_V;
            out_ptr_base = out + batch_idx * num_heads * HEAD_SIZE_V + head_q_index * HEAD_SIZE_V;
        }else{
            out_head_stride = balanced_seq_len_tile  * HEAD_SIZE_V;
            out_ptr_base = out_tmp + pa::core::kOutTmpOffset + batch_idx * num_heads * out_head_stride
                            + head_q_index * out_head_stride + partition_idx * HEAD_SIZE_V;
        }
        constexpr int num_16x64_tiles = Mloop * (HEAD_SIZE_V / 64);
        float *smem_reduce = (float *)shared_mem;
        for(int tile_idx = 0;tile_idx < num_16x64_tiles;tile_idx++){
            const int tile_idx_row = tile_idx / (HEAD_SIZE_V / 64);
            const int tile_idx_col = tile_idx % (HEAD_SIZE_V / 64);
            for(int j = 0;j < 4;j++){
                *(smem_reduce + warp_id * 16 * (64 + REDUCE_LDS_PAD) + acc_row * (64 + REDUCE_LDS_PAD) + acc_col + 4 * j + 16 * 0) = (acc_o[tile_idx_row][tile_idx_col * 4 + 0])[j];
                *(smem_reduce + warp_id * 16 * (64 + REDUCE_LDS_PAD) + acc_row * (64 + REDUCE_LDS_PAD) + acc_col + 4 * j + 16 * 1) = (acc_o[tile_idx_row][tile_idx_col * 4 + 1])[j];
                *(smem_reduce + warp_id * 16 * (64 + REDUCE_LDS_PAD) + acc_row * (64 + REDUCE_LDS_PAD) + acc_col + 4 * j + 16 * 2) = (acc_o[tile_idx_row][tile_idx_col * 4 + 2])[j];
                *(smem_reduce + warp_id * 16 * (64 + REDUCE_LDS_PAD) + acc_row * (64 + REDUCE_LDS_PAD) + acc_col + 4 * j + 16 * 3) = (acc_o[tile_idx_row][tile_idx_col * 4 + 3])[j];
            }
            __syncthreads();
            int out_r2g_row = threadIdx.x >> 4;
            int out_r2g_col = threadIdx.x & 15;
            int local_row = tile_idx_row * 16 + out_r2g_row;
            if(local_row < tile_rows){
                int global_row = tile_start + local_row;
                const int out_row = (global_row / q_heads_per_kv_head) * (num_kv_heads * q_heads_per_kv_head) + global_row % q_heads_per_kv_head;
                const int our_col = tile_idx_col * 64 + out_r2g_col * 4;
                float4_t sums = {0.0f, 0.0f, 0.0f, 0.0f,};
                for(int i = 0;i < NUM_WARPS;i++){
                    float4_t temp_value = *((float4_t *)(smem_reduce + i * 16 * (64 + REDUCE_LDS_PAD) + out_r2g_row * (64 + REDUCE_LDS_PAD) + out_r2g_col * 4));
                    sums[0] += temp_value[0];
                    sums[1] += temp_value[1];
                    sums[2] += temp_value[2];
                    sums[3] += temp_value[3];
                }
                scalarx4_t out_sums = {from_float<scalar_t>(sums[0]), from_float<scalar_t>(sums[1]), from_float<scalar_t>(sums[2]), from_float<scalar_t>(sums[3])};
                *((scalarx4_t *)(out_ptr_base + out_row * out_head_stride + our_col)) = out_sums;
            }
             __syncthreads();
        }
        if(valid_num_partition > 1){
            if(warp_id == 0 && acc_col == 0){
                for(int m = 0; m < Mloop;m++){
                    int local_row  = m * 16 + acc_row;
                    if(local_row < tile_rows){
                        int global_row = tile_start + local_row;
                        int out_row = (global_row / q_heads_per_kv_head) * (num_kv_heads * q_heads_per_kv_head) + global_row % q_heads_per_kv_head;
                        int offset = batch_idx * num_heads * balanced_seq_len_tile
                                      + (head_q_index + out_row) * balanced_seq_len_tile
                                      + partition_idx;
                        float *exp_sums = reinterpret_cast<float*>(out_tmp);
                        float *max = reinterpret_cast<float*>(out_tmp + pa::core::kMaxTmpOffset);
                        exp_sums[offset] = scores_sum_new[m];
                        max[offset] = scores_max_new[m]  * scale_softmax_log2;
                    }
                }
            }
        }
    }
    }
    return;
}

} // namespace bhsd
} // namespace gfx936
} // namespace arch
} // namespace pa
#endif

#endif // PAGED_ATTENTION_GFX936_KERNEL_H
