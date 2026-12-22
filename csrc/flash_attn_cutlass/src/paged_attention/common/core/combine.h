// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_CORE_COMBINE_H
#define PAGED_ATTENTION_CORE_COMBINE_H

#include "config.h"
#include "convert.h"
#include "partition.h"
#include "types.h"

#include <cmath>

namespace pa
{
namespace core
{

// Shared single-warp softmax rescaling and vectorized partial-output reduction.
// Used by both generic (paged_attention_combine_opt) and fallback
// (pa::simple::paged_attention_combine_opt).
template <typename scalar_t, int HEAD_SIZE, int NUM_THREADS>
__device__ __forceinline__ void combine_opt_body(scalar_t *out_ptr,
                                                 const float *max_logits_ptr,
                                                 const float *exp_sums_ptr,
                                                 const scalar_t *tmp_out_ptr,
                                                 int valid_num_partition,
                                                 char *shared_mem)
{
    const int tid = threadIdx.x;
    float *smem_exp_sum = reinterpret_cast<float *>(shared_mem);
    float *smem_max = smem_exp_sum + valid_num_partition;
    float global_exp_sum = 0.0f;
    float max_logit = -INFINITY;

    for (int i = tid; i < valid_num_partition; i += WARP_SIZE)
    {
        const float l = max_logits_ptr[i];
        smem_max[i] = l;
        smem_exp_sum[i] = exp_sums_ptr[i];
        max_logit = MAX_T(max_logit, l);
    }
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
    {
        max_logit = MAX_T(max_logit, __shfl_xor(max_logit, mask));
    }

    __syncthreads();

    for (int i = tid; i < valid_num_partition; i += WARP_SIZE)
    {
        const float partition_exp_sum = smem_exp_sum[i];
        if (partition_exp_sum > 0.0f)
        {
            float rescaled_exp_sum = partition_exp_sum * __builtin_amdgcn_exp2f(smem_max[i] - max_logit);
            global_exp_sum += rescaled_exp_sum;
            smem_exp_sum[i] = rescaled_exp_sum;
        }
        else
        {
            smem_exp_sum[i] = 0.0f;
        }
    }
    __syncthreads();
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
    {
        global_exp_sum += __shfl_xor(global_exp_sum, mask);
    }
    const float inv_global_exp_sum = __fdividef(1.0f, global_exp_sum + 1e-6f);

    constexpr int vec_size_o = HEAD_SIZE / 64;
    constexpr int vec_size = (vec_size_o == 3) ? 4 : vec_size_o;
    using half_vec = __attribute__((__vector_size__(vec_size * sizeof(scalar_t)))) scalar_t;
    using float_vec = __attribute__((__vector_size__(vec_size * sizeof(float)))) float;
    float_vec acc = {0.0f};
    half_vec acc_half;
    if (tid < (HEAD_SIZE / vec_size))
    {
        for (int j = 0; j < valid_num_partition; j++)
        {
            half_vec temp_acc = *reinterpret_cast<const half_vec *>(tmp_out_ptr + j * HEAD_SIZE + tid * vec_size);
            float temp_sum = smem_exp_sum[j] * inv_global_exp_sum;
            for (int i = 0; i < vec_size; i++)
            {
                acc[i] += to_float(temp_acc[i]) * temp_sum;
            }
        }
        for (int i = 0; i < vec_size; i++)
        {
            acc_half[i] = from_float<scalar_t>(acc[i]);
        }
        *reinterpret_cast<half_vec *>(out_ptr + tid * vec_size) = acc_half;
    }
}

} // namespace core
} // namespace pa

template <typename scalar_t, int HEAD_SIZE, int NUM_THREADS, int BLOCK_SIZE>
__global__ __launch_bounds__(NUM_THREADS, 1) void paged_attention_combine_opt(
    scalar_t *__restrict__ out,       // [num_seqs, num_heads, head_size]
    scalar_t *out_tmp,                // [num_seqs, seqlen_q * num_q_heads, max_num_partitions, head_size]
    const int *__restrict__ seq_lens, // [num_seqs]
    const int balanced_seq_len_tile,
    int num_heads,
    int fixed_partition_mtp = 0)
{
    extern __shared__ char shared_mem[];
    int head_idx = blockIdx.x;
    int batch_idx = blockIdx.y;

    int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    int valid_num_block_pages = DIVIDE_ROUND_UP(valid_seqlen_kv, BLOCK_SIZE);
    const int partition_pages = fixed_partition_mtp > 0 ? kFixedPartitionPages : kMinPartitionPages;
    const int group_partitions = get_valid_num_partitions(valid_num_block_pages, balanced_seq_len_tile, partition_pages);

    if (group_partitions == 1)
    {
        return;
    }

    int valid_num_partition = group_partitions;
    if (fixed_partition_mtp > 0)
    {
        const int query_token = head_idx / (num_heads / fixed_partition_mtp);
        const int visible_tokens = valid_seqlen_kv - fixed_partition_mtp + query_token + 1;
        const int visible_pages = DIVIDE_ROUND_UP(visible_tokens, BLOCK_SIZE);
        valid_num_partition = get_valid_num_partitions(visible_pages, balanced_seq_len_tile, partition_pages);
    }

    const int tid = threadIdx.x;
    int offset = batch_idx * num_heads * balanced_seq_len_tile + head_idx * balanced_seq_len_tile;
    const float *exp_sum = reinterpret_cast<const float *>(out_tmp);
    const float *max = reinterpret_cast<const float *>(out_tmp + pa::core::kMaxTmpOffset);
    const float *max_logits_ptr = max + offset;
    const float *exp_sums_ptr = exp_sum + offset;

    scalar_t *out_ptr = out + batch_idx * num_heads * HEAD_SIZE + head_idx * HEAD_SIZE;
    const scalar_t *tmp_out_ptr = out_tmp + pa::core::kOutTmpOffset + offset * HEAD_SIZE;

    if (valid_num_partition == 1)
    {
        for (int i = tid; i < HEAD_SIZE; i += NUM_THREADS)
        {
            out_ptr[i] = tmp_out_ptr[i];
        }
        return;
    }

    pa::core::combine_opt_body<scalar_t, HEAD_SIZE, NUM_THREADS>(
        out_ptr, max_logits_ptr, exp_sums_ptr, tmp_out_ptr, valid_num_partition, shared_mem);
}

template <typename scalar_t, int HEAD_SIZE, int BLOCK_SIZE>
__global__ __launch_bounds__(256, 1) void paged_attention_combine_parallel(scalar_t *__restrict__ out,
                                                                           const scalar_t *__restrict__ out_tmp,
                                                                           const int *__restrict__ seq_lens,
                                                                           int balanced_seq_len_tile,
                                                                           int num_heads)
{
    extern __shared__ char shared_mem[];
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int batch_idx = blockIdx.y;
    const int head_idx = blockIdx.x;

    const int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    const int valid_num_block_pages = DIVIDE_ROUND_UP(valid_seqlen_kv, BLOCK_SIZE);
    const int valid_num_partition = get_valid_num_partitions(valid_num_block_pages, balanced_seq_len_tile);
    if (valid_num_partition == 1)
    {
        return;
    }

    float *smem_weight = reinterpret_cast<float *>(shared_mem);
    float *smem_max = smem_weight + balanced_seq_len_tile;
    float *smem_partial = smem_max + balanced_seq_len_tile;
    float *smem_scalar = smem_partial + 4 * HEAD_SIZE;
    const int offset = (batch_idx * num_heads + head_idx) * balanced_seq_len_tile;
    const float *exp_sums = reinterpret_cast<const float *>(out_tmp) + offset;
    const float *max_logits = reinterpret_cast<const float *>(out_tmp + pa::core::kMaxTmpOffset) + offset;
    const scalar_t *tmp_out = out_tmp + pa::core::kOutTmpOffset + offset * HEAD_SIZE;

    float inv_sum;
    if (valid_num_partition < 256)
    {
        // Keep each lane's metadata in registers until its weight is formed.
        // Four slots cover every partition count in this path (4 * 64 = 256).
        if (warp == 0)
        {
            float part_max[4];
            float part_sum[4];
            float local_max = -INFINITY;
#pragma unroll
            for (int slot = 0; slot < 4; ++slot)
            {
                const int i = lane + slot * WARP_SIZE;
                part_max[slot] = i < valid_num_partition ? max_logits[i] : -INFINITY;
                part_sum[slot] = i < valid_num_partition ? exp_sums[i] : 0.0f;
                local_max = MAX_T(local_max, part_max[slot]);
            }
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
            {
                local_max = MAX_T(local_max, __shfl_xor(local_max, mask));
            }
            float local_sum = 0.0f;
#pragma unroll
            for (int slot = 0; slot < 4; ++slot)
            {
                const int i = lane + slot * WARP_SIZE;
                if (i < valid_num_partition)
                {
                    const float weight = part_sum[slot] > 0.0f
                                             ? part_sum[slot] * __builtin_amdgcn_exp2f(part_max[slot] - local_max)
                                             : 0.0f;
                    smem_weight[i] = weight;
                    local_sum += weight;
                }
            }
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
            {
                local_sum += __shfl_xor(local_sum, mask);
            }
            if (lane == 0)
            {
                smem_scalar[0] = __fdividef(1.0f, local_sum + 1e-6f);
            }
        }
        __syncthreads();
        inv_sum = smem_scalar[0];
    }
    else if (valid_num_partition == 256)
    {
        // Exactly one partition per thread: metadata needs no LDS round trip.
        const float part_max = max_logits[tid];
        const float part_sum = exp_sums[tid];
        float local_max = part_max;
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        {
            local_max = MAX_T(local_max, __shfl_xor(local_max, mask));
        }
        if (lane == 0)
            smem_partial[warp] = local_max;
        __syncthreads();
        const float global_max = MAX_T(MAX_T(smem_partial[0], smem_partial[1]),
                                       MAX_T(smem_partial[2], smem_partial[3]));
        const float weight = part_sum > 0.0f ? part_sum * __builtin_amdgcn_exp2f(part_max - global_max) : 0.0f;
        smem_weight[tid] = weight;
        float local_sum = weight;
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        {
            local_sum += __shfl_xor(local_sum, mask);
        }
        if (lane == 0)
            smem_scalar[warp] = local_sum;
        __syncthreads();
        inv_sum = __fdividef(1.0f, (smem_scalar[0] + smem_scalar[2]) + (smem_scalar[1] + smem_scalar[3]) + 1e-6f);
    }
    else
    {
        // Large partitions: spread the max and weight reductions over all four warps.
        float local_max = -INFINITY;
        for (int i = tid; i < valid_num_partition; i += 256)
        {
            const float value = max_logits[i];
            smem_max[i] = value;
            smem_weight[i] = exp_sums[i];
            local_max = MAX_T(local_max, value);
        }
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        {
            local_max = MAX_T(local_max, __shfl_xor(local_max, mask));
        }
        if (lane == 0)
            smem_partial[warp] = local_max;
        __syncthreads();

        const float global_max = MAX_T(MAX_T(smem_partial[0], smem_partial[1]),
                                       MAX_T(smem_partial[2], smem_partial[3]));
        float local_sum = 0.0f;
        for (int i = tid; i < valid_num_partition; i += 256)
        {
            const float exp_sum = smem_weight[i];
            const float weight = exp_sum > 0.0f ? exp_sum * __builtin_amdgcn_exp2f(smem_max[i] - global_max) : 0.0f;
            smem_weight[i] = weight;
            local_sum += weight;
        }
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        {
            local_sum += __shfl_xor(local_sum, mask);
        }
        if (lane == 0)
            smem_scalar[warp] = local_sum;
        __syncthreads();

        inv_sum = __fdividef(1.0f, (smem_scalar[0] + smem_scalar[2]) + (smem_scalar[1] + smem_scalar[3]) + 1e-6f);
    }

    constexpr int vec_size_o = HEAD_SIZE / 64;
    constexpr int vec_size = (vec_size_o == 3) ? 4 : vec_size_o;
    using scalar_vec = __attribute__((__vector_size__(vec_size * sizeof(scalar_t)))) scalar_t;
    using float_vec = __attribute__((__vector_size__(vec_size * sizeof(float)))) float;
    float_vec acc0 = {0.0f};
    float_vec acc1 = {0.0f};
    float_vec acc2 = {0.0f};
    float_vec acc3 = {0.0f};
    if (lane < HEAD_SIZE / vec_size)
    {
        int j = warp;
        for (; j + 12 < valid_num_partition; j += 16)
        {
            const scalar_vec value0 = *reinterpret_cast<const scalar_vec *>(tmp_out + j * HEAD_SIZE + lane * vec_size);
            const scalar_vec value1 =
                *reinterpret_cast<const scalar_vec *>(tmp_out + (j + 4) * HEAD_SIZE + lane * vec_size);
            const scalar_vec value2 =
                *reinterpret_cast<const scalar_vec *>(tmp_out + (j + 8) * HEAD_SIZE + lane * vec_size);
            const scalar_vec value3 =
                *reinterpret_cast<const scalar_vec *>(tmp_out + (j + 12) * HEAD_SIZE + lane * vec_size);
            const float weight0 = smem_weight[j] * inv_sum;
            const float weight1 = smem_weight[j + 4] * inv_sum;
            const float weight2 = smem_weight[j + 8] * inv_sum;
            const float weight3 = smem_weight[j + 12] * inv_sum;
            for (int i = 0; i < vec_size; ++i)
            {
                acc0[i] += combine_parallel_to_float(value0[i]) * weight0;
                acc1[i] += combine_parallel_to_float(value1[i]) * weight1;
                acc2[i] += combine_parallel_to_float(value2[i]) * weight2;
                acc3[i] += combine_parallel_to_float(value3[i]) * weight3;
            }
        }
        for (; j < valid_num_partition; j += 4)
        {
            const scalar_vec value = *reinterpret_cast<const scalar_vec *>(tmp_out + j * HEAD_SIZE + lane * vec_size);
            const float weight = smem_weight[j] * inv_sum;
            for (int i = 0; i < vec_size; ++i)
            {
                acc0[i] += combine_parallel_to_float(value[i]) * weight;
            }
        }
        for (int i = 0; i < vec_size; ++i)
        {
            smem_partial[warp * HEAD_SIZE + lane * vec_size + i] = (acc0[i] + acc1[i]) + (acc2[i] + acc3[i]);
        }
    }
    __syncthreads();

    if (warp == 0 && lane < HEAD_SIZE / vec_size)
    {
        scalar_vec result;
        for (int i = 0; i < vec_size; ++i)
        {
            const int col = lane * vec_size + i;
            const float sum = smem_partial[col] + smem_partial[HEAD_SIZE + col] + smem_partial[2 * HEAD_SIZE + col] +
                              smem_partial[3 * HEAD_SIZE + col];
            scalar_t converted;
            from_float(converted, sum);
            result[i] = converted;
        }
        scalar_t *out_head = out + (batch_idx * num_heads + head_idx) * HEAD_SIZE;
        *reinterpret_cast<scalar_vec *>(out_head + lane * vec_size) = result;
    }
}

#endif // PAGED_ATTENTION_CORE_COMBINE_H
