// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_OPT_QUERY_DEAL_H
#define PAGED_ATTENTION_OPT_QUERY_DEAL_H

#include "../../common/core/convert.h"
#include "../../common/core/types.h"

#include <type_traits>

namespace pa
{
namespace opt
{

template <typename query_t,
          typename q_lds_t,
          int HEAD_SIZE,
          int NUM_THREADS,
          int Q_LDS_PAD,
          int NUM_Q_TILES,
          typename ConvertFn>
__forceinline__ __device__ void prefetch_q_to_lds_loop(const query_t *q,
                                                       q_lds_t *smem_q,
                                                       int num_heads,
                                                       int num_kv_heads,
                                                       int mtp,
                                                       int kv_head_idx,
                                                       int batch_idx,
                                                       int q_stride,
                                                       int q_tile_idx,
                                                       ConvertFn convert_fn)
{
    const int tid = threadIdx.x;
    const int num_q_heads = num_heads / mtp;
    const int num_q_heads_per_kv_head = num_q_heads / num_kv_heads;
    const int q_head_idx = num_q_heads_per_kv_head * kv_head_idx;
    const query_t *q_ptr = q + batch_idx * q_stride + q_head_idx * HEAD_SIZE;
    const int seqlen_q_per_kv_head = num_heads / num_kv_heads;
    const int q_seqlen_stride = num_q_heads * HEAD_SIZE;
    const int q_seqlen_data_num = num_q_heads_per_kv_head * HEAD_SIZE;

    const int rows_per_tile = DIVIDE_ROUND_UP(seqlen_q_per_kv_head, NUM_Q_TILES);
    const int start_row = q_tile_idx * rows_per_tile;
    const int tile_rows = MIN_T(rows_per_tile, seqlen_q_per_kv_head - start_row);

    const int num_q_start = start_row * HEAD_SIZE;
    const int num_q_end = num_q_start + tile_rows * HEAD_SIZE;

    for (int i = (tid * 8 + num_q_start); i < num_q_end; i += NUM_THREADS * 8)
    {
        const int q_seqlen_idx = i / q_seqlen_data_num;
        const int q_offset = q_seqlen_idx * q_seqlen_stride + i % q_seqlen_data_num;
        const int local_i = i - num_q_start;
        const int q_row = local_i / HEAD_SIZE;
        const int q_col = local_i % HEAD_SIZE;
        convert_fn(q_ptr + q_offset, smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + q_col);
    }
    __syncthreads();
}

template <typename query_t,
          typename q_compute_t,
          bool is_e4m3,
          int HEAD_SIZE,
          int NUM_THREADS,
          int Q_LDS_PAD,
          int NUM_Q_TILES>
__forceinline__ __device__ void prefetch_q_to_lds(const query_t *q,
                                                  void *smem_q,
                                                  int num_heads,
                                                  int num_kv_heads,
                                                  int mtp,
                                                  int kv_head_idx,
                                                  int batch_idx,
                                                  int q_stride,
                                                  int q_tile_idx)
{
    static_assert(sizeof(query_t) == sizeof(uint16_t) || sizeof(query_t) == sizeof(uint8_t),
                  "prefetch_q_to_lds: unsupported query_t size");

    if constexpr (sizeof(query_t) == sizeof(uint16_t) && !is_e4m3)
    {
        using queryx8_t = __attribute__((__vector_size__(8 * sizeof(query_t)))) query_t;
        prefetch_q_to_lds_loop<query_t, query_t, HEAD_SIZE, NUM_THREADS, Q_LDS_PAD, NUM_Q_TILES>(
            q,
            reinterpret_cast<query_t *>(smem_q),
            num_heads,
            num_kv_heads,
            mtp,
            kv_head_idx,
            batch_idx,
            q_stride,
            q_tile_idx,
            [](const query_t *src, query_t *dst) {
                *reinterpret_cast<queryx8_t *>(dst) = *reinterpret_cast<const queryx8_t *>(src);
            });
    }
    else if constexpr (sizeof(query_t) == sizeof(uint16_t) && is_e4m3)
    {
        using queryx8_t = __attribute__((__vector_size__(8 * sizeof(query_t)))) query_t;
        prefetch_q_to_lds_loop<query_t, uint8_t, HEAD_SIZE, NUM_THREADS, Q_LDS_PAD, NUM_Q_TILES>(
            q,
            reinterpret_cast<uint8_t *>(smem_q),
            num_heads,
            num_kv_heads,
            mtp,
            kv_head_idx,
            batch_idx,
            q_stride,
            q_tile_idx,
            [](const query_t *src, uint8_t *dst) {
                const queryx8_t v = *reinterpret_cast<const queryx8_t *>(src);
                intx2 packed;
                packed[0] = to_f8_from_f32<is_e4m3>(to_float(v[0]), to_float(v[1]), to_float(v[2]), to_float(v[3]));
                packed[1] = to_f8_from_f32<is_e4m3>(to_float(v[4]), to_float(v[5]), to_float(v[6]), to_float(v[7]));
                *reinterpret_cast<intx2 *>(dst) = packed;
            });
    }
    else if constexpr (sizeof(query_t) == sizeof(uint8_t) && !is_e4m3)
    {
        // Only E5M2 queries are expanded to 16-bit compute type in LDS.
        static_assert(!is_e4m3 && sizeof(q_compute_t) == sizeof(uint16_t),
                      "b8_to_b16 query expansion only supports E5M2 -> 16-bit");
        using q_ldsx8_t = __attribute__((__vector_size__(8 * sizeof(q_compute_t)))) q_compute_t;
        prefetch_q_to_lds_loop<query_t, q_compute_t, HEAD_SIZE, NUM_THREADS, Q_LDS_PAD, NUM_Q_TILES>(
            q,
            reinterpret_cast<q_compute_t *>(smem_q),
            num_heads,
            num_kv_heads,
            mtp,
            kv_head_idx,
            batch_idx,
            q_stride,
            q_tile_idx,
            [](const query_t *src, q_compute_t *dst) {
                const auto raw = *reinterpret_cast<const uint8x8_t *>(src);
                *reinterpret_cast<q_ldsx8_t *>(dst) = decode_fp8x8_to_b16x8<q_ldsx8_t, q_compute_t, false>(raw);
            });
    }
    else
    {
        prefetch_q_to_lds_loop<query_t, uint8_t, HEAD_SIZE, NUM_THREADS, Q_LDS_PAD, NUM_Q_TILES>(
            q,
            reinterpret_cast<uint8_t *>(smem_q),
            num_heads,
            num_kv_heads,
            mtp,
            kv_head_idx,
            batch_idx,
            q_stride,
            q_tile_idx,
            [](const query_t *src, uint8_t *dst) {
                *reinterpret_cast<intx2 *>(dst) = *reinterpret_cast<const intx2 *>(src);
            });
    }
}

} // namespace opt
} // namespace pa

#endif // PAGED_ATTENTION_OPT_QUERY_DEAL_H
