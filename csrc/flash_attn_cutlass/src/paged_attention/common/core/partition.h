// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_CORE_PARTITION_H
#define PAGED_ATTENTION_CORE_PARTITION_H

#include "types.h"

namespace pa
{
namespace core
{

constexpr int kMinPartitionPages = 4;
constexpr int kFixedPartitionPages = 8;

__host__ __device__ __forceinline__ int get_valid_num_partitions(int valid_num_block_pages,
                                                               int balanced_seq_len_tile,
                                                               int partition_pages = kMinPartitionPages)
{
    const int needed_partitions = DIVIDE_ROUND_UP(valid_num_block_pages, partition_pages);
    return MAX_T(1, MIN_T(balanced_seq_len_tile, needed_partitions));
}

} // namespace core
} // namespace pa

namespace pa_simple
{
// Computation tiles stay at 64 tokens for both supported physical page sizes.
constexpr int kPageSize = 64;

using pa::core::ceil_div;

struct Window
{
    int left, right;

    // The earliest query determines the first page that any query can see.
    __device__ int first_page(int seq_len, int mtp) const
    {
        if (left < 0)
            return 0;
        const int64_t first_token = int64_t(seq_len) - mtp - left;
        return first_token > 0 ? int(first_token / kPageSize) : 0;
    }
};
} // namespace pa_simple

// Backward-compatible global aliases.
using pa::core::get_valid_num_partitions;
using pa::core::kFixedPartitionPages;
using pa::core::kMinPartitionPages;

#endif // PAGED_ATTENTION_CORE_PARTITION_H
