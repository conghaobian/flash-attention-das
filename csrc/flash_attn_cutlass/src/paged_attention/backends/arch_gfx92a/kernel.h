// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#ifndef PAGED_ATTENTION_GFX92A_KERNEL_H
#define PAGED_ATTENTION_GFX92A_KERNEL_H

#include "policy.h"
#include "pipeline.h"
#include "combine.h"
#include "rowsplit.h"
#include "../../common/core/features.h"

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__)
namespace pa {
namespace arch {
namespace gfx92a {

// Layout addressing stays at the boundary. The same direct page pipeline
// serves BHSD and BSHD using explicit byte strides between tokens.
template <typename scalar_t, typename cache_t, int D, int DV, int LAYOUT, int KV_DTYPE, typename Policy>
__device__ __forceinline__ void paged_attention_direct_body(Paged_attention_kernel_params p)
{
    using namespace direct;
    constexpr int Q_ROWS = Policy::q_tile;
    constexpr int Mloop = Policy::mloop;
    constexpr int Q_TILES = Policy::num_q_tiles;
    constexpr int Q_PAD = 8;
    constexpr int Q_BYTES = Q_ROWS * (D + Q_PAD) * sizeof(scalar_t);
    constexpr bool FP16 = std::is_same<scalar_t, _Float16>::value;
    constexpr bool FP8 = std::is_same<cache_t, uint8_t>::value;
    constexpr bool E4M3 = KV_DTYPE == PA_DTYPE_E4M3;
    constexpr bool Q_AS_E4M3 = E4M3 && !FP16;
    constexpr bool Q_AS_FP16 = FP8 && !FP16 && !E4M3;
    using scalarx8_t = scalar_t __attribute__((vector_size(8 * sizeof(scalar_t))));
    using scalarx4_t = scalar_t __attribute__((vector_size(4 * sizeof(scalar_t))));
    using qk_t = std::conditional_t<Q_AS_E4M3, int16_t, std::conditional_t<Q_AS_FP16, _Float16, scalar_t>>;
    using qkx8_t = qk_t __attribute__((vector_size(8 * sizeof(qk_t))));
    using qkx4_t = qk_t __attribute__((vector_size(4 * sizeof(qk_t))));

    extern __shared__ char shared_mem[];
    const int tile = blockIdx.x % Q_TILES;
    const int head = blockIdx.x / Q_TILES;
    const int part = blockIdx.y;
    const int batch = blockIdx.z;
    const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x / WARP_SIZE);
    const int length = __builtin_amdgcn_readfirstlane(p.seq_lens[batch]);
    const int pages = DIVIDE_ROUND_UP(length, 64);
    const int parts = Policy::num_partitions_length(length, p.balanced_seq_len_tile);
    if (part >= parts) return;
    const bool slice = Policy::use_slice(pages, p.balanced_seq_len_tile);
    const int rows = p.num_heads / p.num_kv_heads;
    const int tile_rows = DIVIDE_ROUND_UP(rows, Q_TILES);
    const int tile_start = tile * tile_rows;
    const int heads_per_kv = rows / p.mtp;
    const float base_scale = p.scale * (p.q_scale ? *p.q_scale : 1.0f) * (p.k_scale ? *p.k_scale : 1.0f);
    float q_recovery = 1.0f;
    auto *smem_q = reinterpret_cast<scalar_t *>(shared_mem);
    float scores_max[Mloop], scores_sum[Mloop];
    float4_t acc_o[Mloop][DV / 16];
    attention_initialize<Mloop, DV>(scores_max, scores_sum, acc_o);

    QStage<scalarx8_t, D, 256, Q_ROWS> q_stage;
    issue_q_stage<scalarx8_t, scalar_t, D, 256, Q_ROWS>(
        q_stage, reinterpret_cast<const scalar_t *>(p.q), p.num_heads, p.num_kv_heads,
        p.mtp, head, batch, p.q_stride, tile_start, tile_rows);
    auto commit_q = [&]() {
        if constexpr (Q_AS_FP16 || Q_AS_E4M3)
        {
            const bool amortize = Mloop * D >= 512 || (!slice && pages > 4 * parts);
            if (!amortize)
            {
                commit_q_stage<scalarx8_t, scalar_t, D, 256, Q_ROWS, Q_PAD>(q_stage, smem_q, tile_rows);
                return -1.0f;
            }
            auto *scratch = reinterpret_cast<uint32_t *>(shared_mem +
                DirectEpilogueShape<Mloop, DV, 4>::meta_offset(Q_BYTES));
            float recovery;
            if constexpr (Q_AS_E4M3)
                recovery = e4m3::commit_q_stage_e4m3x2<scalarx8_t, scalar_t, D, 256, Q_ROWS, Q_PAD>(
                    q_stage, reinterpret_cast<uint8_t *>(smem_q), tile_rows, scratch);
            else
                recovery = commit_q_stage_fp16<scalarx8_t, scalar_t, D, 256, Q_ROWS, Q_PAD>(
                    q_stage, reinterpret_cast<_Float16 *>(smem_q), tile_rows, scratch);
            q_recovery = fabsf(recovery);
            return recovery;
        }
        else
        {
            commit_q_stage<scalarx8_t, scalar_t, D, 256, Q_ROWS, Q_PAD>(q_stage, smem_q, tile_rows);
            return 1.0f;
        }
    };
    auto score_mask = [&](auto &scores, int token, int si, int sg, int sj) {
        apply_score_fragment_mask(scores, token, si, sg, sj, tile_start, tile_rows,
            heads_per_kv, head, p.mtp, length, p.alibi_slopes, base_scale * q_recovery);
    };
    constexpr int K_HEAD_STRIDE = LAYOUT == PA_LAYOUT_BSHD ? D : 64 * D;
    constexpr int V_HEAD_STRIDE = LAYOUT == PA_LAYOUT_BSHD ? DV : 64 * DV;
    const int k_token_bytes = (LAYOUT == PA_LAYOUT_BSHD ? p.num_kv_heads : 1) * D * sizeof(cache_t);
    const int v_token_bytes = (LAYOUT == PA_LAYOUT_BSHD ? p.num_kv_heads : 1) * DV * sizeof(cache_t);
    const auto *k = reinterpret_cast<const uint8_t *>(static_cast<const cache_t *>(p.k_cache) + head * K_HEAD_STRIDE);
    const auto *v = reinterpret_cast<const uint8_t *>(static_cast<const cache_t *>(p.v_cache) + head * V_HEAD_STRIDE);
    const auto *table = p.block_tables + batch * p.max_num_blocks_per_seq;
    if constexpr (E4M3)
        e4m3::direct_fp8_page_loop<qkx8_t, qkx4_t, qk_t, Mloop, D, DV, 64, Q_PAD, FP16>(
            k, v, p.k_block_stride, p.v_block_stride, table, part, parts, warp, slice, pages,
            k_token_bytes, v_token_bytes, reinterpret_cast<const qk_t *>(smem_q), tile_rows,
            length, base_scale * M_LOG2E, scores_max, scores_sum, acc_o, commit_q, score_mask);
    else if constexpr (FP8)
        direct_fp8_page_loop<qkx8_t, qkx4_t, qk_t, Mloop, D, DV, 64, Q_PAD, FP16 || Q_AS_FP16>(
            k, v, p.k_block_stride, p.v_block_stride, table, part, parts, warp, slice, pages,
            k_token_bytes, v_token_bytes, reinterpret_cast<const qk_t *>(smem_q), tile_rows,
            length, base_scale * M_LOG2E, scores_max, scores_sum, acc_o, commit_q, score_mask);
    else
        direct_b16_page_loop<qkx8_t, qkx4_t, qk_t, Mloop, D, DV, 64, Q_PAD, FP16>(
            k, v, p.k_block_stride, p.v_block_stride, table, part, parts, warp, slice, pages,
            k_token_bytes, v_token_bytes, reinterpret_cast<const qk_t *>(smem_q), tile_rows,
            length, base_scale * M_LOG2E, scores_max, scores_sum, acc_o, commit_q, score_mask);

    const float score_scale = base_scale * q_recovery;
    if (p.s_aux_ptr != nullptr)
        apply_attention_sink<scalar_t, Mloop, DV, Q_TILES>(scores_max, scores_sum, acc_o,
            static_cast<const scalar_t *>(p.s_aux_ptr), score_scale, score_scale * M_LOG2E,
            warp, part, p.mtp, p.num_heads, p.num_kv_heads, head, tile);
    const bool split = parts > 1;
    const int row_stride = split ? p.balanced_seq_len_tile * DV : DV;
    auto *out = static_cast<scalar_t *>(p.out);
    auto *tmp = static_cast<scalar_t *>(p.out_tmp);
    const int head_start = head * heads_per_kv;
    auto output_row = [&](int local_row) {
        const int row = tile_start + local_row;
        return head_start + (row / heads_per_kv) * (p.num_kv_heads * heads_per_kv) + row % heads_per_kv;
    };
    const float value_scale = p.v_scale ? *p.v_scale : 1.0f;
    auto store_o = [&](int row, int col, float4_t sums) {
        sums *= value_scale;
        const scalarx4_t packed = {from_float<scalar_t>(sums[0]), from_float<scalar_t>(sums[1]),
                                   from_float<scalar_t>(sums[2]), from_float<scalar_t>(sums[3])};
        auto *base = split ? tmp + pa::core::kOutTmpOffset + part * DV : out;
        *reinterpret_cast<scalarx4_t *>(base + (batch * p.num_heads + output_row(row)) * row_stride + col) = packed;
    };
    auto store_meta = [&](int row, float maximum, float sum) {
        if (split)
        {
            const int offset = (batch * p.num_heads + output_row(row)) * p.balanced_seq_len_tile + part;
            reinterpret_cast<float *>(tmp)[offset] = sum;
            reinterpret_cast<float *>(tmp + pa::core::kMaxTmpOffset)[offset] = maximum * (score_scale * M_LOG2E);
        }
    };
    direct_epilogue<Mloop, DV, 4, Q_BYTES>(scores_max, scores_sum, acc_o, shared_mem,
        tile_rows, warp, score_scale * M_LOG2E, store_o, store_meta);
}

template <typename scalar_t, typename cache_t, int D, int DV, int LAYOUT, int KV_DTYPE, typename Policy,
          bool HAS_OPTIONAL_FEATURES = true, bool DEFAULT_SCALES = false>
__global__ __launch_bounds__(256) void paged_attention_direct_kernel(Paged_attention_kernel_params p)
{
    // The host checks scalars and pointer presence without reading device
    // tensors. Constant scales eliminate their loads and output multiplies.
    if constexpr (DEFAULT_SCALES) DefaultScale<D>::apply(p);
    if constexpr (!HAS_OPTIONAL_FEATURES)
    {
        p.alibi_slopes = nullptr;
        p.s_aux_ptr = nullptr;
    }
    paged_attention_direct_body<scalar_t, cache_t, D, DV, LAYOUT, KV_DTYPE, Policy>(p);
}

// The dispatch is uniform for the CTA and reads the actual device sequence
// length. In mixed-length batches, both branches write the same physical
// partial stride while retaining their original scheduling budgets.
template <int D, int KV_DTYPE, typename Direct, typename C, bool DEFAULT_SCALES = false>
__global__ __launch_bounds__(256, 1) void paged_attention_long_kernel(
    Paged_attention_kernel_params p, int rowsplit_budget)
{
    using Policy = rowsplit::LongPolicy<Direct, C>;
    if constexpr (DEFAULT_SCALES) DefaultScale<D>::apply(p);
    // C::eligible selects this kernel only when both features are absent.
    p.alibi_slopes = nullptr;
    p.s_aux_ptr = nullptr;
    const int length = __builtin_amdgcn_readfirstlane(p.seq_lens[blockIdx.z]);
    if (Policy::use_rowsplit(length)) rowsplit::body<C, KV_DTYPE>(p, rowsplit_budget);
    else paged_attention_direct_body<uint16_t, uint8_t, D, D, PA_LAYOUT_BHSD, KV_DTYPE, Direct>(p);
}

} // namespace gfx92a
} // namespace arch
} // namespace pa
#endif
#endif // PAGED_ATTENTION_GFX92A_KERNEL_H
