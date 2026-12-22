// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX936_BSHD_B16_H
#define PAGED_ATTENTION_GFX936_BSHD_B16_H

#include "../../common/common.h"
#include "../../common/core/config.h"
#include "../../common/direct/chunk_combine.h"
#include "../../common/direct/policy.h"
#include "policy.h"
#include <type_traits>

// gfx936 BSHD paged attention for 16-bit KV (BF16/FP16 Q with matching K/V).
// Main kernel, the three partition-merge kernels and the launcher.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)

namespace pa {
namespace arch {
namespace gfx936 {
namespace bshd {
namespace b16 {

// ===== Device side: kernels and helpers =====

// The buffer resource type, its raw 128-bit load and the mmac intrinsics come
// from paged_attention_common.h; only the bounded resource below is local.
using u16x4_t = uint16_t __attribute__((ext_vector_type(4)));
using u16x8_t = uint16_t __attribute__((ext_vector_type(8)));

// Partition accounting unit (tokens), shared with the combine kernels.
constexpr int CHUNK = 32;
// V staging: 64 dims (128 bytes) per token row; 136-byte rows put the four lane groups of a fragment read on
// different LDS banks.
constexpr int V_GROUP_DIMS = 64;
constexpr int V_ROW_BYTES = 136;

#if defined(__gfx936__)
// Unlike make_page_rsrc, this one sets num_records to the step's own extent so
// the hardware returns zero past the end of the tokens this wave may read.
__device__ __forceinline__ buffer_rsrc_t make_rsrc(const uint8_t* base, int bytes)
{
    const uint64_t a = reinterpret_cast<uint64_t>(base);
    return {static_cast<int>(a), static_cast<int>(a >> 32), bytes, 0x00020000};
}

__device__ __forceinline__ u16x8_t load16(buffer_rsrc_t r, int voff, int soff)
{
    return __builtin_bit_cast(u16x8_t, raw_buffer_load_b128(r, voff, soff, 0));
}

template <bool F16>
__device__ __forceinline__ void mmac16(const u16x4_t& a, const u16x4_t& b, float4_t& c)
{
    if constexpr (F16) builtin_amdgcn_mmac<half4_t, true>(__builtin_bit_cast(half4_t, a), __builtin_bit_cast(half4_t, b), c);
    else builtin_amdgcn_mmac<u16x4_t, false>(a, b, c);
}
#endif

// Large Q tiles stay in LDS so the accumulator, K and V fragments fit in VGPRs.
__host__ __device__ constexpr bool q_in_lds(int d, int mw) { return d * mw > 256; }
__host__ __device__ constexpr int q_lds_stride(int d) { return 2 * d + 16; }      // bytes
// Tokens a wave consumes per step: K and V fragments of a step take D / 4 bytes per lane each.
__host__ __device__ constexpr int step_tokens(int d) { return d <= 128 ? 32 : 16; }
// Epilogue merge width: one 16-row x RED_COLS block of every wave per round.
__host__ __device__ constexpr int red_cols(int waves, int d) { return (waves == 4 && d % 128 == 0) ? 128 : 64; }

// Partitions actually used: at most one CTA per CU (one_wave_parts) unless the
// sequence is long enough for the wider grid to pay for its extra partials.
__device__ __forceinline__ int valid_partitions(int chunks, int grid_parts, int one_wave_parts, int min_chunks)
{
    if (grid_parts > one_wave_parts) {
        if (chunks >= 8 * grid_parts) return grid_parts;
        const int two = MIN_T(grid_parts, 2 * one_wave_parts);
        if (two > one_wave_parts && chunks >= 4 * two) return two;
    }
    return MAX_T(1, MIN_T(one_wave_parts, DIVIDE_ROUND_UP(chunks, min_chunks)));
}

template <typename scalar_t, int D, int MW, int S, bool BF16RED>
__launch_bounds__(S * WARP_SIZE)
__global__ void pa_bshd_b16(
    scalar_t* __restrict__ out, scalar_t* __restrict__ out_tmp,
    const scalar_t* __restrict__ q, const scalar_t* __restrict__ k_cache, const scalar_t* __restrict__ v_cache,
    const int* __restrict__ block_tables, const int* __restrict__ seq_lens,
    int num_q_heads, int num_kv_heads, int mtp, int row_groups, int max_num_blocks_per_seq,
    int q_stride, int k_block_stride, int v_block_stride, int grid_parts, int one_wave_parts, int min_chunks)
{
#if defined(__gfx936__)
    extern __shared__ char shared_mem[];
    constexpr bool F16 = std::is_same<scalar_t, _Float16>::value;
    constexpr int CH = step_tokens(D);
    constexpr int KB = D / 32;              // 32-dim (64-byte) K / Q blocks
    constexpr int NT = D / 16;              // 16-dim output tiles
    constexpr int NI = CH / 16;             // 16-token score tiles per step
    constexpr int NG = D / V_GROUP_DIMS;    // 64-dim V staging groups
    constexpr int ROWS = 16 * MW;
    constexpr float scale = (D == 64 ? 0.125f : (D == 128 ? 0.0883883476f : (D == 192 ? 0.0721687836f : 0.0625f)));
    constexpr float scale_log2 = scale * M_LOG2E;

    const int kv_head = blockIdx.x / row_groups;
    const int rg = blockIdx.x % row_groups;
    const int part = blockIdx.y;
    const int b = blockIdx.z;
    const int valid = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    // Partition count in 32-token units (shared with the combine kernels); work is split in CH-token steps.
    const int nparts = valid_partitions(DIVIDE_ROUND_UP(valid, CHUNK), grid_parts, one_wave_parts, min_chunks);
    if (part >= nparts) return;
    const int chunks = DIVIDE_ROUND_UP(valid, CH);

    const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x / WARP_SIZE);
    const int lane = threadIdx.x % WARP_SIZE;
    const int r = lane & 15;
    const int g = lane >> 4;
    const int hpk = num_q_heads / num_kv_heads;
    const int R = hpk * mtp;
    const int row0 = rg * ROWS;
    const int num_heads = num_q_heads * mtp;

    const int c_begin = static_cast<int>(static_cast<int64_t>(part) * chunks / nparts);
    const int c_end = static_cast<int>(static_cast<int64_t>(part + 1) * chunks / nparts);

    const int* table = block_tables + static_cast<int64_t>(b) * max_num_blocks_per_seq;
    // Byte addressing: token rows interleave the KV heads.
    const int token_stride = num_kv_heads * D * 2;
    const uint8_t* k_head = reinterpret_cast<const uint8_t*>(k_cache) + kv_head * D * 2;
    const uint8_t* v_head = reinterpret_cast<const uint8_t*>(v_cache) + kv_head * D * 2;
    auto page_of = [&](int c) { return c / (64 / CH); };
    auto step_base = [&](const uint8_t* head, int block_stride, int c, int phys) {
        return head + static_cast<int64_t>(phys) * block_stride * 2 + (c % (64 / CH)) * CH * token_stride;
    };

    // K fragment rows: tile i column n holds step token 16*i + 4*(n&3) + (n>>2). With the MMAC result layout
    // (lane (r, g) value j = column g + 4j) lane group g scores tokens 16i + 4g .. 16i + 4g + 3, which is the
    // k-group order of the P fragment. Lane group g holds dims 32kb + 8g .. 32kb + 8g + 7 of every 32-dim block,
    // matching the Q fragment, so the two 16x16x16 MMACs of a block use halves 0-3 and 4-7.
    const int k_voff = (4 * (r & 3) + (r >> 2)) * token_stride + 16 * g;
    // V rows: load (i, cb) covers step rows 16i + (lane >> 2), bytes 64cb + 16 (lane & 3) of the head row.
    const int v_row = lane >> 2;
    const int v_voff = v_row * token_stride + 16 * (lane & 3);

    u16x8_t kf[NI][KB];
    u16x8_t vf[NI][KB];
    auto issue_k = [&](int c, int phys) {
        const auto rs = make_rsrc(step_base(k_head, k_block_stride, c, phys), CH * token_stride);
        #pragma unroll
        for (int i = 0; i < NI; ++i)
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) kf[i][kb] = load16(rs, k_voff, 16 * i * token_stride + 64 * kb);
    };
    auto issue_v = [&](int c, int phys) {
        const auto rs = make_rsrc(step_base(v_head, v_block_stride, c, phys), CH * token_stride);
        #pragma unroll
        for (int i = 0; i < NI; ++i)
            #pragma unroll
            for (int cb = 0; cb < KB; ++cb) vf[i][cb] = load16(rs, v_voff, 16 * i * token_stride + 64 * cb);
    };

    int c = c_begin + warp;
    if (c < c_end) { const int phys = table[page_of(c)]; issue_k(c, phys); issue_v(c, phys); }

    // Q: register fragments for small tiles, an LDS tile otherwise.
    constexpr bool QL = q_in_lds(D, MW);
    constexpr int QS = q_lds_stride(D);
    uint8_t* v_lds = reinterpret_cast<uint8_t*>(shared_mem) + warp * (CH * V_ROW_BYTES);
    uint8_t* q_lds = reinterpret_cast<uint8_t*>(shared_mem) + S * CH * V_ROW_BYTES;
    auto load_q8 = [&](int gr, int col) {     // 8 elements of Q row gr starting at column col
        u16x8_t v = {0, 0, 0, 0, 0, 0, 0, 0};
        if (gr < R) {
            const int qrow = (gr / hpk) * num_q_heads + kv_head * hpk + gr % hpk;
            v = *reinterpret_cast<const u16x8_t*>(q + static_cast<int64_t>(b) * q_stride + static_cast<int64_t>(qrow) * D + col);
        }
        return v;
    };
    u16x8_t qf[QL ? 1 : MW][QL ? 1 : KB];
    if constexpr (QL) {
        for (int i = threadIdx.x; i < ROWS * (D / 8); i += S * WARP_SIZE) {
            const int row = i / (D / 8), col = (i % (D / 8)) * 8;
            *reinterpret_cast<u16x8_t*>(q_lds + row * QS + col * 2) = load_q8(row0 + row, col);
        }
        __syncthreads();
    } else {
        #pragma unroll
        for (int m = 0; m < MW; ++m)
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) qf[m][kb] = load_q8(row0 + m * 16 + r, 32 * kb + 8 * g);
    }
    auto q_frag = [&](int m, int kb) {
        if constexpr (QL) return *reinterpret_cast<const u16x8_t*>(q_lds + (m * 16 + r) * QS + 64 * kb + 16 * g);
        else return qf[m][kb];
    };
    // Causal limit per row: token index must be <= limit.
    int limit[MW];
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        const int gr = MIN_T(row0 + m * 16 + r, R - 1);
        limit[m] = valid - mtp + gr / hpk;
    }

    float row_max[MW], row_sum[MW];
    float4_t acc[MW][NT];
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        row_max[m] = -FLT_MAX;
        row_sum[m] = 0.0f;
        #pragma unroll
        for (int i = 0; i < NT; ++i) acc[m][i] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    // Peel the known-zero initial recurrence at compile time.
    auto process_chunk = [&]<bool INITIAL>() {
        const int next = c + S;
        const int next_phys = next < c_end ? table[page_of(next)] : 0;
        const int base_tok = c * CH;
        // ---- S = Q K^T over the CH-token step.
        float4_t s[MW][NI];
        #pragma unroll
        for (int m = 0; m < MW; ++m)
            #pragma unroll
            for (int i = 0; i < NI; ++i) s[m][i] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            #pragma unroll
            for (int m = 0; m < MW; ++m) {
                const u16x8_t qcur = q_frag(m, kb);
                const u16x4_t* qv = reinterpret_cast<const u16x4_t*>(&qcur);
                #pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const u16x4_t* kv = reinterpret_cast<const u16x4_t*>(&kf[i][kb]);
                    mmac16<F16>(qv[0], kv[0], s[m][i]);
                    mmac16<F16>(qv[1], kv[1], s[m][i]);
                }
            }
        }
        if (next < c_end) issue_k(next, next_phys);

        // ---- Causal / tail mask: only steps reaching the last mtp tokens.
        if (base_tok + CH - 1 > valid - mtp) {
            #pragma unroll
            for (int m = 0; m < MW; ++m)
                #pragma unroll
                for (int i = 0; i < NI; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (base_tok + 16 * i + 4 * g + j > limit[m]) s[m][i][j] = -INFINITY;
        }

        // ---- Online softmax.
        u16x4_t p[MW][NI];
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            float mx = -INFINITY;
            #pragma unroll
            for (int i = 0; i < NI; ++i)
                mx = MAX_T(mx, MAX_T(MAX_T(s[m][i][0], s[m][i][1]), MAX_T(s[m][i][2], s[m][i][3])));
            mx = MAX_T(mx, __shfl_xor_tmp(mx, 32));
            mx = MAX_T(mx, __shfl_swap16(mx));
            const float new_max = MAX_T(row_max[m], mx);
            float alpha = 1.0f;
            if constexpr (!INITIAL)
                alpha = __builtin_amdgcn_exp2f((row_max[m] - new_max) * scale_log2);
            const float base = new_max * scale_log2;
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < NI; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s[m][i][j] = __builtin_amdgcn_exp2f(s[m][i][j] * scale_log2 - base);
                    sum += s[m][i][j];
                }
            sum += __shfl_xor_tmp(sum, 32);
            sum += __shfl_swap16(sum);
            if constexpr (INITIAL) {
                row_sum[m] = sum;
            } else {
                row_sum[m] = row_sum[m] * alpha + sum;
                #pragma unroll
                for (int i = 0; i < NT; ++i) acc[m][i] *= alpha;
            }
            row_max[m] = new_max;
            #pragma unroll
            for (int i = 0; i < NI; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) p[m][i][j] = __builtin_bit_cast(uint16_t, from_float<scalar_t>(s[m][i][j]));
        }

        // ---- V: zero rows past the sequence end (P is already zero there), stage 64 dims at a time,
        // read 4-token columns, MMAC.
        if (base_tok + CH > valid) {
            #pragma unroll
            for (int i = 0; i < NI; ++i)
                #pragma unroll
                for (int cb = 0; cb < KB; ++cb)
                    if (base_tok + 16 * i + v_row >= valid) vf[i][cb] = u16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }
        #pragma unroll
        for (int vg = 0; vg < NG; ++vg) {
            #pragma unroll
            for (int i = 0; i < NI; ++i)
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint8_t* dst = v_lds + (16 * i + v_row) * V_ROW_BYTES + 64 * h + 16 * (lane & 3);
                    const u16x8_t x = vf[i][2 * vg + h];
                    *reinterpret_cast<uint64_t*>(dst) = __builtin_bit_cast(uint64_t, u16x4_t{x[0], x[1], x[2], x[3]});
                    *reinterpret_cast<uint64_t*>(dst + 8) = __builtin_bit_cast(uint64_t, u16x4_t{x[4], x[5], x[6], x[7]});
                }
            asm volatile("" ::: "memory");
            if (vg + 1 == NG && next < c_end) issue_v(next, next_phys);
            #pragma unroll
            for (int i = 0; i < NI; ++i)
                #pragma unroll
                for (int tl = 0; tl < 4; ++tl) {
                    // B fragment: dim 16tl + r of this group, tokens 16i + 4g .. 16i + 4g + 3.
                    const uint8_t* src = v_lds + (16 * i + 4 * g) * V_ROW_BYTES + 2 * (16 * tl + r);
                    u16x4_t fv;
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) fv[e] = *reinterpret_cast<const uint16_t*>(src + e * V_ROW_BYTES);
                    #pragma unroll
                    for (int m = 0; m < MW; ++m) mmac16<F16>(p[m][i], fv, acc[m][4 * vg + tl]);
                }
            asm volatile("" ::: "memory");
        }
    };
    if (c < c_end) {
        process_chunk.template operator()<true>();
        c += S;
    }
    for (; c < c_end; c += S)
        process_chunk.template operator()<false>();

    // ---- Merge the S waves of this CTA (same rows, disjoint steps).
    __syncthreads();
    float* ms_max = reinterpret_cast<float*>(shared_mem);
    float* ms_sum = ms_max + S * ROWS;
    // Accumulators and max/sum stay FP32. BF16 output can use BF16
    // inter-wave exchange; other dtypes retain FP32 exchange.
    using red_t = typename std::conditional<BF16RED, scalar_t, float>::type;
    red_t* red = reinterpret_cast<red_t*>(ms_sum + S * ROWS + 16);
    if (g == 0) {
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            ms_max[warp * ROWS + m * 16 + r] = row_max[m];
            ms_sum[warp * ROWS + m * 16 + r] = row_sum[m];
        }
    }
    __syncthreads();
    float fin_max[MW], fin_sum[MW];
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        float M = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < S; ++w) M = MAX_T(M, ms_max[w * ROWS + m * 16 + r]);
        float L = 0.0f;
        #pragma unroll
        for (int w = 0; w < S; ++w)
            L += ms_sum[w * ROWS + m * 16 + r] * __builtin_amdgcn_exp2f((ms_max[w * ROWS + m * 16 + r] - M) * scale_log2);
        fin_max[m] = M;
        fin_sum[m] = L;
        const float f = __builtin_amdgcn_exp2f((row_max[m] - M) * scale_log2) / (L + 1e-6f);
        #pragma unroll
        for (int i = 0; i < NT; ++i) acc[m][i] *= f;
    }

    const bool final_out = nparts == 1;
    constexpr int RC = red_cols(S, D);
    constexpr int RS = RC + 4;
    const int tid = threadIdx.x;
    using rx4 = __attribute__((__vector_size__(4 * sizeof(red_t)))) red_t;
    using sx8 = __attribute__((__vector_size__(8 * sizeof(scalar_t)))) scalar_t;
    auto head_of = [&](int gr) { return (gr / hpk) * num_q_heads + kv_head * hpk + gr % hpk; };
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        #pragma unroll
        for (int blk = 0; blk < D / RC; ++blk) {
            __syncthreads();
            // acc tile t holds dims 16t + g + 4j.
            #pragma unroll
            for (int tl = 0; tl < RC / 16; ++tl)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    red[(warp * 16 + r) * RS + 16 * tl + 4 * j + g] =
                        from_float<red_t>(acc[m][blk * (RC / 16) + tl][j]);
            __syncthreads();
            for (int item = tid; item < 16 * RC / 8; item += S * WARP_SIZE) {
                const int rr = item / (RC / 8);
                const int d8 = (item % (RC / 8)) * 8;
                float sum8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int w = 0; w < S; ++w) {
                    const rx4 lo = *reinterpret_cast<const rx4*>(red + (w * 16 + rr) * RS + d8);
                    const rx4 hi = *reinterpret_cast<const rx4*>(red + (w * 16 + rr) * RS + d8 + 4);
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        sum8[e] += to_float(lo[e]);
                        sum8[e + 4] += to_float(hi[e]);
                    }
                }
                const int gr = row0 + m * 16 + rr;
                if (gr < R) {
                    const int head_all = head_of(gr);
                    sx8 o;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) o[e] = from_float<scalar_t>(sum8[e]);
                    scalar_t* dst = final_out
                        ? out + (static_cast<int64_t>(b) * num_heads + head_all) * D
                        : out_tmp + pa::core::kOutTmpOffset + ((static_cast<int64_t>(b) * num_heads + head_all) * grid_parts + part) * D;
                    *reinterpret_cast<sx8*>(dst + blk * RC + d8) = o;
                }
            }
        }
    }
    if (final_out) return;
    if (warp == 0 && g == 0) {
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            const int gr = row0 + m * 16 + r;
            if (gr < R) {
                const int64_t off = (static_cast<int64_t>(b) * num_heads + head_of(gr)) * grid_parts + part;
                reinterpret_cast<float*>(out_tmp)[off] = fin_sum[m];
                reinterpret_cast<float*>(out_tmp + pa::core::kMaxTmpOffset)[off] = fin_max[m] * scale_log2;
            }
        }
    }
#endif
}

template <typename scalar_t, int D>
__global__ __launch_bounds__(256) void pa_bshd_b16_combine(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ out_tmp, const int* __restrict__ seq_lens,
    int grid_parts, int one_wave_parts, int num_heads, int min_chunks)
{
    __shared__ float weight[1024];
    __shared__ float partial[4 * D];
    __shared__ float scalars[8];
    const int head = blockIdx.x, b = blockIdx.y;
    const int valid = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    const int np = valid_partitions(DIVIDE_ROUND_UP(valid, CHUNK), grid_parts, one_wave_parts, min_chunks);
    if (np == 1) return;
    pa::direct::chunk_combine_body<scalar_t, D>(
        out, out_tmp, b, head, num_heads, grid_parts, np, weight, partial, scalars);
}

template <typename scalar_t, int D, bool WIDE, bool DYNAMIC = false>
__global__ __launch_bounds__(256) void pa_bshd_b16_combine_column_waves(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ out_tmp, const int* __restrict__ seq_lens,
    int grid_parts, int one_wave_parts, int num_heads, int min_chunks)
{
    const int head = blockIdx.x, b = blockIdx.y;
    const int valid = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    const int cap = DYNAMIC ? (valid >= 32768 ? grid_parts : one_wave_parts) : grid_parts;
    const int one = DYNAMIC ? cap : one_wave_parts;
    const int np = valid_partitions(DIVIDE_ROUND_UP(valid, CHUNK), cap, one, min_chunks);
    if (np == 1) return;
    pa::direct::chunk_combine_column_waves_body<scalar_t, D, WIDE>(
        out, out_tmp, b, head, num_heads, grid_parts, np);
}

// ---------------------------------------------------------------------------
// Host side: launch parameters per layout. They sit outside the macro calls
// because the arguments of HEADSIZE_SWITCH / BOOL_SWITCH may not contain
// preprocessor directives.
// ---------------------------------------------------------------------------
// Each wave handles 16 * MW rows of Q and consumes CH tokens per step.
template <int HEAD_SIZE, bool WIDE>
struct LaunchShape {
    static constexpr int MW = WIDE ? 2 : 1;
    static constexpr int CH = step_tokens(HEAD_SIZE);
};

// LDS used by the main loop, in bytes, excluding the cross-wave reduction area.
__host__ __device__ constexpr int main_lds_bytes(int d, int mw, int ch, int s)
{
    return s * ch * V_ROW_BYTES + (q_in_lds(d, mw) ? 16 * mw * q_lds_stride(d) : 0);
}

} // namespace b16
} // namespace bshd
} // namespace gfx936
} // namespace arch
} // namespace pa
#endif

#endif // PAGED_ATTENTION_GFX936_BSHD_B16_H
