// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX936_POLICY_H
#define PAGED_ATTENTION_GFX936_POLICY_H

#include "../../common/core/params.h"
#include "../../common/direct/policy.h"
#include "../../common/common.h"
#include "../../common/core/config.h"
#include "../../common/structs.h"

// Scheduling for the gfx936 BHSD path: the device's SIMD count, the Q reuse
// bucket, and the direct FP8 page configuration (ring depth, CTAs per CU).
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace pa {
namespace arch {
namespace gfx936 {

// Configuration shared by BHSD and BSHD on the FP8 KV direct-load path; ENABLED is
// supplied per layout with the head sizes that layout covers.
//  K: in QK's B operand a lane (n = lane & 15, g = lane >> 4) needs the contiguous
//     channels of token 4n+i, so every lane loads the g-th 16 bytes of that token
//     within each 64-channel group directly, with no ds_permute. One such group
//     (4 tokens x 16 bytes) is called a K chunk.
//  V: lane n holds CH = HEAD_SIZE_V / 16 contiguous channels and, inside every
//     16-token tile, four consecutive tokens - exactly the token order of PV's B
//     operand, so no LDS transpose is needed. Column n of acc_o's q-th tile maps to
//     channel CH * n + q, and the epilogue restores the channel order when writing
//     to LDS.
//  E5M2 is a truncated FP16, so putting the byte into FP16's high 8 bits is already
//  exact; PV therefore uses FP16 mmac (with deferred rescaling P stays within 256).
//  K chunks and V tiles use K_AHEAD / V_AHEAD register slots as a prefetch ring:
//  the next data is issued as soon as a slot is consumed, and past the end of the
//  current page it prefetches the same warp's next page, hiding the inter-page
//  memory latency.
// ---------------------------------------------------------------------------
template <int HEAD_SIZE, int HEAD_SIZE_V, int Mloop, bool ENABLED>
struct DirectFp8ConfigBase {
    static constexpr bool enabled = ENABLED;
    static constexpr int K_CHUNKS = HEAD_SIZE / 64;
    static constexpr int V_CH = HEAD_SIZE_V / 16;
    static constexpr int V_NW = V_CH / 4;
    // Register budget: acc_o takes Mloop * HEAD_SIZE_V / 4 VGPRs, so the larger
    // the size the fewer prefetch slots are left.
    static constexpr int ACC_VGPRS = Mloop * HEAD_SIZE_V / 4;
    // With HEAD_SIZE == 192 (3 chunks) the slot count must divide 3, so a medium
    // size uses 3.
    static constexpr int K_AHEAD = ACC_VGPRS >= 128 ? 1 : (ACC_VGPRS >= 64 ? (K_CHUNKS < 2 ? K_CHUNKS : (K_CHUNKS % 2 == 0 ? 2 : K_CHUNKS)) : K_CHUNKS);
    static constexpr int V_AHEAD = ACC_VGPRS >= 128 ? 1 : (ACC_VGPRS >= 64 ? 2 : 4);
    static_assert(!enabled || (K_CHUNKS % K_AHEAD == 0 && 4 % V_AHEAD == 0), "ring slots must repeat per page");
    // Blocks per CU: when the MMA work per page (Mloop * HEAD_SIZE) is large, two
    // blocks are co-resident so that MMA overlaps the other block's memory access
    // and decoding.
    static constexpr int CTAS_PER_CU = (Mloop * HEAD_SIZE / 128) < 1 ? 1 : ((Mloop * HEAD_SIZE / 128) > 2 ? 2 : (Mloop * HEAD_SIZE / 128));
};

namespace bhsd {

// This layout supports 64/128/256, but not 192.
template <int HEAD_SIZE, int HEAD_SIZE_V, int Mloop>
struct DirectFp8Config
    : DirectFp8ConfigBase<HEAD_SIZE, HEAD_SIZE_V, Mloop,
                          (HEAD_SIZE == 64 || HEAD_SIZE == 128 || HEAD_SIZE == 256) &&
                          (HEAD_SIZE_V == 64 || HEAD_SIZE_V == 128 || HEAD_SIZE_V == 256)> {};

} // namespace bhsd

using pa::direct::DefaultScale;
using pa::direct::direct_operands_aligned;
} // namespace gfx936
} // namespace arch
} // namespace pa
#endif

#endif // PAGED_ATTENTION_GFX936_POLICY_H
