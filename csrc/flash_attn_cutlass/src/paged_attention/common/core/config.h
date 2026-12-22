// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_CORE_CONFIG_H
#define PAGED_ATTENTION_CORE_CONFIG_H

// Pure constexpr configuration shared by host and device code (zero Torch dependency).

#ifndef PA_DTYPE_BF16
#define PA_DTYPE_BF16 0
#endif
#ifndef PA_DTYPE_FP16
#define PA_DTYPE_FP16 1
#endif
#ifndef PA_DTYPE_E5M2
#define PA_DTYPE_E5M2 2
#endif
#ifndef PA_DTYPE_E4M3
#define PA_DTYPE_E4M3 3
#endif
#ifndef PA_DTYPE_INVALID
#define PA_DTYPE_INVALID -1
#endif

#ifndef PA_LAYOUT_CUSTOM
#define PA_LAYOUT_CUSTOM 0
#endif
#ifndef PA_LAYOUT_BHSD
#define PA_LAYOUT_BHSD 1
#endif
#ifndef PA_LAYOUT_BSHD
#define PA_LAYOUT_BSHD 2
#endif
#ifndef PA_LAYOUT_INVALID
#define PA_LAYOUT_INVALID -1
#endif

#ifndef PA_USE_FIXED_PAGE_PARTITIONS
#define PA_USE_FIXED_PAGE_PARTITIONS 0
#endif

namespace pa
{
namespace core
{

// Offset in 16-bit elements inside the shared out_tmp workspace buffer.
constexpr int kMaxTmpOffset = 5000000;
constexpr int kOutTmpOffset = 10000000;
constexpr int64_t kDefaultWorkspaceBytes = 200000000;

// In-kernel fused combine ticket counter geometry (64 B per counter group).
constexpr int kDirectCombineMaxGroups = 4096;
constexpr int kDirectCombineCounterStride = 16;

} // namespace core
} // namespace pa

#endif // PAGED_ATTENTION_CORE_CONFIG_H
