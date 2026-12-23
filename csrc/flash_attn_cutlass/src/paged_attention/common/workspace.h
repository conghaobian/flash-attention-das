// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_RUNTIME_WORKSPACE_H
#define PAGED_ATTENTION_RUNTIME_WORKSPACE_H

// Host-only per-(device, stream) workspace and ticket-counter state management.
// Definitions live in common/workspace.cu (single TU) so static
// caches remain unique across all compilation units and DSO visibility modes.

#include "hip/hip_runtime.h"

#include <cstdint>

namespace pa
{
namespace runtime
{

void *get_workspace(int device, cudaStream_t stream, int64_t *bytes_out);
unsigned int *direct_combine_counters(int device, cudaStream_t stream);

} // namespace runtime
} // namespace pa

__host__ inline unsigned int *direct_combine_counters(int device, cudaStream_t stream)
{
    return pa::runtime::direct_combine_counters(device, stream);
}

#endif // PAGED_ATTENTION_RUNTIME_WORKSPACE_H
