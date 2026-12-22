// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_COMMON_H
#define PAGED_ATTENTION_COMMON_H

// Forwarding umbrella header to the layered core/ and direct/ modules
// (zero PyTorch/Python headers, zero static host mutex/map state).

#include "core/combine.h"
#include "core/config.h"
#include "core/convert.h"
#include "core/intrinsics.h"
#include "core/partition.h"
#include "core/softmax.h"
#include "core/types.h"
#include "direct/combine.h"
#include "direct/policy.h"
#include "direct/softmax.h"
#include "workspace.h"

// Compatibility aliases for existing arch headers.
using pa::core::dword_vec;
using pa::core::half4_v;
using pa::direct::CombineDirectShape;
using pa::direct::DIRECT_COMBINE_COUNTER_STRIDE;
using pa::direct::DIRECT_COMBINE_MAX_GROUPS;
using pa::direct::DIRECT_SOFTMAX_RESCALE_LOG2;
using pa::direct::DirectEpilogueShape;
using pa::direct::PagedAttentionOptPolicy;
using pa::direct::combine_direct_body;
using pa::direct::combine_direct_head;
using pa::direct::direct_combine_head_in_kernel;
using pa::direct::combine_direct_partials;
using pa::direct::combine_direct_replicated_body;
using pa::direct::combine_direct_replicated_head;
using pa::direct::direct_combine_arrive;
using pa::direct::direct_exp_difference;
using pa::direct::direct_softmax;
using pa::direct::direct_softmax_finish;
using pa::direct::get_direct_num_partitions;
using pa::direct::use_direct_slice_mode;

#endif // PAGED_ATTENTION_COMMON_H
