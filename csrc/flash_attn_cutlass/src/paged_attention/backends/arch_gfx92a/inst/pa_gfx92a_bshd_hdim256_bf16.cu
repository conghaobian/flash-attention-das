// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "../launch.h"

template bool pa::arch::gfx92a::launch_entrypoint<uint16_t, uint16_t, false, 256, PA_LAYOUT_BSHD>(Paged_attention_params &, cudaStream_t);
