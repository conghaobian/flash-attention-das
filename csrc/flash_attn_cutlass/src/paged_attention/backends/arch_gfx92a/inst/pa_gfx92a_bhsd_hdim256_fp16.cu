// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "../launch.h"

template bool pa::arch::gfx92a::launch_entrypoint<_Float16, _Float16, false, 256, PA_LAYOUT_BHSD>(Paged_attention_params &, cudaStream_t);
