// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "../../common/core/config.h"
#include "paged_attention.h"
#include "../../common/funcs_declare.h"
#include "../../common/structs.h"

bool run_paged_attention_gfx938(Paged_attention_params &params, cudaStream_t stream)
{
    if (params.head_dim_qk != params.head_dim_v)
        return false;
    if (params.cache_dtype != at::kFloat8_e4m3fn ||
        params.out_dtype != at::kBFloat16 ||
        params.query_dtype != at::kBFloat16)
        return false;

    if (params.layout == PA_LAYOUT_BHSD)
    {
        if (params.head_dim_qk == 128)
            return pa::arch::gfx938::launch_entrypoint<128, PA_LAYOUT_BHSD>(params, stream);
        if (params.head_dim_qk == 256)
            return pa::arch::gfx938::launch_entrypoint<256, PA_LAYOUT_BHSD>(params, stream);
        return false;
    }
    if (params.layout == PA_LAYOUT_BSHD)
    {
        if (params.head_dim_qk == 128)
            return pa::arch::gfx938::launch_entrypoint<128, PA_LAYOUT_BSHD>(params, stream);
        if (params.head_dim_qk == 256)
            return pa::arch::gfx938::launch_entrypoint<256, PA_LAYOUT_BSHD>(params, stream);
        return false;
    }
    return false;
}
