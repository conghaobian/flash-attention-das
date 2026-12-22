// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "../../common/core/config.h"
#include "paged_attention.h"
#include "../../common/funcs_declare.h"
#include "../../common/structs.h"

namespace
{

template <int HEAD_SIZE, int LAYOUT>
bool dispatch_dtype(Paged_attention_params &params, cudaStream_t stream)
{
    switch (params.cache_dtype)
    {
    case at::kBFloat16:
        if (params.out_dtype != at::kBFloat16)
            return false;
        return pa::arch::gfx92a::launch_entrypoint<uint16_t, uint16_t, false, HEAD_SIZE, LAYOUT>(params, stream);
    case at::kHalf:
        if (params.out_dtype != at::kHalf)
            return false;
        return pa::arch::gfx92a::launch_entrypoint<_Float16, _Float16, false, HEAD_SIZE, LAYOUT>(params, stream);
    case at::kFloat8_e5m2:
        if (params.out_dtype != at::kBFloat16)
            return false;
        return pa::arch::gfx92a::launch_entrypoint<uint16_t, uint8_t, false, HEAD_SIZE, LAYOUT>(params, stream);
    case at::kFloat8_e4m3fn:
        if (params.out_dtype != at::kBFloat16)
            return false;
        return pa::arch::gfx92a::launch_entrypoint<uint16_t, uint8_t, true, HEAD_SIZE, LAYOUT>(params, stream);
    default:
        return false;
    }
}

template <int LAYOUT>
bool dispatch_dim(Paged_attention_params &params, cudaStream_t stream)
{
    if (params.head_dim_qk == 128)
        return dispatch_dtype<128, LAYOUT>(params, stream);
    if (params.head_dim_qk == 256)
        return dispatch_dtype<256, LAYOUT>(params, stream);
    return false;
}

} // namespace

bool run_paged_attention_gfx92a(Paged_attention_params &params, cudaStream_t stream)
{
    if (params.head_dim_qk != params.head_dim_v || params.query_dtype != params.out_dtype)
        return false;
    if (params.layout == PA_LAYOUT_BHSD)
        return dispatch_dim<PA_LAYOUT_BHSD>(params, stream);
    if (params.layout == PA_LAYOUT_BSHD)
        return dispatch_dim<PA_LAYOUT_BSHD>(params, stream);
    return false;
}
