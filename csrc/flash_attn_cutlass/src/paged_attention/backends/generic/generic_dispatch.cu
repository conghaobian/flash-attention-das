// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "paged_attention.h"
#include "../../common/core/config.h"
#include "../../common/structs.h"
#include "../../common/common.h"
#include "../../common/funcs_declare.h"

namespace
{

template <bool E4M3, int HeadSizeQK, int HeadSizeV, int Layout>
void dispatch_fp8(Paged_attention_params &params, cudaStream_t stream)
{
    if (params.query_dtype == params.cache_dtype)
    {
        paged_attention_generic_launcher<uint16_t, uint8_t, uint8_t, E4M3, HeadSizeQK, HeadSizeV, Layout>(
            params, stream);
        return;
    }
    paged_attention_generic_launcher<uint16_t, uint16_t, uint8_t, E4M3, HeadSizeQK, HeadSizeV, Layout>(
        params, stream);
}

template <int HeadSizeQK, int HeadSizeV, int Layout>
void dispatch_cache(Paged_attention_params &params, cudaStream_t stream)
{
    switch (params.cache_dtype)
    {
    case at::kHalf:
        TORCH_CHECK(params.out_dtype == at::kHalf, "FP16 PA KV cache requires FP16 output");
        paged_attention_generic_launcher<_Float16, _Float16, _Float16, false, HeadSizeQK, HeadSizeV, Layout>(
            params, stream);
        return;
    case at::kBFloat16:
        TORCH_CHECK(params.out_dtype == at::kBFloat16, "BF16 PA KV cache requires BF16 output");
        paged_attention_generic_launcher<uint16_t, uint16_t, uint16_t, false, HeadSizeQK, HeadSizeV, Layout>(
            params, stream);
        return;
    case at::kFloat8_e5m2:
        dispatch_fp8<false, HeadSizeQK, HeadSizeV, Layout>(params, stream);
        return;
    case at::kFloat8_e4m3fn:
        dispatch_fp8<true, HeadSizeQK, HeadSizeV, Layout>(params, stream);
        return;
    default:
        TORCH_CHECK(false, "Unsupported opt PA KV dtype");
    }
}

template <int HeadSizeQK, int Layout>
void dispatch_value_dim(Paged_attention_params &params, cudaStream_t stream)
{
    switch (params.head_dim_v)
    {
    case 128: dispatch_cache<HeadSizeQK, 128, Layout>(params, stream); return;
    case 256: dispatch_cache<HeadSizeQK, 256, Layout>(params, stream); return;
    default: TORCH_CHECK(false, "Opt PA V head dimension must be 128 or 256");
    }
}

template <int Layout>
void dispatch_qk_dim(Paged_attention_params &params, cudaStream_t stream)
{
    switch (params.head_dim_qk)
    {
    case 128: dispatch_value_dim<128, Layout>(params, stream); return;
    case 256: dispatch_value_dim<256, Layout>(params, stream); return;
    default: TORCH_CHECK(false, "Opt PA QK head dimension must be 128 or 256");
    }
}

} // namespace

void run_paged_attention_generic(Paged_attention_params &params, cudaStream_t stream)
{
    TORCH_CHECK(params.alibi_slopes_ptr == nullptr && params.s_aux_ptr == nullptr,
                "run_paged_attention_generic does not support ALiBi or attention sinks");
    switch (params.layout)
    {
    case PA_LAYOUT_CUSTOM: dispatch_qk_dim<PA_LAYOUT_CUSTOM>(params, stream); break;
    case PA_LAYOUT_BHSD: dispatch_qk_dim<PA_LAYOUT_BHSD>(params, stream); break;
    case PA_LAYOUT_BSHD: dispatch_qk_dim<PA_LAYOUT_BSHD>(params, stream); break;
    default: TORCH_CHECK(false, "Unsupported opt PA layout");
    }
}
