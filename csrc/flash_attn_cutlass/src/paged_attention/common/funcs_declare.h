// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_FUNCS_DECLARE_H
#define PAGED_ATTENTION_FUNCS_DECLARE_H

#include "structs.h"

#ifndef PA_ENABLE_GFX92A
#define PA_ENABLE_GFX92A 1
#endif
#ifndef PA_ENABLE_GFX936
#define PA_ENABLE_GFX936 1
#endif
#ifndef PA_ENABLE_GFX938
#define PA_ENABLE_GFX938 1
#endif

#if PA_ENABLE_GFX92A
bool run_paged_attention_gfx92a(Paged_attention_params &params, cudaStream_t stream);
#else
inline bool run_paged_attention_gfx92a(Paged_attention_params &, cudaStream_t) { return false; }
#endif

#if PA_ENABLE_GFX936
bool run_paged_attention_gfx936(Paged_attention_params &params, cudaStream_t stream);
#else
inline bool run_paged_attention_gfx936(Paged_attention_params &, cudaStream_t) { return false; }
#endif

#if PA_ENABLE_GFX938
bool run_paged_attention_gfx938(Paged_attention_params &params, cudaStream_t stream);
#else
inline bool run_paged_attention_gfx938(Paged_attention_params &, cudaStream_t) { return false; }
#endif

void run_paged_attention_generic(Paged_attention_params &params, cudaStream_t stream);
void run_paged_attention_simple(const Paged_attention_params &params, cudaStream_t stream);

namespace pa
{
namespace arch
{
namespace gfx92a
{
template <typename scalar_t, typename cache_t, bool is_e4m3, int HEAD_SIZE, int LAYOUT>
bool launch_entrypoint(Paged_attention_params &params, cudaStream_t stream);
} // namespace gfx92a

namespace gfx936
{
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int LAYOUT>
bool launch_entrypoint(Paged_attention_params &params, cudaStream_t stream);
} // namespace gfx936

namespace gfx938
{
template <int HEAD_SIZE, int LAYOUT>
bool launch_entrypoint(Paged_attention_params &params, cudaStream_t stream);
} // namespace gfx938
} // namespace arch
} // namespace pa

template <typename scalar_t,
          typename query_t,
          typename cache_t,
          bool is_e4m3,
          int HEAD_SIZE,
          int HEAD_SIZE_V,
          int LAYOUT>
void paged_attention_generic_launcher(Paged_attention_params &params, cudaStream_t stream);

template <int Layout, typename Out, typename Query, typename Cache, bool NativeFp8, bool E4M3,
          int HeadSizeQK, int HeadSizeV>
void paged_attention_simple_launcher(const Paged_attention_params &params, cudaStream_t stream);

#endif // PAGED_ATTENTION_FUNCS_DECLARE_H
