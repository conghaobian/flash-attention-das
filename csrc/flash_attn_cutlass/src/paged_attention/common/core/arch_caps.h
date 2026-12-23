// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_CORE_ARCH_CAPS_H
#define PAGED_ATTENTION_CORE_ARCH_CAPS_H

// Centralized hardware capability macros for shared/generic/fallback code.
// Keep raw __gfx9xx__ checks confined to this file and backends/arch_* so
// adding a new architecture only requires updating capabilities here.
// Zero PyTorch / HIP runtime dependencies.

#if defined(__gfx92a__) || defined(__gfx938__)
#define PA_ARCH_HAS_NATIVE_FP8 1
#else
#define PA_ARCH_HAS_NATIVE_FP8 0
#endif

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__) || defined(__gfx936__) || defined(__gfx938__)
#define PA_ARCH_HAS_RAW_BUFFER_LOAD 1
#else
#define PA_ARCH_HAS_RAW_BUFFER_LOAD 0
#endif

#if defined(__gfx936__) || defined(__gfx938__)
#define PA_ARCH_HAS_FP8_MLS_B16 1
#else
#define PA_ARCH_HAS_FP8_MLS_B16 0
#endif

#if defined(__gfx936__)
#define PA_ARCH_HAS_CUSTOM_E5M2_FASTPATH 1
#else
#define PA_ARCH_HAS_CUSTOM_E5M2_FASTPATH 0
#endif

#if defined(__gfx92a__)
#define PA_ARCH_MATRIX_LOAD_SWIZZLE_2KB 1
#else
#define PA_ARCH_MATRIX_LOAD_SWIZZLE_2KB 0
#endif

#if defined(__gfx938__)
#define PA_ARCH_NEEDS_F16_CVT_WORKAROUND 1
#else
#define PA_ARCH_NEEDS_F16_CVT_WORKAROUND 0
#endif

#endif // PAGED_ATTENTION_CORE_ARCH_CAPS_H
