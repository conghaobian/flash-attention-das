// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_CORE_TYPES_H
#define PAGED_ATTENTION_CORE_TYPES_H

#include "paged_attention.h"

namespace pa
{
namespace core
{

template <typename T, typename U>
__host__ __device__ constexpr auto ceil_div(T n, U divisor)
{
    return n / divisor + (n % divisor != 0);
}

template <int NW>
struct dword_vec;
template <>
struct dword_vec<1>
{
    using type = uint32_t;
};
template <>
struct dword_vec<2>
{
    using type = uint32_t __attribute__((ext_vector_type(2)));
};
template <>
struct dword_vec<3>
{
    using type = uint32_t __attribute__((ext_vector_type(3)));
};
template <>
struct dword_vec<4>
{
    using type = uint32_t __attribute__((ext_vector_type(4)));
};

using half4_v = __attribute__((__vector_size__(4 * sizeof(_Float16)))) _Float16;

} // namespace core
} // namespace pa

#endif // PAGED_ATTENTION_CORE_TYPES_H
