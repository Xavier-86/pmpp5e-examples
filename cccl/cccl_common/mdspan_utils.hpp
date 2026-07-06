// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include <cuda/std/mdspan>        // cuda::std::mdspan
#include <cuda/std/type_traits>   // cuda::std::is_bounded_array_v
#include <thrust/device_vector.h> // thrust::device_vector
#include <thrust/host_vector.h>   // thrust::device_vector

template <typename T,
          typename L = cuda::std::layout_right,
          typename A = cuda::std::default_accessor<T>>
using mdspan_1D_in = cuda::std::mdspan<const T, cuda::std::dextents<int, 1>, L, A>;

template <typename T,
          typename L = cuda::std::layout_right,
          typename A = cuda::std::default_accessor<T>>
using mdspan_1D_out = cuda::std::mdspan<T, cuda::std::dextents<int, 1>, L, A>;

template <typename T,
          typename L = cuda::std::layout_right,
          typename A = cuda::std::default_accessor<const T>>
using mdspan_2D_in = cuda::std::mdspan<const T, cuda::std::dextents<int, 2>, L, A>;

template <typename T,
          typename L = cuda::std::layout_right,
          typename A = cuda::std::default_accessor<T>>
using mdspan_2D_out = cuda::std::mdspan<T, cuda::std::dextents<int, 2>, L, A>;

template <typename T,
          typename L = cuda::std::layout_right,
          typename A = cuda::std::default_accessor<const T>>
using mdspan_3D_in = cuda::std::mdspan<const T, cuda::std::dextents<int, 3>, L, A>;

template <typename T,
          typename L = cuda::std::layout_right,
          typename A = cuda::std::default_accessor<T>>
using mdspan_3D_out = cuda::std::mdspan<T, cuda::std::dextents<int, 3>, L, A>;

template <typename T,
          typename L = cuda::std::layout_right,
          typename A = cuda::std::default_accessor<const T>>
using mdspan_4D_in = cuda::std::mdspan<const T, cuda::std::dextents<int, 4>, L, A>;

template <typename T,
          typename L = cuda::std::layout_right,
          typename A = cuda::std::default_accessor<T>>
using mdspan_4D_out        = cuda::std::mdspan<T, cuda::std::dextents<int, 4>, L, A>;

using slice_t              = cuda::std::pair<int, int>;

inline constexpr auto Full = cuda::std::full_extent;

//-------------------------------------------------------------------------------------------------
// to_mdspan

template <typename T, typename... IndexType>
auto to_mdspan(thrust::device_vector<T>& d_input, IndexType... indices) {
    using extents = cuda::std::dextents<int, sizeof...(IndexType)>;
    return cuda::std::mdspan<T, extents>(thrust::raw_pointer_cast(d_input.data()),
                                         extents(indices...));
}

template <typename T, typename... IndexType>
auto to_mdspan(thrust::host_vector<T>& h_input, IndexType... indices) {
    using extents = cuda::std::dextents<int, sizeof...(IndexType)>;
    return cuda::std::mdspan<T, extents>(thrust::raw_pointer_cast(h_input.data()),
                                         extents(indices...));
}

// convert array[N1][N2][...][Nk] to mdspan<T, extents<N1, N2, ..., Nk>>
template <size_t... Extents, typename T, size_t Extent>
__host__ __device__ __forceinline__
auto     to_mdspan(T (&input)[Extent]) {
    if constexpr (cuda::std::is_bounded_array_v<T>) {
        return to_mdspan<Extents..., Extent>(input[0]);
    }
    else {
        using extents_t = cuda::std::extents<int, Extents..., Extent>;
        return cuda::std::mdspan<T, extents_t>(input);
    }
}

// convert array[N1][N2 + Padding] to mdspan<T, extents<N1, N2 + Padding>, layout_stride>
template <size_t Padding, typename T, size_t Extent0, size_t Extent1>
__host__ __device__ __forceinline__
auto     to_padded_mdspan(T (&input)[Extent0][Extent1]) {
    using extents_t = cuda::std::extents<int, Extent0, Extent1 - Padding>;
    using layout_t  = cuda::std::layout_stride;
    constexpr cuda::std::array  strides{Extent1, size_t{1}};
    constexpr layout_t::mapping mapping{extents_t{}, strides};
    return cuda::std::mdspan<T, extents_t, layout_t>(&input[0][0], mapping);
}
