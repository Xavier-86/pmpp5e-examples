// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include <cuda/std/span>          // cuda::std::span
#include <thrust/device_vector.h> // thrust::device_vector
#include <thrust/host_vector.h>   // thrust::host_vector

template <typename T>
using span_in = cuda::std::span<const T>;

template <typename T>
using span_out = cuda::std::span<T>;

template <typename T>
auto to_span(thrust::host_vector<T>& d_input) {
    return cuda::std::span<T>(thrust::raw_pointer_cast(d_input.data()), d_input.size());
}

template <typename T>
auto to_span(thrust::device_vector<T>& d_input) {
    return cuda::std::span<T>(thrust::raw_pointer_cast(d_input.data()), d_input.size());
}

template <size_t N, typename T>
__device__ __forceinline__
auto make_span(T* ptr) { return cuda::std::span<T, N>{ptr, N}; }
