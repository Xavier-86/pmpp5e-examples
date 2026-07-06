// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "span_utils.hpp" // span_in, span_out

#include <cuda/std/span> // cuda::std::span

// Host/device function for vector addition
inline __host__ __device__ float host_device_add_function(float a, float b) { return a + b; }

// Host function for vector addition
inline void vecadd_cpu(span_in<float> x, span_in<float> y, span_out<float> z) {
    for (int i = 0; i < x.size(); ++i) {
        z[i] = host_device_add_function(x[i], y[i]);
    }
}

// CUDA kernel for vector addition
__global__
void vecadd_kernel(span_in<float> x, span_in<float> y, span_out<float> z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < x.size()) {
        z[i] = host_device_add_function(x[i], y[i]);
    }
}

struct vecadd_operator {
    template <typename T>
    __host__ __device__ T operator()(T a, T b) {
        return a + b;
    }
};
