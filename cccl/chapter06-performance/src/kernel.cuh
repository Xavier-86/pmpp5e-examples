// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include "span_utils.hpp" // span_in, span_out

#include <cuda/std/memory>
#include <cuda/std/span> // cuda::std::span

inline constexpr int ElementsPerThread = sizeof(float4) / sizeof(float);

// Host function for vector addition
inline void vecadd_cpu(span_in<float> x, span_in<float> y, span_out<float> z) {
    for (int i = 0; i < x.size(); ++i) {
        z[i] = x[i] + y[i];
    }
}

// CUDA kernel for vector addition
__global__
void vecadd_performance_kernel(span_in<const float> inputA,
                               span_in<const float> inputB,
                               span_out<float>      output,
                               size_t               num_items_vec) {
    int              i             = blockIdx.x * blockDim.x + threadIdx.x;
    auto             inputA_x4_ptr = reinterpret_cast<const float4*>(inputA.data());
    auto             inputB_x4_ptr = reinterpret_cast<const float4*>(inputB.data());
    auto             output_x4_ptr = reinterpret_cast<float4*>(output.data());
    span_in<float4>  inputA_x4{inputA_x4_ptr, num_items_vec};
    span_in<float4>  inputB_x4{inputB_x4_ptr, num_items_vec};
    span_out<float4> output_x4{output_x4_ptr, num_items_vec};
    if (i < num_items_vec) {
        auto valueA  = inputA_x4[i];
        auto valueB  = inputB_x4[i];
        output_x4[i] = float4{valueA.x + valueB.x, valueA.y + valueB.y, valueA.z + valueB.z,
                              valueA.w + valueB.w};
    }
}
